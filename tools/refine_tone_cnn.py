"""Fine-tune the deployed PANNs CNN and select a checkpoint on validation speakers."""
import argparse
import json
from pathlib import Path
import time

from filelock import FileLock
import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits
import torch

from ser.confidence import fit_temperature
from ser.dataset import PreparedDataset
from ser.features import mono_resample
from ser.inference import Predictor, deployed_cnn
from ser.noise import mix_at_snr
from ser.train_cnn import evaluate, save_torch, seed_everything
from ser.training_common import digest, metadata, metrics, write_json
from .train_robust_cnn import AugmentedLogMel, PARAMETERS, ValidationData
from .train_tone_cnn import targets_with_listeners
from .train_voice_cnn import RecorderAudio


CONDITIONS = ("clean", "white", "pink")


def training_noise(folder, data):
    sources = {}
    recordings = []
    for path in sorted(folder.glob("*.wav")):
        checksum = digest(path)
        if checksum == data.report["background"]["sha256"]:
            raise ValueError(f"Test background must be held out: {path}")
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        signal = mono_resample(audio, rate, data.config)
        if len(signal) < data.config.window_samples or np.mean(signal ** 2) <= 1e-10:
            raise ValueError(f"Expected at least four seconds of non-silent noise: {path}")
        sources[path.name] = checksum
        recordings.append(signal)
    if not recordings:
        raise ValueError(f"No training WAV files in {folder}")
    return recordings, sources


def training_batch(training, frontend, noise_bank, indices, params, rng, noise_rng):
    raw, lengths = training.crop_batch(indices, rng)
    regular = torch.as_tensor(raw, device=frontend.device)
    mixed = frontend.mix(regular, lengths, params, noise_rng)
    choice = rng.random(len(indices))
    for row in np.flatnonzero(choice < params["real_noise_fraction"]):
        length = lengths[row]
        noise = noise_bank[rng.integers(len(noise_bank))]
        offset = rng.integers(len(noise) - length + 1)
        snr = rng.uniform(*params["snr_range_db"])
        signal, _, _ = mix_at_snr(raw[row, :length], noise[offset:offset + length], snr)
        mixed[row, :length] = torch.as_tensor(signal, device=frontend.device)
    clean = np.flatnonzero(choice >= 1 - params["unmodified_fraction"])
    unchanged = np.zeros((len(clean), raw.shape[1]), dtype=np.float32)
    for row, index in enumerate(indices[clean]):
        wave = training.signals[index]
        start = rng.integers(max(0, len(wave) - raw.shape[1]) + 1)
        crop = wave[start:start + raw.shape[1]]
        unchanged[row, :len(crop)] = crop
    mixed[clean] = torch.as_tensor(unchanged, device=frontend.device)
    return frontend.log_mel(mixed)


def assess(model, views, use, amp):
    probabilities = {}
    measured = {}
    for condition, data in views.items():
        _, scores = evaluate(model, data, 32, amp)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite validation scores")
        probabilities[condition] = scores
        measured[condition] = metrics(data.labels[use], scores[use].argmax(1))
    score = float(np.mean([result["macro_f1"] for result in measured.values()]))
    return score, measured, probabilities


def refine(args, output):
    seed_everything(args.seed)
    device = torch.device(args.device)
    amp = device.type == "cuda"
    train = PreparedDataset(split="speaker", subset="train")
    validation = PreparedDataset(split="speaker", subset="validation")
    previous = deployed_cnn()
    if previous["parameters"].get("architecture") != "panns_tone":
        raise ValueError("This refinement requires a deployed PANNs CNN")
    parent = Predictor(previous, args.device)
    split_sha = digest(train.root / "splits/speaker.csv")
    if (parent.metadata["split_sha256"] != split_sha or parent.config != train.config
            or parent.metadata["normalization"] != train.normalization
            or parent.metadata["dataset_fingerprint"] != train.report["fingerprint"]):
        raise ValueError("Prepared data differs from the parent checkpoint")
    actors = np.array([row["speaker_id"] for row in validation.records])
    calibration_actors = parent.metadata["calibration_speakers"]
    calibration = np.isin(actors, calibration_actors)
    if not calibration.any() or calibration.all():
        raise ValueError("Missing validation or calibration speakers")

    noises, sources = training_noise(args.noise_dir, train)
    params = {
        **previous["parameters"],
        "parent_sha256": previous["checkpoint_sha256"], "seed": args.seed, "epochs": args.epochs,
        "batch_size": 48, "listener_weight": args.listener_weight, "block3_lr": args.block3_lr,
        "conv_lr": .00008, "head_lr": .0002, "weight_decay": .002, "patience": 6,
        "train_views": "new crops each epoch", "noise_sources": sources, "real_noise_fraction": .25,
        "unmodified_fraction": .20, "snr_range_db": [-2, 20], "recipe_sha256": digest(__file__),
    }
    training = RecorderAudio(train)
    frontend = AugmentedLogMel(train, device)
    augmentation = {**PARAMETERS, "snr_range_db": params["snr_range_db"]}
    params.update({key: augmentation[key] for key in ("clean_fraction", "white_fraction", "pink_exponent_range")})
    targets = targets_with_listeners(train.records, params["listener_weight"]).to(device)
    views = {name: ValidationData(validation, name, device) for name in CONDITIONS}
    model = parent.model
    for block in (model.conv_block1, model.conv_block2):
        block.requires_grad_(False)
    optimizer = torch.optim.AdamW([
        {"params": model.conv_block3.parameters(), "lr": params["block3_lr"]},
        {"params": model.conv_block4.parameters(), "lr": params["conv_lr"]},
        {"params": model.head.parameters(), "lr": params["head_lr"]},
    ], weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    old_score, old, _ = assess(model, views, ~calibration, amp)
    print(f"Parent: clean accuracy {old['clean']['accuracy']:.4f}, validation Macro-F1 {old_score:.4f}", flush=True)

    last_path = output / "last.pt"
    best_path = output / "selected.pt"
    history = []
    best_rank = (False, -1., -1.)
    best_epoch = 0
    start = 1
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["parameters"] != params or state["split_sha256"] != split_sha:
            raise ValueError("Resume requires identical parameters, data and training code")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_rank, best_epoch = state["history"], state["best_rank"], state["best_epoch"]
        start = state["epoch"] + 1
        print(f"Resuming from epoch {start}", flush=True)

    for epoch in range(start, args.epochs + 1):
        started = time.perf_counter()
        epoch_seed = args.seed * 10000 + epoch
        seed_everything(epoch_seed)
        rng = np.random.default_rng(epoch_seed)
        noise_rng = torch.Generator(device=device).manual_seed(epoch_seed)
        model.train()
        model.conv_block1.eval()
        model.conv_block2.eval()
        order = rng.permutation(len(train))
        total_loss = torch.zeros((), device=device)
        for offset in range(0, len(order), params["batch_size"]):
            ids = order[offset:offset + params["batch_size"]]
            audio = training_batch(training, frontend, noises, ids, {**params, **augmentation}, rng, noise_rng)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = torch.nn.functional.cross_entropy(model(audio), targets[ids])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.detach() * len(ids)
        scheduler.step()
        score, measured, _ = assess(model, views, ~calibration, amp)
        accuracy = measured["clean"]["accuracy"]
        rank = (score > old_score and accuracy >= old["clean"]["accuracy"], score, accuracy)
        if rank > best_rank:
            best_rank, best_epoch = rank, epoch
            save_torch(best_path, model.state_dict())
        history.append({"epoch": epoch, "train_loss": total_loss.item() / len(train),
                        "selection_score": score, "clean_accuracy": accuracy, "conditions": measured})
        save_torch(last_path, {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                               "epoch": epoch, "history": history, "best_rank": best_rank, "best_epoch": best_epoch,
                               "parameters": params, "split_sha256": split_sha})
        print(f"Epoch {epoch:02d}: clean {accuracy:.4f}, mean Macro-F1 {score:.4f}, "
              f"white {measured['white']['macro_f1']:.4f}, pink {measured['pink']['macro_f1']:.4f}, "
              f"best {best_epoch:02d}, {time.perf_counter() - started:.1f}s", flush=True)
        if epoch - best_epoch >= params["patience"]:
            break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    score, measured, probabilities = assess(model, views, ~calibration, amp)
    labels = views["clean"].labels[calibration]
    temperature = fit_temperature(np.tile(labels, len(CONDITIONS)),
                                  np.concatenate([p[calibration] for p in probabilities.values()]))
    info = metadata(train, "cnn", params, args.seed)
    info.update(amp_enabled=amp, temperature=temperature, calibration_speakers=calibration_actors)
    model_path = output / "model.pt"
    write_json(output / "metadata.json", info)
    save_torch(model_path, {"state_dict": model.cpu().state_dict(), "metadata": info})
    candidate = {"model": "cnn", "split": "speaker", "seed": args.seed, "parameters": params,
                 "run_directory": output.as_posix(), "checkpoint": model_path.name,
                 "checkpoint_sha256": digest(model_path), "validation": measured["clean"],
                 "selection_score": score, "best_epoch": best_epoch}
    passed = score > old_score and measured["clean"]["accuracy"] >= old["clean"]["accuracy"]
    write_json(output / "selection.json", {
        "previous": previous, "candidate": candidate, "promote": passed,
        "rule": "higher mean clean/white0/pink0 validation Macro-F1 and no drop in clean validation accuracy",
        "selection_files": int((~calibration).sum()), "calibration_files": int(calibration.sum()),
        "old_score": old_score, "old": old, "new": measured, "temperature": temperature, "history": history,
    })
    print(f"Frozen candidate: epoch {best_epoch}, validation Macro-F1 {score:.4f}, "
          f"clean accuracy {measured['clean']['accuracy']:.4f}, passes validation={passed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--noise-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--block3-lr", type=float, default=0.000035)
    parser.add_argument("--listener-weight", type=float, default=.10)
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0 or not 0 <= args.listener_weight <= 1 or not 0 < args.block3_lr <= .001:
        parser.error("Expected positive epochs and learning rate, nonnegative seed and a listener weight in [0, 1]")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with FileLock(str(args.output / "train.lock"), timeout=0), threadpool_limits(2):
        refine(args, args.output)


if __name__ == "__main__":
    main()
