"""Adapt AudioSet convolutions to CREMA-D, then calibrate scores on separate speakers."""
import argparse
import csv
import json
from pathlib import Path

from .train_voice_cnn import RecorderAudio
from .train_robust_cnn import AugmentedLogMel, ValidationData, PARAMETERS
from filelock import FileLock
import numpy as np
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from ser.confidence import scale_probabilities
from ser.dataset import PreparedDataset
from ser.inference import PROJECT, Predictor
from ser.tone_cnn import ToneCNN
from ser.train_cnn import evaluate, save_torch, seed_everything
from ser.training_common import digest, metadata, metrics, write_json

WEIGHTS_SHA = "5240bdc47444e331bbeb54fd741d2b3f933a4526e84b0c17bf3593df94b13962"
OUT = Path("runs/tone_cnn")
SEED = 71


def targets_with_listeners(records):
    path = PROJECT / "data/raw/CREMA-D/processedResults/tabulatedVotes.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        votes = {row["fileName"]: [int(row[k]) for k in ("A", "D", "F", "H", "N", "S")]
                 for row in csv.DictReader(stream) if row[""].startswith("1")}
    targets = np.eye(6, dtype=np.float32)[[int(r["label_id"]) for r in records]]
    for i, row in enumerate(records):
        counts = np.asarray(votes.get(row["file_id"], [0] * 6))
        if counts.sum():
            targets[i] = .90 * targets[i] + .10 * counts / counts.sum()
    return torch.from_numpy(targets)


def batches(n, size=32):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


@torch.no_grad()
def train_cache(model, data, device, amp):
    recordings = RecorderAudio(data)
    frontend = AugmentedLogMel(data, device)
    rng = np.random.default_rng(SEED)
    noise = torch.Generator(device=device).manual_seed(SEED)
    cache = None
    ids = np.arange(len(data))
    for view in range(4):
        for rows in batches(len(data)):
            if view == 0:
                size = data.config.window_samples
                raw = np.zeros((len(ids[rows]), size), dtype=np.float32)
                for j, i in enumerate(ids[rows]):
                    wave = recordings.signals[i][:size]
                    raw[j, :len(wave)] = wave
                wave = torch.as_tensor(raw, device=device)
            else:
                raw, lengths = recordings.crop_batch(ids[rows], rng)
                wave = frontend.mix(torch.as_tensor(raw, device=device), lengths, PARAMETERS, noise)
            # The 1e-10 power floor and decibel transform require float32 even on CUDA.
            mel = frontend.log_mel(wave)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                features = model.encode(mel)
            if not torch.isfinite(features).all():
                raise FloatingPointError("Nonfinite training features")
            if cache is None:
                cache = torch.empty((4, len(data), *features.shape[1:]), dtype=torch.float16)
            cache[view, rows].copy_(features)
        print(f"Training features {view + 1}/4", flush=True)
    return cache


@torch.no_grad()
def encoded_probabilities(model, view, device, amp):
    x, owners = view
    model.eval()
    chunks = []
    for rows in batches(len(x)):
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model.classify(x[rows].to(device, dtype=torch.float32, memory_format=torch.channels_last))
        chunks.append(logits.float().softmax(1).cpu().numpy())
    p = np.concatenate(chunks)
    if not np.isfinite(p).all():
        raise FloatingPointError("Nonfinite validation scores")
    total = np.zeros((owners[-1] + 1, 6))
    np.add.at(total, owners, p)
    return total / np.bincount(owners)[:, None]


def train(weights, device):
    if digest(weights) != WEIGHTS_SHA:
        raise ValueError("Expected the official PANNs CNN10 AudioSet checkpoint.")
    prior = json.loads(Path("runs/voice_cnn/final_selection.json").read_text(encoding="utf-8"))["selected"]
    base = Predictor(prior, device.type)
    data = PreparedDataset(split="speaker", subset="train")
    val = PreparedDataset(split="speaker", subset="validation")
    if (base.metadata["dataset_fingerprint"] != data.report["fingerprint"] or
            base.metadata["split_sha256"] != digest(data.root / "splits/speaker.csv")):
        raise ValueError("The baseline and training data have different provenance.")
    speakers = np.array([row["speaker_id"] for row in val.records])
    calibration_ids = np.random.default_rng(SEED).permutation(np.unique(speakers))[:4]
    calibration = np.isin(speakers, calibration_ids)
    selection = ~calibration
    labels = np.array([int(r["label_id"]) for r in val.records])
    seed_everything(SEED)
    amp = device.type == "cuda"
    params = {"architecture": "panns_tone", "dropout": .35, "seed": SEED, "audio_teacher_sha256": WEIGHTS_SHA,
              "batch_size": 48, "epochs": 24, "patience": 8, "listener_weight": .10,
              "conv_lr": .00012, "head_lr": .0005, "weight_decay": .002, "train_views": 4}
    model = ToneCNN(params["dropout"]).to(device=device, memory_format=torch.channels_last)
    reference = torch.load(weights, map_location="cpu", weights_only=True)["model"]
    for name, block in model.named_children():
        if name.startswith("conv_block"):
            block.load_state_dict({key.removeprefix(name + "."): val for key, val in reference.items()
                                   if key.startswith(name + ".")})
    model.eval()
    views, previous = {}, {}
    with torch.no_grad():
        for kind in ("clean", "white", "pink"):
            view = ValidationData(val, kind, device)
            _, previous[kind] = evaluate(base.model, view, 32, amp)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                encoded = [model.encode(view.x[rows]).half().cpu() for rows in batches(len(view.x))]
            views[kind] = (torch.cat(encoded), view.owners)
            del view
    train_x = train_cache(model, data, device, amp)
    targets = targets_with_listeners(data.records)
    optimizer = torch.optim.AdamW([{"params": model.conv_block4.parameters(), "lr": params["conv_lr"]},
                                   {"params": model.head.parameters(), "lr": params["head_lr"]}],
                                  weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, params["epochs"], eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def assess(probabilities):
        measured = {k: metrics(labels[selection], probs[selection].argmax(1)) for k, probs in probabilities.items()}
        return float(np.mean([v["macro_f1"] for v in measured.values()])), measured

    old_score, old = assess(previous)
    best_epoch, best_score = 0, -1.
    rng = np.random.default_rng(SEED)
    history = []
    for epoch in range(1, params["epochs"] + 1):
        model.conv_block4.train()
        model.head.train()
        order = rng.permutation(len(data))
        for rows in batches(len(data), params["batch_size"]):
            indices = order[rows]
            x = train_x[rng.integers(4, size=len(indices)), indices].to(
                device, dtype=torch.float32, memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model.classify(x), targets[indices].to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        probabilities = {k: encoded_probabilities(model, v, device, amp) for k, v in views.items()}
        score, measured = assess(probabilities)
        history.append({"epoch": epoch, "selection_score": score, "accuracy": measured["clean"]["accuracy"]})
        print(f"Epoch {epoch}: clean accuracy {measured['clean']['accuracy']:.3f}, mean macro-F1 {score:.3f}", flush=True)
        if score > best_score:
            best_epoch, best_score = epoch, score
            save_torch(OUT / "selected_state.pt", model.state_dict())
        if epoch - best_epoch >= params["patience"]:
            break
    model.load_state_dict(torch.load(OUT / "selected_state.pt", weights_only=True, map_location=device))
    probabilities = {k: encoded_probabilities(model, v, device, amp) for k, v in views.items()}
    score, measured = assess(probabilities)
    cal_p = np.concatenate([p[calibration] for p in probabilities.values()])
    cal_y = np.tile(labels[calibration], len(probabilities))

    def nll(t):
        return -np.log(scale_probabilities(cal_p, t)[np.arange(len(cal_y)), cal_y].clip(1e-12)).mean()

    fit = minimize_scalar(nll, bounds=(.4, 4.), method="bounded")
    temperature = float(fit.x) if fit.success and nll(fit.x) < nll(1.) else 1.
    info = metadata(data, "cnn", params, SEED)
    info.update(amp_enabled=amp, temperature=temperature, calibration_speakers=sorted(calibration_ids.tolist()))
    write_json(OUT / "metadata.json", info)
    save_torch(OUT / "model.pt", {"state_dict": model.cpu().state_dict(), "metadata": info})
    run = {"model": "cnn", "split": "speaker", "seed": SEED, "parameters": params, "run_directory": OUT.as_posix(),
           "checkpoint": "model.pt", "checkpoint_sha256": digest(OUT / "model.pt"),
           "validation": measured["clean"], "selection_score": score, "best_epoch": best_epoch}
    chosen = score > old_score and measured["clean"]["accuracy"] >= old["clean"]["accuracy"]
    write_json(OUT / "selection.json", {"previous": prior, "candidate": run, "promote": bool(chosen),
               "rule": "higher mean clean/white0/pink0 validation macro-F1 and nondecreasing clean validation accuracy",
               "old_score": old_score, "old": old, "new": measured, "selection_files": int(selection.sum()),
               "calibration_files": int(calibration.sum()), "calibration_speakers": sorted(calibration_ids.tolist()),
               "temperature": temperature, "history": history})
    print(f"Validation winner: {'transfer' if chosen else 'previous'}, temperature {temperature:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with FileLock(str(OUT / "train.lock"), timeout=0), threadpool_limits(2):
        train(args.weights, torch.device(args.device))
