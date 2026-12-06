"""Train a noise-augmented CNN and select its epoch on clean, white and pink validation audio."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from ser.augmentation import validation_waveform
from ser.cnn import EmotionCNN
from ser.dataset import PreparedDataset
from ser.features import evaluation_starts, log_mel_window, mel_filterbank
from ser.train_cnn import evaluate, save_torch, seed_everything
from ser.training_common import digest, metadata, save_predictions, write_json


PARAMETERS = {
    "architecture": "frequency_stats", "dropout": 0.3, "learning_rate": 0.001,
    "weight_decay": 0.001, "batch_size": 64, "max_epochs": 28, "patience": 7,
    "min_learning_rate": 0.00005, "scheduler": "cosine", "amp": True,
    "clean_fraction": 0.4, "white_fraction": 0.3, "pink_exponent_range": [0.5, 1.7],
    "snr_range_db": [0, 20], "selection_conditions": ["clean", "white0", "pink0"],
}


def normalization(dataset):
    return [np.asarray(dataset.normalization["log_mel"][key], dtype=np.float32)[:, None]
            for key in ("mean", "std")]


class TrainingAudio:
    def __init__(self, dataset):
        self.dataset = dataset
        self.signals = []
        for row in dataset.records:
            with np.load(dataset.root / "features" / f"{row['file_id']}.npz", allow_pickle=False) as data:
                self.signals.append(data["waveform"])
        self.labels = np.asarray([int(row["label_id"]) for row in dataset.records], dtype=np.int64)

    def crop_batch(self, indices, rng):
        size = self.dataset.config.window_samples
        segments = np.zeros((len(indices), size), dtype=np.float32)
        lengths = []
        for index, record in enumerate(indices):
            signal = self.signals[record]
            start = int(rng.integers(max(0, len(signal) - size) + 1))
            crop = signal[start:start + size]
            lengths.append(len(crop))
            segments[index, :len(crop)] = crop
        return segments, lengths


class AugmentedLogMel:
    """Waveform augmentation on real samples followed by the training-set Log-Mel transform."""
    def __init__(self, dataset, device):
        self.config = cfg = dataset.config
        self.device = device
        self.sample_indices = torch.arange(cfg.window_samples, device=device)
        # White noise has constant power. A pink spectrum scales power by 1/f.
        frequencies = torch.fft.rfftfreq(cfg.window_samples, d=1 / cfg.sample_rate, device=device)
        self.log_frequencies = frequencies.clamp_min(30).log()
        self.filterbank = torch.tensor(mel_filterbank(cfg), dtype=torch.float32, device=device)
        self.window = torch.hann_window(cfg.win_length, periodic=True, device=device)
        self.mean, self.std = [torch.as_tensor(v, device=device) for v in normalization(dataset)]

    def mix(self, audio, lengths, parameters, generator):
        shape = (len(audio), 1)

        def uniform():
            return torch.rand(shape, device=self.device, generator=generator)

        kind = uniform()
        clean = kind < parameters["clean_fraction"]
        colored = kind >= parameters["clean_fraction"] + parameters["white_fraction"]
        low, high = parameters["pink_exponent_range"]
        exponent = (low + (high - low) * uniform()) * colored
        noise = torch.randn(audio.shape, device=self.device, generator=generator)
        spectrum = torch.fft.rfft(noise) * torch.exp(-0.5 * exponent * self.log_frequencies)
        noise = torch.fft.irfft(spectrum, n=audio.size(1))
        valid = self.sample_indices < torch.as_tensor(lengths, device=self.device)[:, None]
        noise = noise * valid
        low, high = parameters["snr_range_db"]
        snr = low + (high - low) * uniform()
        scale = (audio.square().sum(1, keepdim=True) / noise.square().sum(1, keepdim=True).clamp_min(1e-20)).sqrt()
        return audio + (~clean) * scale * 10 ** (-snr / 20) * noise

    def log_mel(self, audio):
        cfg = self.config
        stft = torch.stft(audio, cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length,
                          window=self.window, center=False, return_complex=True)
        power = stft.real.square() + stft.imag.square()
        db = 10 * (self.filterbank @ power).clamp_min(cfg.log_floor).log10()
        return ((db - self.mean) / self.std)[:, None].contiguous(memory_format=torch.channels_last)


class ValidationData:
    def __init__(self, dataset, condition, device):
        self.records = dataset.records
        self.labels = np.asarray([int(row["label_id"]) for row in self.records])
        windows, owners = [], []
        mean, std = normalization(dataset)
        for index, row in enumerate(self.records):
            file_id = row["file_id"]
            with np.load(dataset.root / "features" / f"{file_id}.npz", allow_pickle=False) as data:
                if condition == "clean":
                    mel = data["log_mel"]
                else:
                    waveform = validation_waveform(data["waveform"], file_id, condition)
                    mel = np.stack([log_mel_window(waveform, start, dataset.config)
                                    for start in evaluation_starts(len(waveform), dataset.config)])
            windows.append((mel - mean) / std)
            owners.extend([index] * len(mel))
        self.x = torch.from_numpy(np.concatenate(windows)[:, None]).to(device=device, memory_format=torch.channels_last)
        self.owners = np.asarray(owners)


def validation_scores(model, validation, batch_size, amp):
    all_metrics, all_probabilities = {}, {}
    for condition, data in validation.items():
        all_metrics[condition], all_probabilities[condition] = evaluate(model, data, batch_size, amp)
    score = float(np.mean([m["macro_f1"] for m in all_metrics.values()]))
    return score, all_metrics, all_probabilities


def fit_trial(dataset, training, validation, seed, device, directory, params):
    split = dataset.split
    directory.mkdir(parents=True, exist_ok=True)
    amp = params["amp"] and device.type == "cuda"
    info = metadata(dataset, "cnn", params, seed)
    info.update(amp_enabled=amp, device=str(device), implementation_sha256={
        path: digest(Path(__file__).resolve().parents[1] / path)
        for path in ("tools/train_robust_cnn.py", "ser/cnn.py", "ser/features.py", "ser/augmentation.py")})
    meta_path = directory / "metadata.json"
    best_path, last_path = directory / "best.pt", directory / "last.pt"
    result_path = directory / "result.json"
    if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) != info:
        raise ValueError(f"Existing CNN run has different settings or sources: {directory}. Choose a new --output.")
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if digest(best_path) != result["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint digest mismatch: {best_path}")
        return result
    write_json(meta_path, info)
    seed_everything(seed)
    model = EmotionCNN(params["dropout"], architecture=params["architecture"]).to(device=device, memory_format=torch.channels_last)
    frontend = AugmentedLogMel(dataset, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, params["max_epochs"], params["min_learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss()
    history, best_epoch, best_score = [], 0, -1.
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_epoch, best_score = state["history"], state["best_epoch"], state["best_score"]
    for epoch in range(len(history) + 1, params["max_epochs"] + 1):
        if epoch - best_epoch > params["patience"]:
            break
        epoch_seed = seed * 10000 + epoch
        torch.manual_seed(epoch_seed)
        generator = torch.Generator(device=device).manual_seed(epoch_seed)
        rng = np.random.default_rng(epoch_seed)
        order = rng.permutation(len(dataset))
        model.train()
        loss_sum = torch.zeros((), device=device)
        for start in range(0, len(order), params["batch_size"]):
            batch = order[start:start + params["batch_size"]]
            audio, lengths = training.crop_batch(batch, rng)
            audio = frontend.mix(torch.as_tensor(audio, device=device), lengths, params, generator)
            inputs = frontend.log_mel(audio)
            targets = torch.as_tensor(training.labels[batch], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = criterion(model(inputs), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * len(batch)
        train_loss = float(loss_sum / len(dataset))
        if not np.isfinite(train_loss):
            raise FloatingPointError("Nonfinite CNN loss")
        score, measured, _ = validation_scores(model, validation, params["batch_size"], amp)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "selection_score": score,
                        "validation_macro_f1": measured["clean"]["macro_f1"],
                        "macro_f1": {k: v["macro_f1"] for k, v in measured.items()}})
        if score > best_score:
            best_epoch, best_score = epoch, score
            save_torch(best_path, {"metadata": info, "state_dict": model.state_dict(), "epoch": epoch,
                                   "validation": measured["clean"], "selection_score": score})
        save_torch(last_path, {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                               "history": history, "best_epoch": best_epoch, "best_score": best_score})
        write_json(directory / "history.json", history)
        print(f"{split}, lr={params['learning_rate']}, epoch={epoch:02d}: mean F1={score:.4f}, clean={measured['clean']['macro_f1']:.4f}, "
              f"white={measured['white']['macro_f1']:.4f}, pink={measured['pink']['macro_f1']:.4f}", flush=True)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)["state_dict"])
    score, measured, probabilities = validation_scores(model, validation, params["batch_size"], amp)
    if not np.isclose(score, best_score, atol=1e-10):
        raise ValueError("Restored CNN validation predictions changed")
    for kind, values in probabilities.items():
        save_predictions(directory / f"validation_{kind}.csv", validation[kind].records, values, values.argmax(1), "softmax_probability")
    result = {"complete": True, "model": "cnn", "split": split, "seed": seed, "parameters": params,
              "validation": measured["clean"], "validation_conditions": measured, "selection_score": score,
              "train_files": len(training.signals), "validation_files": len(validation["clean"].records), "best_epoch": best_epoch,
              "epochs": len(history), "checkpoint": "best.pt", "checkpoint_sha256": digest(best_path),
              "run_directory": directory.as_posix()}
    write_json(result_path, result)
    return result


def train_split(root, split, seed, device, output):
    print(f"Loading {split} training and validation data", flush=True)
    dataset = PreparedDataset(root, split, "train")
    training = TrainingAudio(dataset)
    held_out = PreparedDataset(root, split, "validation")
    validation = {kind: ValidationData(held_out, kind, device) for kind in ("clean", "white", "pink")}
    trials = []
    for rate in (0.001, 0.0005):
        directory = output / split / f"lr{rate}_seed{seed}"
        trials.append(fit_trial(dataset, training, validation, seed, device, directory,
                                {**PARAMETERS, "learning_rate": rate}))
    best = max(trials, key=lambda result: result["selection_score"])
    write_json(output / split / "selection.json", {"trials": trials, "selected": best["run_directory"]})
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("runs/robust_cnn"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with FileLock(str(args.output / "training.lock"), timeout=0), threadpool_limits(limits=2):
        results = [train_split(args.data, split, 17, torch.device(args.device), args.output)
                   for split in ("speaker", "random")]
        write_json(args.output / "selected.json", results)


if __name__ == "__main__":
    main()
