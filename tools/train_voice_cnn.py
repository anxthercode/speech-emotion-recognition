"""Train the desktop CNN on speaker/train and compare with the incumbent on validation."""
import argparse
import json
from pathlib import Path

from .train_robust_cnn import PARAMETERS, TrainingAudio, ValidationData, fit_trial
from filelock import FileLock
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ser.dataset import PreparedDataset
from ser.inference import PROJECT
from ser.training_common import digest, write_json


class RecorderAudio(TrainingAudio):
    """Vary recording level and speaking speed on real samples before padding."""
    def crop_batch(self, indices, rng):
        size = self.dataset.config.window_samples
        batch = np.zeros((len(indices), size), dtype=np.float32)
        lengths = []
        for row, index in enumerate(indices):
            wave = self.signals[index]
            speed = rng.uniform(.90, 1.10)
            length = min(size, max(1, int(len(wave) / speed)))
            start = rng.uniform(0, max(0., len(wave) - (length - 1) * speed - 1))
            positions = np.minimum(start + np.arange(length) * speed, len(wave) - 1)
            left = positions.astype(np.intp)
            fraction = positions - left
            values = wave[left] + fraction * (wave[np.minimum(left + 1, len(wave) - 1)] - wave[left])
            batch[row, :length] = values * 10 ** (rng.uniform(-6., 6.) / 20)
            lengths.append(length)
        return batch, lengths


def train(device):
    output = Path("runs/voice_cnn")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "train.lock"), timeout=0):
        previous = json.loads((PROJECT / "runs/robust_cnn/selected.json").read_text(encoding="utf-8"))
        baseline = next(run for run in previous if run["split"] == "speaker")
        train_data = PreparedDataset(split="speaker", subset="train")
        validation = PreparedDataset(split="speaker", subset="validation")
        train = RecorderAudio(train_data)
        views = {k: ValidationData(validation, k, device) for k in ("clean", "white", "pink")}
        params = {**PARAMETERS, "learning_rate": .0008, "dropout": .35, "max_epochs": 48, "patience": 12,
                  "speed_range": [.90, 1.10], "gain_db": [-6, 6], "recipe_sha256": digest(__file__)}
        trial = fit_trial(train_data, train, views, 29, device, output / "speaker_seed29", params)
        winner = max([baseline, trial], key=lambda r: r["selection_score"])
        write_json(output / "selection.json", {"criterion": "mean validation macro-F1 clean/white0/pink0",
                   "baseline": baseline, "candidate": trial, "selected": winner})
        print(f"Selected {winner['run_directory']} (validation {winner['selection_score']:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        train(torch.device(args.device))
