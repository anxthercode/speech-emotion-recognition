"""Fit and select clean and noise-augmented GMM/SVM runs on each validation split."""
import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
from filelock import FileLock
from threadpoolctl import threadpool_limits

from ser.augmentation import training_waveform, validation_waveform
from ser.dataset import PreparedDataset
from ser.features import mfcc_features
from ser.gmm import GMMClassifier
from ser.noise import stable_seed
from ser.train_classical import train_classical
from ser.training_common import digest, metrics, write_json


CONDITIONS = ("clean", "white", "pink")
SEED = 17
FRAMES_PER_VIEW = 40
TRAIN_RECIPE = {
    "clean_views": 1, "noisy_views": 1, "noise_kinds": ["white", "pink"],
    "snr_db": [0, 5, 10, 15, 20], "seed": SEED,
    "gmm_frames_per_view": FRAMES_PER_VIEW,
}


@dataclass
class FeatureSet:
    dataset: PreparedDataset
    records: list
    labels: np.ndarray
    sequences: list
    vectors: np.ndarray
    augmentation: dict


def load_views(data):
    """Read a split once, holding only the frame and vector features used here."""
    if data.subset not in ("train", "validation"):
        raise ValueError("Model selection accepts train and validation only")
    training = data.subset == "train"
    keys = ("clean", "augmented") if training else CONDITIONS
    sequences = {key: [] for key in keys}
    vectors = {key: [] for key in keys}
    labels = np.array([int(row["label_id"]) for row in data.records])
    norm = data.normalization
    mfcc_mean, mfcc_std = (np.asarray(norm["mfcc"][k], np.float32) for k in ("mean", "std"))
    svm_mean, svm_std = (np.asarray(norm["svm"][k], np.float32) for k in ("mean", "std"))

    def add(key, frames, vector, frame_limit=None):
        if frame_limit and len(frames) > frame_limit:
            frames = frames[np.linspace(0, len(frames) - 1, frame_limit, dtype=int)]
        sequences[key].append((frames - mfcc_mean) / mfcc_std)
        vectors[key].append((vector - svm_mean) / svm_std)

    for row in data.records:
        file_id = row["file_id"]
        with np.load(data.root / "features" / f"{file_id}.npz", allow_pickle=False) as cache:
            frames, vector, waveform = cache["mfcc"], cache["svm"], cache["waveform"]
        add("clean", frames, vector, 2 * FRAMES_PER_VIEW if training else None)
        if training:
            add("augmented", frames, vector, FRAMES_PER_VIEW)
            rng = np.random.default_rng(stable_seed(file_id, "classical_training_settings", SEED))
            kind = str(rng.choice(TRAIN_RECIPE["noise_kinds"]))
            snr = int(rng.choice(TRAIN_RECIPE["snr_db"]))
            mixtures = [("augmented", training_waveform(waveform, file_id, kind, snr, SEED))]
        else:
            mixtures = [(kind, validation_waveform(waveform, file_id, kind)) for kind in CONDITIONS[1:]]
        for key, mixture in mixtures:
            frames = mfcc_features(mixture, data.config)
            vector = np.concatenate((frames.mean(0), frames.std(0)))
            add(key, frames, vector, FRAMES_PER_VIEW if training else None)
    views = {}
    for key in keys:
        augmented = key == "augmented"
        targets = np.repeat(labels, 2) if augmented else labels
        recipe = TRAIN_RECIPE if augmented else {"clean_views": 1, "noisy_views": 0}
        views[key] = FeatureSet(data, data.records, targets, sequences[key], np.asarray(vectors[key]), recipe)
    return views


def candidates(name):
    if name == "gmm":
        parameters = {"variance_floor": 0.01, "max_iter": 60, "n_init": 2,
                      "tol": 0.001, "batch_size": 4096}
        yield "clean", {**parameters, "n_components": 8}
        for k in (4, 8, 16):
            yield "augmented", {**parameters, "n_components": k}
    else:
        yield "clean", {"C": 10, "gamma": 0.001, "cache_size_mb": 256}
        for c, gamma in product((10, 100), (0.001, 0.01)):
            yield "augmented", {"C": c, "gamma": gamma, "cache_size_mb": 256}


def noisy_metrics(name, checkpoint, validation):
    if name == "gmm":
        model = GMMClassifier.load(checkpoint)
        predicted = model.decision_function(validation.sequences).argmax(1)
    else:
        model = joblib.load(checkpoint)
        predicted = model.predict(validation.vectors)
    return metrics(validation.labels, predicted)


def experiment(data_root, output):
    selected = []
    for split in ("speaker", "random"):
        print(f"Preparing clean and augmented examples for {split}", flush=True)
        train = load_views(PreparedDataset(data_root, split, "train"))
        validation = load_views(PreparedDataset(data_root, split, "validation"))
        for name in ("svm", "gmm"):
            folder = output / name / split
            trials = []
            for index, (recipe, parameters) in enumerate(candidates(name)):
                directory = folder / f"{recipe}_{index:02d}_seed{SEED}"
                # A completed job is reusable only within the same data/code manifest.
                stored = directory / "trial.json"
                if stored.exists():
                    result = json.loads(stored.read_text(encoding="utf-8"))
                    if (parameters != result["parameters"] or
                            digest(directory / result["checkpoint"]) != result["checkpoint_sha256"]):
                        raise ValueError(f"Saved run differs from its parameters or checkpoint: {directory}")
                else:
                    result = train_classical(name, train[recipe], validation["clean"], parameters, SEED, directory)
                    scores = {"clean": result["validation"]}
                    for kind in CONDITIONS[1:]:
                        scores[kind] = noisy_metrics(name, directory / result["checkpoint"], validation[kind])
                    result.update(run_directory=directory.as_posix(), training_recipe=recipe,
                                  validation_by_condition=scores,
                                  selection_score=float(np.mean([scores[k]["macro_f1"] for k in CONDITIONS])))
                    write_json(stored, result)
                trials.append(result)
                print(f"{split}/{name}/{recipe} {parameters} validation mean F1={result['selection_score']:.4f}", flush=True)
            winner = max(trials, key=lambda r: (r["selection_score"], r["validation"]["macro_f1"]))
            write_json(folder / "selection.json", {
                "split": split, "subset": "validation", "selection": "mean_macro_f1_clean_white0_pink0",
                "trials": trials, "selected_run": winner["run_directory"],
            })
            selected.append(winner)
        del train, validation
    write_json(output / "selected.json", selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("runs/robust_classical"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sources = ["ser/augmentation.py", "ser/features.py", "ser/noise.py", "ser/gmm.py",
               "ser/dataset.py", "ser/train_classical.py", "ser/training_common.py", "tools/train_robust_classical.py"]
    data = PreparedDataset(args.data, "speaker", "train")
    manifest = {"dataset_fingerprint": data.report["fingerprint"], "seed": SEED,
                "splits": {s: digest(data.root / "splits" / f"{s}.csv") for s in ("random", "speaker")},
                "normalization": {s: digest(data.root / "normalization" / f"{s}.json") for s in ("random", "speaker")},
                "training_recipe": TRAIN_RECIPE, "validation_conditions": ["clean", "white0", "pink0"],
                "sources": {s: digest(root / s) for s in sources}}
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / "training.lock"), timeout=0), threadpool_limits(limits=1):
        path = args.output / "manifest.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
            parser.error("Code or data changed. Use a new --output directory.")
        write_json(path, manifest)
        experiment(args.data, args.output)


if __name__ == "__main__":
    main()
