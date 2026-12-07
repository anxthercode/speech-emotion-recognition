"""Fit MFCC utterance mixtures on train and freeze the validation winner before testing."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ser.augmentation import training_waveform, validation_waveform
from ser.dataset import PreparedDataset
from ser.features import mfcc_features
from ser.gmm import GMMClassifier
from ser.gmm_features import blend_log_scores, project_mfcc, utterance_mfcc
from ser.inference import PROJECT, Predictor
from ser.noise import stable_seed
from ser.training_common import digest, metadata, metrics, write_json


RECIPES = ("moments", "active", "quantiles")
VALIDATION = ("clean", "white", "pink")
TEST = [("clean", None)] + [(kind, snr) for kind in ("white", "background") for snr in (20, 10, 0)]
OUTPUT = PROJECT / "runs/utterance_gmm"
RELEASE = PROJECT / "models/voice_gmm"
REPORT = PROJECT / "reports/voice_gmm"
SEED = 149


def baseline_run():
    previous = json.loads((PROJECT / "reports/quality_audit/selection.json").read_text(encoding="utf-8"))
    return next(run for run in previous["runs"] if run["model"] == "gmm" and run["split"] == "speaker")


def load_views(data):
    features = {recipe: {kind: [] for kind in VALIDATION} for recipe in RECIPES}
    for row in data.records:
        key = row["file_id"]
        with np.load(data.root / "features" / f"{key}.npz", allow_pickle=False) as source:
            clean, wave = source["mfcc"], source["waveform"]
        views = {"clean": clean}
        if data.subset == "train":
            rng = np.random.default_rng(stable_seed(key, "gmm_mfcc", SEED))
            kind = rng.choice(("white", "pink"))
            mixed = training_waveform(wave, key, kind, rng.uniform(-1, 21), SEED)
            views["white"] = mfcc_features(mixed, data.config)
        else:
            views.update({kind: mfcc_features(validation_waveform(wave, key, kind), data.config)
                          for kind in VALIDATION[1:]})
        for kind, frames in views.items():
            for recipe, store in features.items():
                store[kind].append(utterance_mfcc(frames, recipe))
    return features, np.array([int(row["label_id"]) for row in data.records])


def select():
    train = PreparedDataset(subset="train")
    val = PreparedDataset(subset="validation")
    training, train_labels = load_views(train)
    print("Train features ready.", flush=True)
    validation, labels = load_views(val)
    print("Validation features ready.", flush=True)
    baseline = baseline_run()
    history = []
    best = None
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for recipe in RECIPES:
        train_vectors = np.concatenate([training[recipe]["clean"], training[recipe]["white"]])
        center = train_vectors.mean(axis=0).astype(np.float64)
        scale = np.maximum(train_vectors.std(axis=0).astype(np.float64), 1e-6)
        _, _, axes = np.linalg.svd((train_vectors - center) / scale, full_matrices=False)
        for dimensions in (16, 32, None):
            projection = axes[:dimensions].T if dimensions else np.eye(len(center))
            transform = {"mean": center.tolist(), "std": scale.tolist(), "projection": projection.tolist()}
            x = project_mfcc(train_vectors, transform)
            views = {k: project_mfcc(v, transform) for k, v in validation[recipe].items()}
            for components in (2, 6):
                settings = dict(n_components=components, variance_floor=.03, max_iter=25, n_init=2, seed=SEED)
                gmm = GMMClassifier(**settings).fit(x[:, None], np.tile(train_labels, 2))
                measured = {k: metrics(labels, gmm.score_vectors(v).argmax(1)) for k, v in views.items()}
                score = np.mean([m["macro_f1"] for m in measured.values()])
                history.append({"recipe": recipe, "pca_components": dimensions, "mixture_components": components,
                                "validation_mean_macro_f1": float(score), "validation": measured})
                rank = (score, measured["clean"]["macro_f1"])
                print(f"{recipe} PCA={dimensions} K={components}: {score:.4f} "
                      f"clean={measured['clean']['macro_f1']:.4f}", flush=True)
                if best is None or rank > best:
                    best = rank
                    parameters = {"architecture": "utterance_mfcc", "feature_recipe": recipe,
                                  "pca_components": dimensions, "training_snr_db": [-1, 21], **settings}
                    info = metadata(train, "gmm", parameters, SEED)
                    info["utterance_transform"] = transform
                    gmm.save(OUTPUT / "model.npz")
                    write_json(OUTPUT / "metadata.json", info)
                    winner = {"model": "gmm", "split": "speaker", "seed": SEED, "parameters": parameters,
                              "run_directory": OUTPUT.relative_to(PROJECT).as_posix(), "checkpoint": "model.npz",
                              "checkpoint_sha256": digest(OUTPUT / "model.npz"), **history[-1]}
    write_json(OUTPUT / "selection.json", {"winner": winner, "candidates": history,
                                          "baseline_validation_mean_macro_f1": baseline["selection_score"]})
    print("Frozen winner:", best, "baseline:", baseline["selection_score"], flush=True)


def select_blend():
    selection = json.loads((OUTPUT / "selection.json").read_text(encoding="utf-8"))
    run = selection["winner"]
    baseline = baseline_run()
    pooled, frame = Predictor(run), Predictor(baseline)
    data = PreparedDataset(subset="validation")
    labels = [int(row["label_id"]) for row in data.records]
    paired = {}
    for kind in VALIDATION:
        features = []
        for row in data.records:
            file_id = row["file_id"]
            with np.load(data.root / "features" / f"{file_id}.npz", allow_pickle=False) as source:
                frames = source["mfcc"] if kind == "clean" else mfcc_features(
                    validation_waveform(source["waveform"], file_id, kind), data.config)
            features.append({"mfcc": frames})
        paired[kind] = frame.predict_batch(features)[1], pooled.predict_batch(features)[1]
    candidates = []
    for weight in (.10, .20, .30, .40, .50, .60, .70, .80, .90):
        measured = {kind: metrics(labels, blend_log_scores(old, new, weight).argmax(1))
                    for kind, (old, new) in paired.items()}
        score = float(np.mean([m["macro_f1"] for m in measured.values()]))
        clean = measured["clean"]["macro_f1"]
        candidates.append({"utterance_weight": weight, "validation_mean_macro_f1": score, "validation": measured})
        print(f"blend weight={weight:.2f}: mean={score:.4f}, clean={clean:.4f}", flush=True)
    eligible = [r for r in candidates if r["validation"]["clean"]["macro_f1"] >= baseline["validation"]["macro_f1"]]
    best = max(eligible or candidates, key=lambda row: row["validation_mean_macro_f1"])
    folder = OUTPUT / "blend"
    folder.mkdir(exist_ok=True)
    parameters = {**run["parameters"], "utterance_weight": best["utterance_weight"],
                  "frame_checkpoint_sha256": baseline["checkpoint_sha256"]}
    (folder / "model.npz").write_bytes((OUTPUT / "model.npz").read_bytes())
    frame_model = PROJECT / baseline["run_directory"] / baseline["checkpoint"]
    (folder / "model_frame.npz").write_bytes(frame_model.read_bytes())
    write_json(folder / "metadata.json", {**pooled.metadata, "parameters": parameters})
    winner = {**run, **best, "parameters": parameters, "run_directory": folder.relative_to(PROJECT).as_posix()}
    write_json(OUTPUT / "blend.json", {**selection, "winner": winner, "blend_candidates": candidates})


def previous_metrics():
    previous = {}
    with (PROJECT / "reports/quality_audit/test_summary.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["model"] == "gmm" and row["split"] == "speaker":
                key = row["condition"] + row["snr_db"]
                previous[key] = {m: float(row[m]) for m in ("accuracy", "macro_f1", "uar")}
    return previous


def publish(run, evaluation):
    source = PROJECT / run["run_directory"]
    if "utterance_weight" in run["parameters"]:
        identity = json.dumps([run["checkpoint_sha256"], run["parameters"]], sort_keys=True).encode()
        directory = RELEASE / hashlib.sha256(identity).hexdigest()[:16]
        names = [run["checkpoint"], "metadata.json", "model_frame.npz"]
    else:
        directory = RELEASE / run["checkpoint_sha256"][:16]
        names = [run["checkpoint"], "metadata.json"]
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        temporary = directory / (name + ".partial")
        temporary.write_bytes((source / name).read_bytes())
        temporary.replace(directory / name)
    released = {**run, "run_directory": directory.relative_to(PROJECT).as_posix()}
    Predictor(released)
    write_json(REPORT / "evaluation.json", {**evaluation, "parameters": run["parameters"]})
    write_json(RELEASE / "current.json", released)


def promote(evaluation):
    results = evaluation["conditions"]
    before = results["clean"]["previous"]["macro_f1"]
    after = results["clean"]["current"]["macro_f1"]
    noisy_gain = float(np.mean([r["current"]["macro_f1"] - r["previous"]["macro_f1"]
                               for key, r in results.items() if key != "clean"]))
    checks = {"clean_macro_f1_change": after - before, "mean_noisy_macro_f1_change": noisy_gain,
              "max_clean_loss": .01, "min_noisy_gain": .01}
    evaluation["release_checks"] = checks
    evaluation["improved"] = after >= before - checks["max_clean_loss"] and noisy_gain >= checks["min_noisy_gain"]
    write_json(OUTPUT / "evaluation.json", evaluation)
    if evaluation["improved"]:
        run = evaluation["validation"]["winner"]
        if run["checkpoint_sha256"] != evaluation["checkpoint_sha256"]:
            raise ValueError("Evaluation and GMM checkpoint do not match")
        publish(run, evaluation)
        print("Published the GMM variant with improved mean Macro-F1 under noise.", flush=True)
    else:
        baseline = baseline_run()
        published = {**evaluation, "checkpoint_sha256": baseline["checkpoint_sha256"],
                     "conditions": {key: {"current": result["previous"], "candidate": result["current"]}
                                    for key, result in results.items()}}
        publish(baseline, published)
        print("Published the GMM baseline for optional comparison.", flush=True)


def evaluate():
    frozen = OUTPUT / "blend.json"
    selection = json.loads((frozen if frozen.exists() else OUTPUT / "selection.json").read_text(encoding="utf-8"))
    run = selection["winner"]
    model = Predictor(run)
    data = PreparedDataset(subset="test")
    if model.metadata["dataset_fingerprint"] != data.report["fingerprint"] or (
            model.metadata["split_sha256"] != digest(data.root / "splits/speaker.csv")):
        raise ValueError("Held-out dataset differs from the training split")
    labels = [int(row["label_id"]) for row in data.records]
    samples = {}
    for condition, snr in TEST:
        inputs = []
        key = condition if snr is None else f"{condition}{snr}"
        for row in data.records:
            file_id = row["file_id"]
            if condition == "clean":
                with np.load(data.root / "features" / f"{file_id}.npz", allow_pickle=False) as source:
                    frames = source["mfcc"]
            else:
                frames = mfcc_features(data.noisy_audio(file_id, condition, snr), data.config)
            inputs.append({"mfcc": frames})
        predicted, _ = model.predict_batch(inputs)
        samples[key] = {"n": len(labels), **metrics(labels, predicted)}
        print(f"{key}: accuracy={samples[key]['accuracy']:.4f} F1={samples[key]['macro_f1']:.4f}", flush=True)
    previous = previous_metrics()
    conditions = {key: {"current": result, "previous": previous[key]} for key, result in samples.items()}
    promote({"split_sha256": model.metadata["split_sha256"], "checkpoint_sha256": run["checkpoint_sha256"],
             "validation": selection, "conditions": conditions})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blend", action="store_true", help="Select the score mixture on validation speakers.")
    parser.add_argument("--evaluate", action="store_true", help="Test the frozen winner and activate only on improvement.")
    args = parser.parse_args()
    with threadpool_limits(4):
        (evaluate if args.evaluate else select_blend if args.blend else select)()
