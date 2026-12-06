"""Evaluate the final stage-2 checkpoints on clean and noisy held-out audio."""
import argparse
import csv
import json
from pathlib import Path
import platform
import time

from filelock import FileLock
import numpy as np
import scipy
import sklearn
from sklearn.metrics import precision_recall_fscore_support
from threadpoolctl import threadpool_limits
import torch

from ser.dataset import PreparedDataset
from ser.inference import MODELS, PROJECT, Predictor, final_runs, robust_candidates
from ser.training_common import digest, metrics, write_json
from ser.splits import LABELS

CONDITIONS = [("clean", None)] + [(kind, snr) for kind in ("white", "background") for snr in (20, 10, 0)]
METRICS = ("macro_f1", "uar", "accuracy")


def csv_output(path, rows):
    pending = path.with_suffix(".csv.partial")
    with pending.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def export_search(output, runs):
    """Retain all validation candidates in the shareable report, before accessing test."""
    rows = []
    for run in runs:
        name = run["model"]
        folder = Path(run["run_directory"]).parent
        selection = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        trials = selection["trials"]
        winner = max(trials, key=lambda r: (r["selection_score"], r["validation"]["macro_f1"])
                     if name != "cnn" else (r["selection_score"],))
        if winner["run_directory"] != run["run_directory"] or winner["checkpoint_sha256"] != run["checkpoint_sha256"]:
            raise ValueError(f"Selected checkpoint differs from the validation winner: {folder}")
        for trial in trials:
            values = trial.get("validation_conditions") or trial["validation_by_condition"]
            rows.append({"model": name, "split": run["split"], "seed": trial["seed"],
                         "recipe": trial.get("training_recipe", "augmented"),
                         **{k: trial["parameters"].get(k) for k in ("learning_rate", "n_components", "C", "gamma")},
                         "best_epoch": trial.get("best_epoch"),
                         **{f"f1_{kind}": values[kind]["macro_f1"] for kind in ("clean", "white", "pink")},
                         "selection_score": trial["selection_score"],
                         "selected": trial["run_directory"] == run["run_directory"]})
    csv_output(output / "validation_search.csv", rows)


def evaluate(output, device, experiment="baseline"):
    runs = robust_candidates() if experiment == "robust" else final_runs()
    output.mkdir(parents=True, exist_ok=True)
    if experiment == "robust":
        export_search(output, runs)
        write_json(output / "selection.json", {
            "criterion": "mean validation Macro-F1 on clean, white 0 dB, pink 0 dB",
            "runs": runs,
        })
    per_seed, timings, per_class = [], [], []
    fingerprint = None
    prediction_fields = ["model", "split", "seed", "condition", "snr_db", "file_id", "speaker_id",
                         "y_true", "y_pred", "score_type", *[f"score_{code}" for code in LABELS]]
    pending = output / "test_predictions.csv.partial"
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=prediction_fields)
        writer.writeheader()
        for split in ("speaker", "random"):
            data = PreparedDataset(split=split, subset="test")
            fingerprint = data.report["fingerprint"]
            split_hash = digest(data.root / "splits" / f"{split}.csv")
            predictors = [Predictor(r, device if r["model"] == "cnn" else "cpu") for r in runs if r["split"] == split]
            for p in predictors:
                if (p.metadata["dataset_fingerprint"] != fingerprint or p.metadata["split_sha256"] != split_hash
                        or p.metadata["normalization"] != data.normalization or p.config != data.config):
                    raise ValueError("Prepared test data do not match the checkpoint provenance.")
            labels = [int(row["label_id"]) for row in data.records]
            for kind, snr in CONDITIONS:
                predictions = [[] for _ in predictors]
                inference_seconds = [0.0] * len(predictors)
                preprocessing_seconds = 0.0
                for start in range(0, len(data), 32):
                    records = data.records[start:start + 32]
                    started = time.perf_counter()
                    features = [data.features(row["file_id"], kind, snr) for row in records]
                    preprocessing_seconds += time.perf_counter() - started
                    for i, p in enumerate(predictors):
                        started = time.perf_counter()
                        predicted, scores = p.predict_batch(features)
                        inference_seconds[i] += time.perf_counter() - started
                        predictions[i].extend(predicted.tolist())
                        for row, target, values in zip(records, predicted, scores):
                            writer.writerow({"model": p.name, "split": split, "seed": p.run["seed"], "condition": kind,
                                             "snr_db": snr, "file_id": row["file_id"], "speaker_id": row["speaker_id"],
                                             "y_true": row["label_id"], "y_pred": int(target), "score_type": p.score_type,
                                             **{f"score_{code}": value for code, value in zip(LABELS, values)}})
                for i, p in enumerate(predictors):
                    key = {"model": p.name, "split": split, "seed": p.run["seed"], "condition": kind, "snr_db": snr}
                    result = metrics(labels, predictions[i])
                    confusion = np.asarray(result["confusion_matrix"])
                    normalized = confusion / confusion.sum(axis=1, keepdims=True)
                    per_seed.append({**key, "n_test": len(data), **result, "confusion_normalized": normalized.tolist()})
                    precision, recall, f1, support = precision_recall_fscore_support(labels, predictions[i], labels=list(range(6)), zero_division=0)
                    for j, code in enumerate(LABELS):
                        per_class.append({**key, "class": code, "precision": precision[j], "recall": recall[j],
                                          "f1": f1[j], "support": support[j]})
                    timings.append({**key, "device": p.device, "batch_size": 32,
                                    "preprocessing_seconds_shared": preprocessing_seconds,
                                    "inference_seconds": inference_seconds[i]})
                print(f"{split}/{kind}/{snr}: {len(data)} recordings, {len(predictors)} checkpoints", flush=True)
    pending.replace(output / "test_predictions.csv")
    summary = []
    for name in MODELS:
        for split in ("speaker", "random"):
            clean = None
            for kind, snr in CONDITIONS:
                rows = [r for r in per_seed if (r["model"], r["split"], r["condition"], r["snr_db"]) == (name, split, kind, snr)]
                values = {metric: float(np.mean([r[metric] for r in rows])) for metric in METRICS}
                deviations = {f"{metric}_std": float(np.std([r[metric] for r in rows], ddof=1)) if len(rows) > 1 else None
                              for metric in METRICS}
                if kind == "clean":
                    clean = values["macro_f1"]
                summary.append({"model": name, "split": split, "condition": kind, "snr_db": snr,
                                "n_test": rows[0]["n_test"], "n_seeds": len(rows), **values, **deviations,
                                "f1_drop_pp": (clean - values["macro_f1"]) * 100})
    csv_output(output / "test_summary.csv", summary)
    csv_output(output / "test_per_seed.csv", [{k: v for k, v in r.items() if not k.startswith("confusion")} for r in per_seed])
    csv_output(output / "test_per_class.csv", per_class)
    csv_output(output / "timings.csv", timings)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
                "scipy": scipy.__version__, "sklearn": sklearn.__version__}
    write_json(output / "evaluation.json", {"experiment": experiment, "dataset_fingerprint": fingerprint,
                                            "versions": versions, "runs": runs, "results": per_seed, "summary": summary})
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--experiment", choices=("robust", "baseline"), default="robust")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--activate", action="store_true",
                        help="Activate the evaluated research bundle for the comparison and prediction tools")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu.")
    torch.set_num_threads(2)
    default_folder = "quality_audit" if args.experiment == "robust" else "stage3"
    output = args.output or PROJECT / "reports" / default_folder
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(PROJECT / "runs/evaluation.lock"), timeout=0), threadpool_limits(limits=2):
        runs = evaluate(output, args.device, args.experiment)
        if args.activate:
            table = (output / "test_summary.csv").resolve()
            write_json(PROJECT / "runs/recognition_current.json", {
                "experiment": args.experiment, "runs": runs,
                "summary": table.relative_to(PROJECT).as_posix() if table.is_relative_to(PROJECT) else str(table),
                "summary_sha256": digest(table),
            })


if __name__ == "__main__":
    main()
