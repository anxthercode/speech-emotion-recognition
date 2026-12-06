"""Verify the six selected models, their validation selection, held-out reports and GUI inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from qt_gui.audio import load_preview
from ser.augmentation import validation_waveform
from ser.dataset import PreparedDataset
from ser.features import mfcc_features
from ser.inference import MODELS, PROJECT, Predictor, demo_run, deployed_experiment, robust_candidates
from ser.splits import LABELS
from ser.training_common import digest, write_json


SPLITS = ("speaker", "random")
CONDITIONS = [("clean", "")] + [(k, s) for k in ("white", "background") for s in ("20", "10", "0")]
EXAMPLE = "1003_DFA_SAD_XX"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def by_key(rows, key):
    indexed = {}
    for row in rows:
        k = key(row)
        require(k not in indexed, f"Duplicate key {k}")
        indexed[k] = row
    return indexed


def condition(row):
    snr = row["snr_db"]
    return row["model"], row["split"], row["condition"], "" if snr is None else str(snr)


def scores(matrix):
    """Derive metrics from counts, independently of sklearn and the report generator."""
    support, predicted, correct = matrix.sum(1), matrix.sum(0), matrix.diagonal()
    require(np.all(support > 0), "A label is missing from the reference set")
    precision = np.divide(correct, predicted, out=np.zeros(6), where=predicted != 0)
    recall, f1 = correct / support, 2 * correct / (support + predicted)
    return {"macro_f1": f1.mean(), "uar": recall.mean(), "accuracy": correct.sum() / support.sum()}, {
        "support": support, "precision": precision, "recall": recall, "f1": f1}


def match(stored, calculated, context):
    for key, value in calculated.items():
        np.testing.assert_allclose(float(stored[key]), value, rtol=0, atol=1e-12,
                                   err_msg=f"{context} {key}")


def add_prediction(row, records, seen, matrix):
    file_id = row["file_id"]
    require(file_id in records and file_id not in seen, f"Missing, duplicated or foreign ID {file_id}")
    reference = records[file_id]
    require((reference["label_id"], reference["speaker_id"]) == (row["y_true"], row["speaker_id"]),
            f"Reference mismatch for {file_id}")
    predicted = int(row["y_pred"])
    require(0 <= predicted < len(LABELS), f"Unknown prediction {predicted}")
    seen.add(file_id)
    matrix[int(row["y_true"]), predicted] += 1


def check_test(folder, evaluation, datasets, runs):
    expected = {(r["model"], r["split"], k, snr) for r in runs for k, snr in CONDITIONS}
    records = {s: by_key(datasets[s].records, lambda r: r["file_id"]) for s in SPLITS}
    matrices = {k: np.zeros((6, 6), dtype=int) for k in expected}
    seen = {k: set() for k in expected}
    sample = {}
    seeds = {(r["model"], r["split"]): r["seed"] for r in runs}
    for row in csv_rows(folder / "test_predictions.csv"):
        k = condition(row)
        require(k in expected and int(row["seed"]) == seeds[k[:2]], f"Unexpected prediction series {k}")
        add_prediction(row, records[k[1]], seen[k], matrices[k])
        if k[1] == "speaker" and row["file_id"] == EXAMPLE and k[2:] in (("clean", ""), ("background", "0")):
            sample[k] = row
    tables = [by_key(rows, condition) for rows in (
        evaluation["results"], evaluation["summary"], csv_rows(folder / "test_summary.csv"),
        csv_rows(folder / "test_per_seed.csv"))]
    classes = by_key(csv_rows(folder / "test_per_class.csv"), lambda r: (*condition(r), r["class"]))
    require(all(set(t) == expected for t in tables), "Summary conditions differ from the evaluation grid")
    require(set(classes) == {(*k, c) for k in expected for c in LABELS}, "Incomplete per-class results")
    for k in sorted(expected):
        matrix = matrices[k]
        require(seen[k] == records[k[1]].keys(), f"Missing test recordings in {k}")
        np.testing.assert_array_equal(tables[0][k]["confusion_matrix"], matrix)
        np.testing.assert_allclose(tables[0][k]["confusion_normalized"], matrix / matrix.sum(1)[:, None])
        overall, class_values = scores(matrix)
        for table in tables:
            row = table[k]
            match(row, {**overall, "n_test": len(seen[k])}, k)
            if "seed" in row:
                require(int(row["seed"]) == seeds[k[:2]], f"Wrong seed in {k}")
            if "n_seeds" in row:
                clean, _ = scores(matrices[(*k[:2], "clean", "")])
                match(row, {"n_seeds": 1, "f1_drop_pp": 100 * (clean["macro_f1"] - overall["macro_f1"])}, k)
        for code, index in LABELS.items():
            row = classes[(*k, code)]
            require(int(row["seed"]) == seeds[k[:2]], f"Wrong seed for {k}/{code}")
            match(row, {name: values[index] for name, values in class_values.items()}, (*k, code))
    return sample, sum(len(v) for v in seen.values())


def validation_metrics(trial):
    return trial.get("validation_conditions") or trial["validation_by_condition"]


def validate_selection(run, validation, predictor):
    directory = PROJECT / run["run_directory"]
    selection = read_json(directory.parent / "selection.json")
    records = by_key(validation.records, lambda r: r["file_id"])
    labels = np.array([int(r["label_id"]) for r in records.values()])
    ranking = []
    for trial in selection["trials"]:
        conditions = validation_metrics(trial)
        require(set(conditions) == {"clean", "white", "pink"}, "Unexpected validation conditions")
        f1s = []
        for kind in ("clean", "white", "pink"):
            matrix = np.asarray(conditions[kind]["confusion_matrix"])
            np.testing.assert_array_equal(matrix.sum(1), np.bincount(labels, minlength=6))
            overall, _ = scores(matrix)
            match(conditions[kind], overall, (trial["run_directory"], kind))
            f1s.append(overall["macro_f1"])
        score = np.mean(f1s)
        match(trial, {"selection_score": score}, trial["run_directory"])
        ranking.append((score, f1s[0] if run["model"] != "cnn" else 0))
    best = selection["trials"][max(range(len(ranking)), key=ranking.__getitem__)]
    require(best == run, f"Evaluated checkpoint differs from validation winner: {directory}")
    for kind, recorded in validation_metrics(run).items():
        matrix = np.zeros((6, 6), dtype=int)
        if run["model"] == "cnn" or kind == "clean":
            path = directory / (f"validation_{kind}.csv" if run["model"] == "cnn" else "validation_predictions.csv")
            seen = set()
            for row in csv_rows(path):
                add_prediction(row, records, seen, matrix)
            require(seen == records.keys(), f"Incomplete validation predictions for {directory}/{kind}")
        else:
            # Classical training stores the noisy validation matrices without per-record predictions.
            batch_size = 32
            for start in range(0, len(validation), batch_size):
                batch = validation.records[start:start + batch_size]
                features = []
                for row in batch:
                    file_id = row["file_id"]
                    with np.load(validation.root / "features" / f"{file_id}.npz") as cache:
                        mixed = validation_waveform(cache["waveform"], file_id, kind)
                    mfcc = mfcc_features(mixed, validation.config)
                    features.append({"mfcc": mfcc, "svm": np.concatenate([mfcc.mean(0), mfcc.std(0)])})
                predicted, _ = predictor.predict_batch(features)
                np.add.at(matrix, (labels[start:start + len(batch)], predicted), 1)
        np.testing.assert_array_equal(matrix, recorded["confusion_matrix"], err_msg=f"{directory}/{kind}")
    return float(run["selection_score"])


def verify(folder, require_active):
    evaluation = read_json(folder / "evaluation.json")
    runs = evaluation["runs"]
    require(evaluation.get("experiment") == "robust" and runs == read_json(folder / "selection.json")["runs"],
            "The evaluation and frozen selection disagree")
    require(runs == robust_candidates(), "The training winners and evaluated runs differ")
    tests = {split: PreparedDataset(split=split, subset="test") for split in SPLITS}
    require(all(d.report["fingerprint"] == evaluation["dataset_fingerprint"] for d in tests.values()),
            "Prepared dataset has changed")
    sample, n_predictions = check_test(folder, evaluation, tests, runs)
    pointer = PROJECT / "runs/recognition_current.json"
    active = pointer.exists() and read_json(pointer)["experiment"] == "robust"
    require(active or not require_active, "Robust models are not activated")
    if active:
        bundle_runs, bundle_summary = deployed_experiment()
        require(bundle_runs == runs and bundle_summary.resolve() == (folder / "test_summary.csv").resolve(),
                "Research checkpoints or table differ from the evaluated report")
    selection, gui = {}, {}
    for split in SPLITS:
        val = PreparedDataset(split=split, subset="validation")
        for name in MODELS:
            run = demo_run(bundle_runs if active else runs, name, split)
            predictor = Predictor(run, "cpu")
            require(predictor.metadata["split_sha256"] == digest(tests[split].root / "splits" / f"{split}.csv"),
                    f"Checkpoint split mismatch for {name}/{split}")
            selection[f"{name}/{split}"] = validate_selection(run, val, predictor)
            if split == "speaker":
                for kind, snr in (("clean", ""), ("background", "0")):
                    path = tests[split].root / "samples" / f"{EXAMPLE}_{kind}{snr}.wav"
                    preview = load_preview(str(path))
                    result = predictor.compare_waveform(preview.waveform, preview.sample_rate)["clean"]
                    recorded = sample[(name, split, kind, snr)]
                    require(result["emotion"] == list(LABELS)[int(recorded["y_pred"])] and
                            result["score_type"] == recorded["score_type"], f"CPU/test mismatch for {name}/{path.name}")
                    delta = max(abs(v - float(recorded[f"score_{code}"])) for code, v in result["scores"].items())
                    # The test CNN may use CUDA mixed precision. The GUI always uses CPU float32.
                    require(delta <= (.005 if name == "cnn" else 1e-5), f"CPU/test score mismatch: {delta}")
                    gui[f"{name}/{kind}{snr}"] = {**result, "max_abs_score_delta": delta}
    return {"test_conditions": len(evaluation["results"]), "test_predictions": n_predictions,
            "test_files": {s: len(d) for s, d in tests.items()}, "validation_selection_scores": selection,
            "active_research_bundle": active, "sample_cpu": gui}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=PROJECT / "reports/quality_audit")
    parser.add_argument("--require-active", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        result = verify(args.folder, args.require_active)
    path = args.folder / "verification.json"
    write_json(path, result)
    print(f"Verified {result['test_predictions']} test predictions and six validation winners: {path}")


if __name__ == "__main__":
    main()
