"""Reproduce the desktop CPU test for a validation-selected CNN refinement."""
import argparse
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from ser.dataset import PreparedDataset
from ser.inference import PROJECT, Predictor, deployed_cnn
from ser.training_common import digest, write_json
from .evaluate_tone_cnn import CONDITIONS, compare, crema_items, emodb_items, listener_agreement
from .evaluate_voice_cnn import publish


def release_checks(results):
    crema = [result for key, result in results.items() if key != "emodb"]
    before = results["clean"]["previous"]
    after = results["clean"]["calibrated"]
    return {
        "clean_accuracy_improved": after["accuracy"] > before["accuracy"],
        "clean_macro_f1_not_lower": after["macro_f1"] >= before["macro_f1"],
        "mean_crema_macro_f1_not_lower": (
            np.mean([r["calibrated"]["macro_f1"] for r in crema])
            >= np.mean([r["previous"]["macro_f1"] for r in crema])
        ),
        "conditioner_0db_noninferiority_1pp": (
            results["background0"]["calibrated"]["macro_f1"] + .01
            >= results["background0"]["previous"]["macro_f1"]
        ),
        "emodb_noninferiority_1_5pp": (
            results["emodb"]["calibrated"]["macro_f1"] + .015
            >= results["emodb"]["previous"]["macro_f1"]
        ),
    }


def evaluation_inputs(selection_path, archive, data):
    return {"selection_sha256": digest(selection_path), "archive_sha256": digest(archive),
            "dataset_fingerprint": data.report["fingerprint"], "device": "cpu"}


def write_report(folder, selection, report):
    candidate = selection["candidate"]
    labels = {"clean": "Чистая речь", "emodb": "Berlin EmoDB"}
    labels.update({f"{kind}{snr}": f"{name}, {snr} дБ"
                   for kind, name in (("white", "Белый шум"), ("background", "Кондиционер"))
                   for snr in (20, 10, 0)})
    rows = [
        "# Точность дообученной CNN", "",
        "Модель дообучена на CREMA-D с шумами из обучающей части MS-SNSD. "
        "Эпоха выбрана по дикторам валидации. Для итоговой оценки использован CPU, как в приложении.", "",
        f"Средний Macro-F1 на валидации изменился "
        f"с {selection['old_score']:.4f} до {candidate['selection_score']:.4f}. "
        f"Температура калибровки {selection['temperature']:.4f}.", "",
        "| Условие | Записей | Прежняя accuracy | Текущая accuracy | Прежний Macro-F1 | Текущий Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if "merged_from" in candidate["parameters"]:
        sources = candidate["parameters"]["merged_from"]
        rows[4:4] = ["В итоговый файл вошли веса " + ", ".join(
            f"`{source['checkpoint_sha256'][:12]}` (эпоха {source['best_epoch']}, доля {source['weight']:.1%})"
            for source in sources) + ".", ""]
    if "batchnorm_refresh" in candidate["parameters"]:
        files = candidate["parameters"]["batchnorm_refresh"]["training_files"]
        rows[6:6] = [f"Статистики BatchNorm пересчитаны на {files} обучающих записях.", ""]
    for key, condition in report["conditions"].items():
        old, new = condition["previous"], condition["calibrated"]
        rows.append(f"| {labels[key]} | {condition['n']} | {old['accuracy']:.2%} | {new['accuracy']:.2%} | "
                    f"{old['macro_f1']:.4f} | {new['macro_f1']:.4f} |")
    interval = report["conditions"]["clean"]["paired_accuracy_difference_95pct"]
    rows.extend(["", f"Парный 95%-й бутстреп-интервал изменения точности на чистой речи "
                 f"от {interval[0]*100:+.2f} до {interval[1]*100:+.2f} п.п. Единица пересэмплирования — диктор.",
                 "", "[Матрицы ошибок, UAR и калибровка](evaluation.json) · "
                 "[Исходная CNN](../tone_cnn/REPORT.md).", ""])
    (folder / "REPORT.md").write_text("\n".join(rows), encoding="utf-8")


def evaluate(selection_path, archive, activate):
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if not selection["promote"]:
        raise ValueError("This checkpoint did not pass validation selection")
    previous, candidate = selection["previous"], selection["candidate"]
    if candidate["parameters"]["parent_sha256"] != previous["checkpoint_sha256"]:
        raise ValueError("The candidate was trained from a different parent")
    data = PreparedDataset(split="speaker", subset="test")
    split_sha = digest(data.root / "splits/speaker.csv")
    models = {key: Predictor(run) for key, run in (("previous", previous), ("candidate", candidate))}
    for model in models.values():
        if (model.metadata["split_sha256"] != split_sha or model.config != data.config
                or model.metadata["normalization"] != data.normalization
                or model.metadata["dataset_fingerprint"] != data.report["fingerprint"]):
            raise ValueError("Test and checkpoint provenance mismatch")

    inputs = evaluation_inputs(selection_path, archive, data)
    progress_path = selection_path.parent / "test_progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
    cached = progress.get("conditions", {}) if progress.get("inputs") == inputs else {}
    results = {}
    for kind, snr in CONDITIONS:
        key = kind if snr is None else f"{kind}{snr}"
        if key not in cached:
            result, predictions = compare(crema_items(data, kind, snr), models)
            if key == "clean":
                result["listener_agreement"] = listener_agreement(predictions)
            cached[key] = result
            write_json(progress_path, {"inputs": inputs, "conditions": cached})
        result = cached[key]
        results[key] = result
        print(f"{key}: {result['previous']['accuracy']:.4f} -> {result['calibrated']['accuracy']:.4f}",
              flush=True)
    if "emodb" not in cached:
        cached["emodb"], _ = compare(emodb_items(archive, data.config), models)
        write_json(progress_path, {"inputs": inputs, "conditions": cached})
    emodb = cached["emodb"]
    results["emodb"] = emodb
    print(f"emodb: {emodb['previous']['accuracy']:.4f} -> {emodb['calibrated']['accuracy']:.4f}", flush=True)
    checks = {name: bool(value) for name, value in release_checks(results).items()}
    report = {"split_sha256": split_sha, "previous_sha256": previous["checkpoint_sha256"],
              "candidate_sha256": candidate["checkpoint_sha256"], "validation": selection,
              "conditions": results, "release_checks": checks}
    write_json(selection_path.parent / "evaluation.json", report)
    print(json.dumps(checks), flush=True)
    if activate and all(checks.values()):
        if deployed_cnn()["checkpoint_sha256"] != previous["checkpoint_sha256"]:
            raise ValueError("The desktop checkpoint changed while the evaluation was running")
        folder = PROJECT / "reports" / "tone_refined"
        write_json(folder / "evaluation.json", report)
        write_report(folder, selection, report)
        publish(candidate, selection_path)
        print("Activated the refined CNN.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--emodb", type=Path, required=True)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with FileLock(str(args.selection.parent / "train.lock"), timeout=0), threadpool_limits(4):
        evaluate(args.selection, args.emodb, args.activate)
