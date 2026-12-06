"""Evaluate the frozen speaker CNN choice on the seven held-out conditions, on desktop CPU."""
import argparse
import json
import shutil

from filelock import FileLock
import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits
import torch

from ser.dataset import PreparedDataset
from ser.features import evaluation_starts, log_mel_window
from ser.inference import PROJECT, Predictor
from ser.splits import LABELS
from ser.training_common import digest, metrics, write_json
from .evaluate_models import CONDITIONS


def publish(run, selection_path):
    # Keep the active model usable when a training directory is moved or retrained.
    source = PROJECT / run["run_directory"]
    directory = PROJECT / "models/voice_cnn" / run["checkpoint_sha256"][:16]
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("metadata.json", run["checkpoint"]):
        target = directory / name
        if not target.exists():
            temp = target.with_suffix(target.suffix + ".partial")
            shutil.copyfile(source / name, temp)
            temp.replace(target)
    release = {**run, "run_directory": directory.relative_to(PROJECT).as_posix()}
    Predictor(release)
    write_json(PROJECT / "runs/cnn_voice_current.json", {"run": release, "selection_sha256": digest(selection_path)})


def evaluate(activate):
    selection_path = PROJECT / "runs/voice_cnn/final_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    trials = [selection[k] for k in ("baseline", "candidate", "refined")]
    selected = max(trials, key=lambda run: run["selection_score"])
    if selected != selection["selected"]:
        raise ValueError("Test evaluation requires the frozen validation winner.")
    data = PreparedDataset(split="speaker", subset="test")
    split_hash = digest(data.root / "splits/speaker.csv")
    runs = {"baseline": trials[0], "selected": selected}
    predictors = {r["checkpoint_sha256"]: Predictor(r) for r in runs.values()}
    for p in predictors.values():
        if (p.metadata["dataset_fingerprint"] != data.report["fingerprint"] or p.metadata["split_sha256"] != split_hash
                or p.metadata["normalization"] != data.normalization or p.config != data.config):
            raise ValueError("Checkpoint and test provenance differ.")
    labels = [int(row["label_id"]) for row in data.records]
    conditions = []
    for kind, snr in CONDITIONS:
        predictions = {key: [] for key in predictors}
        for start in range(0, len(data), 32):
            features = []
            for row in data.records[start:start + 32]:
                file_id = row["file_id"]
                if kind == "clean":
                    with np.load(data.root / "features" / f"{file_id}.npz", allow_pickle=False) as record:
                        mel = record["log_mel"]
                else:
                    wave = data.noisy_audio(file_id, kind, snr)
                    mel = np.stack([log_mel_window(wave, offset, data.config)
                                    for offset in evaluation_starts(len(wave), data.config)])
                features.append({"log_mel": mel})
            for key, p in predictors.items():
                predicted, _ = p.predict_batch(features)
                predictions[key].extend(predicted.tolist())
        conditions.append({"condition": kind, "snr_db": snr, **{
            name: metrics(labels, predictions[run["checkpoint_sha256"]]) for name, run in runs.items()}})
        print(f"{kind} {snr}: selected macro-F1 {conditions[-1]['selected']['macro_f1']:.4f}", flush=True)

    example = data.root / "samples/1003_DFA_NEU_XX_white10.wav"
    wave, rate = sf.read(example, dtype="float32")
    examples = {name: predictors[r["checkpoint_sha256"]].predict_waveform(wave, rate) for name, r in runs.items()}
    clean_file = PROJECT / "data/raw/CREMA-D/AudioWAV/1003_DFA_NEU_XX.wav"
    wave, rate = sf.read(clean_file, dtype="float32")
    clean_example = predictors[selected["checkpoint_sha256"]].predict_waveform(wave, rate)
    out = PROJECT / "reports/voice_cnn"
    out.mkdir(parents=True, exist_ok=True)
    n_speakers = len({row["speaker_id"] for row in data.records})
    write_json(out / "evaluation.json", {"n_test": len(data), "test_speakers": n_speakers,
               "classes": LABELS, "dataset_fingerprint": data.report["fingerprint"], "split_sha256": split_hash,
               "selection": selection, "conditions": conditions,
               "example": {example.name: examples, clean_file.name: {"selected": clean_example}}})
    lines = ["# Проверка CNN для приложения", "",
             f"Количество записей в обучающей выборке — {selected['train_files']}, в валидационной — "
             f"{selected['validation_files']}. В этих выборках разные дикторы. Критерий выбора — среднее macro-F1 по трём "
             "условиям валидации. У каждого из шести классов одинаковый вес в macro-F1.", "",
             "| CNN | Чистая речь | Белый шум 0 дБ | Розовый шум 0 дБ | Среднее |",
             "|---|---:|---:|---:|---:|"]
    for name, r in zip(("Прежняя", "Аугментация темпа и громкости", "Дообучение и усреднение весов"), trials):
        vals = [r["validation_conditions"][key]["macro_f1"] for key in ("clean", "white", "pink")]
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in [*vals, r["selection_score"]]) + " |")
    lines.extend(["", f"По валидации выбран запуск `{selected['run_directory']}`.",
                  "", "## Проверка на незнакомых дикторах", "",
                  f"Обе CNN проверены на CPU на тех же {len(data)} записях от {n_speakers} тестовых дикторов. "
                  "Громкость шума воспроизведена по манифесту CREMA-D проекта. Тестовое разбиение использовалось "
                  "и в предыдущем аудите. Отдельной размеченной выборки телефонных записей в проекте нет.", "",
                  "| Условие | Прежняя macro-F1 | Выбранная macro-F1 | Прежняя accuracy | Выбранная accuracy |",
                  "|---|---:|---:|---:|---:|"])
    names = {"clean": "Чистая речь", "white": "Белый шум", "background": "Шум кондиционера"}
    for row in conditions:
        name = names[row["condition"]]
        if row["snr_db"] is not None:
            name += f", {row['snr_db']} дБ"
        a, b = row["baseline"], row["selected"]
        lines.append(f"| {name} | {a['macro_f1']:.4f} | {b['macro_f1']:.4f} | {a['accuracy']:.1%} | {b['accuracy']:.1%} |")
    lines.extend(["", "## Запись со скриншота", "",
                  f"Файл `{example.name}` размечен как NEU. Это вариант с белым шумом при 10 дБ."])
    for name, key in (("Прежняя", "baseline"), ("Выбранная", "selected")):
        pred = examples[key]
        lines.append(f"{name} CNN выбрала {pred['emotion']} ({pred['scores'][pred['emotion']]:.1%}), "
                     f"оценка NEU составила {pred['scores']['NEU']:.1%}.")
    lines.append(f"На исходной чистой записи выбранная CNN оценила класс {clean_example['emotion']} "
                 f"выше других ({max(clean_example['scores'].values()):.1%}).")
    lines.extend(["", "Оригинал без добавленного шума оценивали девять слушателей CREMA-D. "
                  "Пять выбрали нейтральную речь, двое — гнев, один — отвращение и один — страх. "
                  "Целевая метка проекта — сыгранная эмоция NEU. "
                  "[Голоса по аудио, строка 100222](https://github.com/CheyneyComputerScience/CREMA-D/blob/master/processedResults/tabulatedVotes.csv#L223)."])
    lines.extend(["", "В JSON сохранены матрицы ошибок и контрольные суммы весов. "
                  "[Численные результаты](evaluation.json) · [Учебное сравнение CNN, GMM и SVM](../quality_audit/REPORT.md)."])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if activate:
        publish(selected, selection_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with FileLock("runs/voice_cnn/train.lock", timeout=0), threadpool_limits(2):
        evaluate(args.activate)
