"""Compare recognition and probability calibration at file level using desktop CPU inference."""
import argparse
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

from filelock import FileLock
import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits
import torch

from ser.confidence import confidence_metrics, scale_probabilities
from ser.dataset import PreparedDataset
from ser.features import evaluation_starts, log_mel_window
from ser.inference import PROJECT, Predictor
from ser.splits import LABELS
from ser.training_common import digest, metrics, write_json
from .evaluate_models import CONDITIONS
from .evaluate_voice_cnn import publish


def waveform_features(wave, config):
    return {"log_mel": np.stack([log_mel_window(wave, offset, config)
                                 for offset in evaluation_starts(len(wave), config)])}


def compare(items, models):
    buffers = {key: [] for key in models}
    labels, speakers, file_ids, batch = [], [], [], []

    def flush():
        for name, model in models.items():
            _, p = model.predict_batch(batch, calibrate=False)
            buffers[name].append(p)
        batch.clear()

    for file_id, speaker, target, features in items:
        labels.append(target)
        speakers.append(speaker)
        file_ids.append(file_id)
        batch.append(features)
        if len(batch) == 16:
            flush()
    if batch:
        flush()
    labels = np.asarray(labels)
    speakers = np.asarray(speakers)
    scores = {key: np.concatenate(value) for key, value in buffers.items()}
    scores["previous"] = scale_probabilities(scores["previous"], models["previous"].metadata.get("temperature", 1.))
    scores["calibrated"] = scale_probabilities(scores["candidate"], models["candidate"].metadata["temperature"])
    result = {"n": len(labels), "speakers": len(np.unique(speakers))}
    for key, probs in scores.items():
        result[key] = {**metrics(labels, probs.argmax(1)), **confidence_metrics(labels, probs)}
    # Resample whole speakers in pairs; recordings of the same speaker are correlated.
    differences = (scores["calibrated"].argmax(1) == labels).astype(int) - (scores["previous"].argmax(1) == labels)
    groups = [differences[speakers == speaker] for speaker in np.unique(speakers)]
    indices = np.random.default_rng(71).integers(len(groups), size=(5000, len(groups)))
    deltas = np.array([g.sum() for g in groups])[indices].sum(1) / np.array([len(g) for g in groups])[indices].sum(1)
    result["paired_accuracy_difference_95pct"] = np.quantile(deltas, [.025, .975]).tolist()
    predictions = {key: dict(zip(file_ids, scores[key].argmax(1).tolist())) for key in ("previous", "calibrated")}
    return result, predictions


def listener_agreement(predictions):
    path = PROJECT / "data/raw/CREMA-D/processedResults/tabulatedVotes.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        votes = {r["fileName"]: np.array([int(r[c]) for c in ("A", "D", "F", "H", "N", "S")])
                 for r in csv.DictReader(stream) if r[""].startswith("1")}
    summary = {}
    for name, values in predictions.items():
        shares, plurality_matches = [], []
        for key, prediction in values.items():
            v = votes[key]
            if v.sum():
                shares.append(v[prediction] / v.sum())
                if np.count_nonzero(v == v.max()) == 1:
                    plurality_matches.append(prediction == v.argmax())
        summary[name] = {"mean_vote_share": float(np.mean(shares)),
                         "unique_plurality_accuracy": float(np.mean(plurality_matches)),
                         "unique_plurality_files": len(plurality_matches)}
    return summary


def crema_items(data, kind, snr):
    for r in data.records:
        key = r["file_id"]
        if kind == "clean":
            with np.load(data.root / "features" / f"{key}.npz", allow_pickle=False) as source:
                features = {"log_mel": source["log_mel"]}
        else:
            features = waveform_features(data.noisy_audio(key, kind, snr), data.config)
        yield key, r["speaker_id"], int(r["label_id"]), features


def emodb_items(archive, config):
    # One independent, previously unused corpus; retain only the six matching labels.
    import hashlib
    if hashlib.md5(archive.read_bytes()).hexdigest() != "9d21362dbc5676ef3ab4745d83ced0db":
        raise ValueError("Expected the Berlin EmoDB 1.3.0 archive")
    codes = {"anger": "ANG", "disgust": "DIS", "fear": "FEA", "happiness": "HAP", "neutral": "NEU", "sadness": "SAD"}
    with ZipFile(archive) as z:
        for row in csv.DictReader(StringIO(z.read("emodb/db.emotion.csv").decode())):
            if row["emotion"] == "boredom":
                continue
            key = row["file"]
            wave, rate = sf.read(BytesIO(z.read("emodb/" + key)), dtype="float32")
            if rate != config.sample_rate or wave.ndim != 1:
                raise ValueError(f"Unexpected audio format in {key}")
            yield key, Path(key).name[:2], LABELS[codes[row["emotion"]]], waveform_features(wave, config)


def write_report(path, selection, results, sample):
    clean = results["clean"]
    old, raw, new = (clean[key] for key in ("previous", "candidate", "calibrated"))
    rows = ["# Точность распознавания и достоверность процентов", "",
            "Целевая метка — эмоция, заданная актёру. Обе CNN оцениваются по одним и тем же шести классам. "
            "Предобученные фильтры PANNs CNN10 обрабатывают Log-Mel спектрограммы. При дообучении 90% веса в целевой "
            "разметке получила заданная эмоция и 10% — распределение голосов людей, слушавших аудио из обучающей выборки.",
            "", f"Для выбора эпохи использованы {selection['selection_files']} записей валидации. Отдельные "
            f"{selection['calibration_files']} записей четырёх дикторов использованы для калибровки новой CNN. "
            f"Температура {selection['temperature']:.3f} подобрана по логарифмической потере на чистом звуке, "
            "белом и розовом шуме. Она меняет распределение процентов, сохраняя порядок классов.",
            "", f"Среднее валидационное macro-F1 прежней CNN — {selection['old_score']:.4f}, "
            f"новой — {selection['candidate']['selection_score']:.4f}.",
            "", "## Контрольное сравнение", "",
            "Тест CREMA-D содержит 1 142 записи от 14 других дикторов. Это то же разбиение, что и в предыдущих "
            "версиях проекта. Все результаты получены на CPU. Ниже указаны доля правильных ответов и macro-F1.",
            "", "| Условие | Точность прежней | Точность новой | Macro-F1 прежней | Macro-F1 новой |",
            "|---|---:|---:|---:|---:|"]
    names = {"clean": "Чистая речь", "emodb": "Независимый корпус Berlin EmoDB"}
    names.update({kind + str(snr): f"{name}, {snr} дБ" for kind, name in (("white", "Белый шум"),
                  ("background", "Кондиционер")) for snr in (20, 10, 0)})
    for k, group in results.items():
        a, b = group["previous"], group["calibrated"]
        rows.append(f"| {names[k]} | {a['accuracy']:.1%} | {b['accuracy']:.1%} | {a['macro_f1']:.3f} | {b['macro_f1']:.3f} |")
    lo, hi = clean["paired_accuracy_difference_95pct"]
    rows.extend(["", f"Парный 95%-й бутстреп-интервал изменения точности на чистом звуке при пересэмплировании "
                 f"дикторов: от {lo * 100:+.1f} до {hi * 100:+.1f} процентного пункта."])
    if "emodb" in results:
        group = results["emodb"]
        rows.extend(["", f"Во внешней проверке использованы {group['n']} записей {group['speakers']} актёров "
                     "Berlin EmoDB с шестью совпадающими эмоциями. Скука исключена. Этот корпус использован "
                     "только после выбора весов. [Berlin EmoDB 1.3](https://zenodo.org/records/7447302)."])
    rows.extend(["", "## Что означают проценты", "",
                 "Сравнение на чистых тестовых записях. Для всех трёх показателей меньшее значение лучше. "
                 "ECE — среднее расхождение между заявленной уверенностью и долей верных ответов по десяти интервалам.",
                 "", "| Оценки | Логарифмическая потеря | Brier | ECE |", "|---|---:|---:|---:|"])
    for name, v in (("Прежняя CNN", old), ("Новая CNN до калибровки", raw), ("Новая CNN после калибровки", new)):
        rows.append(f"| {name} | {v['nll']:.3f} | {v['brier']:.3f} | {v['ece_10']:.1%} |")
    rows.extend(["", "| Оценка новой CNN | Число записей | Средняя оценка | Доля правильных ответов |",
                 "|---|---:|---:|---:|"])
    for b in new["bins"]:
        rows.append(f"| {b['lower']:.0%}–{b['lower'] + .1:.0%} | {b['count']} | {b['mean_confidence']:.1%} | {b['accuracy']:.1%} |")
    votes = clean["listener_agreement"]
    rows.extend(["", "## Интонация в восприятии слушателей", "",
                 f"На {votes['calibrated']['unique_plurality_files']} чистых тестовых записях один класс набрал "
                 f"больше голосов слушателей, чем любой другой. Прежняя CNN совпала с их выбором в "
                 f"{votes['previous']['unique_plurality_accuracy']:.1%} случаев, новая — в "
                 f"{votes['calibrated']['unique_plurality_accuracy']:.1%}. Это отдельная оценка воспринимаемой эмоции.",
                 "", "## Пример из приложения", "", "Файл `1003_DFA_NEU_XX_white10.wav` имеет разметку NEU."])
    for key, name in (("previous", "Прежняя"), ("candidate", "Новая")):
        r = sample[key]
        rows.append(f"{name} CNN выбрала {r['emotion']} ({r['scores'][r['emotion']]:.1%}).")
    rows.extend(["", "[Оценки и матрицы ошибок](evaluation.json) · [Предыдущая CNN](../voice_cnn/REPORT.md) · "
                 "[Предобученные веса PANNs](https://doi.org/10.5281/zenodo.3987831)."])
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def evaluate_release(archive, activate):
    frozen = PROJECT / "runs/tone_cnn/selection.json"
    selection = json.loads(frozen.read_text(encoding="utf-8"))
    data = PreparedDataset(split="speaker", subset="test")
    models = {name: Predictor(selection[name]) for name in ("previous", "candidate")}
    for model in models.values():
        if (model.metadata["split_sha256"] != digest(data.root / "splits/speaker.csv")
                or model.config != data.config or model.metadata["normalization"] != data.normalization
                or model.metadata["dataset_fingerprint"] != data.report["fingerprint"]):
            raise ValueError("Test and checkpoint provenance mismatch")
    results = {}
    for kind, snr in CONDITIONS:
        key = kind if snr is None else f"{kind}{snr}"
        results[key], predictions = compare(crema_items(data, kind, snr), models)
        if kind == "clean":
            results[key]["listener_agreement"] = listener_agreement(predictions)
        print(f"{key}: {results[key]['previous']['accuracy']:.3f} -> {results[key]['calibrated']['accuracy']:.3f}",
              flush=True)
    if archive:
        results["emodb"], _ = compare(emodb_items(archive, data.config), models)
    example = data.root / "samples/1003_DFA_NEU_XX_white10.wav"
    wave, rate = sf.read(example, dtype="float32")
    sample = {k: m.predict_waveform(wave, rate) for k, m in models.items()}
    out = PROJECT / "reports/tone_cnn"
    write_json(out / "evaluation.json", {"split_sha256": models["candidate"].metadata["split_sha256"],
               "previous_sha256": selection["previous"]["checkpoint_sha256"],
               "candidate_sha256": selection["candidate"]["checkpoint_sha256"], "validation": selection,
               "conditions": results, "example": {example.name: sample}})
    write_report(out / "REPORT.md", selection, results, sample)
    if activate and selection["promote"]:
        publish(selection["candidate"], frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emodb", type=Path)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with FileLock("runs/tone_cnn/train.lock", timeout=0), threadpool_limits(2):
        evaluate_release(args.emodb, args.activate)
