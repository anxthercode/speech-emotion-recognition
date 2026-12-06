"""Generate figures and a Russian project report from the held-out evaluation."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ser.dataset import PreparedDataset, read_csv
from ser.inference import PROJECT
from ser.splits import LABELS
from ser.training_common import metrics

NAMES = {"svm": "SVM", "gmm": "GMM", "cnn": "CNN"}
SPLITS = {"speaker": "По дикторам", "random": "Случайное"}
COLORS = {"svm": "#0072B2", "gmm": "#D55E00", "cnn": "#009E73"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(fig, folder, name):
    fig.savefig(folder / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plots(folder, evaluation):
    rows = evaluation["summary"]
    groups = {(r["model"], r["split"], r["condition"], r["snr_db"]): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True, layout="constrained")
    for row, split in enumerate(SPLITS):
        for column, (kind, title) in enumerate((("white", "Белый шум"), ("background", "Шум кондиционера"))):
            ax = axes[row, column]
            for model, name in NAMES.items():
                conditions = [groups[model, split, kind, snr] for snr in (0, 10, 20)] + [groups[model, split, "clean", None]]
                ax.errorbar(range(4), [r["macro_f1"] for r in conditions], marker="o", capsize=3,
                            yerr=[r["macro_f1_std"] or 0 for r in conditions], color=COLORS[model], label=name)
            ax.set(title=f"{SPLITS[split]} · {title}", ylabel="Macro-F1",
                   ylim=(0, min(1, max(.7, max(r["macro_f1"] for r in rows) + .05))),
                   xticks=range(4), xticklabels=["0 дБ", "10 дБ", "20 дБ", "Чистая"])
            ax.grid(axis="y", alpha=.25)
    axes[0, 0].legend(loc="upper left", ncol=3, fontsize=8)
    save(fig, folder, "noise_robustness.png")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for row, split in enumerate(SPLITS):
        for column, (model, name) in enumerate(NAMES.items()):
            ax = axes[row, column]
            matrix = np.mean([r["confusion_normalized"] for r in evaluation["results"]
                              if (r["model"], r["split"], r["condition"]) == (model, split, "clean")], axis=0)
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
            ax.set(title=f"{name} · {SPLITS[split]}", xlabel="Предсказание", ylabel="Истинный класс",
                   xticks=range(6), yticks=range(6), xticklabels=list(LABELS), yticklabels=list(LABELS))
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, f"{value:.0%}", ha="center", va="center", color="white" if value > .55 else "black", fontsize=8)
    fig.colorbar(image, ax=axes, shrink=.75, label="Доля внутри истинного класса")
    save(fig, folder, "confusion_clean.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for run in evaluation["runs"]:
        if run["model"] == "cnn":
            history = read_json(Path(run["run_directory"]) / "history.json")
            ax = axes[list(SPLITS).index(run["split"])]
            epochs = [r["epoch"] for r in history]
            ax.plot(epochs, [r["validation_macro_f1"] for r in history], label=f"Чистая · seed {run['seed']}")
            if "selection_score" in history[0]:
                ax.plot(epochs, [r["selection_score"] for r in history], "--", label="Критерий выбора")
                ax.axvline(run["best_epoch"], color="grey", alpha=.45, label="Выбранная эпоха")
    for ax, split in zip(axes, SPLITS):
        ax.set(title=SPLITS[split], xlabel="Эпоха", ylabel="Validation Macro-F1")
        ax.legend()
    save(fig, folder, "cnn_learning.png")

    run = next(r for r in evaluation["runs"] if r["model"] == "gmm" and r["split"] == "speaker")
    histories = read_json(Path(run["run_directory"]) / "em_history.json")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for group in histories:
        history = group["initializations"][group["selected_initialization"]]["history"]
        ax.plot([r["iteration"] for r in history], [r["mean_log_likelihood"] for r in history], label=list(LABELS)[group["class"]])
    ax.set(xlabel="Итерация EM", ylabel="Средний log-likelihood на кадр", title=f"GMM · по дикторам · seed {run['seed']}")
    ax.legend(ncol=3)
    save(fig, folder, "gmm_learning.png")

    data = PreparedDataset(split="speaker", subset="test")
    file_id = data.records[0]["file_id"]
    matrices = [data.features(file_id)["log_mel"][0], data.features(file_id, "white", 0)["log_mel"][0]]
    maximum = max(float(a.max()) for a in matrices)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, matrix, title in zip(axes, matrices, ("Чистая речь", "Белый шум · 0 дБ")):
        image = ax.imshow(matrix, origin="lower", aspect="auto", extent=(0, 4, 0, 64), vmin=maximum - 80, vmax=maximum)
        ax.set(title=title, xlabel="Время, с", ylabel="Mel-полоса")
    fig.colorbar(image, ax=axes, label="Мощность, дБ")
    fig.suptitle(file_id)
    save(fig, folder, "spectrogram_noise.png")

    metadata = [r for r in read_csv("data/metadata.csv") if r["valid"] == "True"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].bar(list(LABELS), [sum(r["emotion"] == code for r in metadata) for code in LABELS])
    axes[0].set(ylabel="Число записей", title="Эмоции в подготовленном корпусе")
    axes[1].hist([float(r["duration_s"]) for r in metadata], bins=30)
    axes[1].set(xlabel="Длительность, с", ylabel="Число записей", title="Длительность записей")
    save(fig, folder, "dataset_distribution.png")


def report(folder, evaluation):
    rows = evaluation["summary"]
    clean = [r for r in rows if r["condition"] == "clean"]
    robust = evaluation.get("experiment") == "robust"
    protocol = ("Для каждого разбиения отдельно зафиксированы веса с наибольшим средним Macro-F1 на трёх "
                "версиях его валидационной выборки: чистая речь, белый и синтетический розовый шум при 0 дБ. "
                "У каждой версии одинаковый вес. В новом эксперименте у каждой модели один seed (17)."
                if robust else "Гиперпараметры выбраны на валидации разбиения по дикторам. "
                "Для каждого разбиения оценены три запуска CNN и GMM и один запуск SVM.")
    lines = ["# Распознавание эмоций по голосу на CREMA-D", "",
             "Галкин В. А. и Леончук Е. Д. · Основы машинного обучения", "",
             "## Задача и данные", "",
             "По записи речи требуется определить одну из шести сыгранных эмоций. В CREMA-D 7 442 WAV от 91 диктора. "
             "После исключения одной беззвучной записи и трёх пар одинаковых файлов с противоречивыми метками осталось 7 435 WAV. "
             "В каждом протоколе 5 151 запись для обучения, 1 142 для валидации и 1 142 для теста. "
             "Разбиение по дикторам разделяет голоса между частями (63 / 14 / 14 дикторов). "
             "Случайное разбиение стратифицировано по эмоциям. [Описание и разметка CREMA-D]"
             "(https://github.com/CheyneyComputerScience/CREMA-D)", "",
             "## Признаки и модели", "",
             "Сигнал переводится в моно и 16 кГц. После оконного преобразования Фурье спектральная мощность "
             "суммируется треугольными Mel-фильтрами, затем переводится в дБ. CNN получает окна 64 × 397, "
             "обучается с кросс-энтропией и усредняет softmax по окнам записи. Дискретное косинусное преобразование "
             "даёт MFCC. С производными первого и второго порядка получается 39 признаков на кадр.", "",
             "GMM обучает отдельную смесь диагональных гауссиан на класс. E-шаг вычисляет ответственности компонент, "
             "M-шаг обновляет веса, средние и дисперсии. Предсказание максимизирует логарифмическую оценку записи "
             "при равных априорных вероятностях. SVM с ядром RBF использует среднее и стандартное отклонение "
             "каждого признака по кадрам. Стандартизация опирается на обучающую выборку.", "",
             "Для диагональной смеси плотность кадра равна `p(x|c) = Σₖ πₖ N(x|μₖ, diag(σ²ₖ))`. "
             "Ответственность на E-шаге `rᵢₖ = πₖ N(xᵢ|μₖ, diag(σ²ₖ)) / p(xᵢ|c)`. "
             "На M-шаге вычисляются `Nₖ = Σᵢ rᵢₖ`, `πₖ = Nₖ/N` и `μₖ = Σᵢ rᵢₖxᵢ/Nₖ`. Дисперсия считается с теми же весами вокруг нового среднего. "
             "Нижняя граница дисперсии и расчёт в логарифмах стабилизируют алгоритм. "
             "RBF-ядро SVM задаётся формулой `exp(-γ‖x−z‖²)`.", "",
             "## Эксперимент", "",
             protocol + " В пределах разбиения шум добавлен к одним и тем же тестовым записям при SNR 20, 10 и 0 дБ. "
             "Коэффициент шума вычисляется как `sqrt(P_signal / (P_noise * 10**(SNR/10)))`. "
             "Macro-F1 усредняет F1 шести классов. UAR усредняет полноту шести классов. "
             "Коды ANG, DIS, FEA, HAP, NEU, SAD означают гнев, отвращение, страх, радость, нейтральное состояние и грусть.", "",
             "Выбранные гиперпараметры финальных моделей", ""]
    if robust:
        at = lines.index("## Эксперимент")
        lines[at:at] = [
            "Для кадра с оконным спектром X энергия Mel-полосы m равна "
            "`E_m = Σ_k H_m(k)|X(k)|²`, а вход сети равен `10 log₁₀(max(E_m, 10⁻¹⁰))`. "
            "Размещение фильтров задано шкалой `m(f) = 2595 log₁₀(1 + f/700)`. "
            "Свёртка вычисляет взвешенную сумму соседних частотно-временных ячеек. "
            "После трёх блоков свёртки новая CNN сохраняет среднее и стандартное отклонение откликов "
            "в каждой из четырёх частотных полос. Так классификатор получает сведения о том, "
            "где по частоте возник отклик и как сильно он менялся.",
            "", "CNN выдаёт шесть логитов z. Softmax даёт `p_c = exp(z_c) / Σ_j exp(z_j)`. "
            "Потеря для правильной метки y равна `−ln p_y`, градиент по логитам — "
            "`p_c − 1[c=y]`. Обратное распространение вычисляет градиенты весов. Их обновляет AdamW "
            "с убывающим шагом. GMM применяет правило Байеса: для T кадров выбирается класс с максимумом "
            "`(ln P(c) + Σ_t ln p(x_t|c)) / T`, где P(c) = 1/6.", "",
        ]
        at = lines.index("Выбранные гиперпараметры финальных моделей")
        lines[at:at] = [
            "Для CNN шум смешивается с речью заново при обучении, до вычисления спектрограммы. "
            "С вероятностью 40% берётся чистый сигнал, в остальных случаях добавляется белый или "
            "окрашенный шум с SNR от 0 до 20 дБ. Для GMM и SVM сравниваются обучение на чистом сигнале "
            "и обучение на парах из оригинала и его зашумлённой версии. Используются все шесть целевых "
            "меток из имён исходных файлов. Нормализация признаков рассчитана на train каждого разбиения. "
            "Тестовый кондиционер использован только при итоговой оценке.",
            "", "В каждой из двух выборок для подбора — 1 142 записи. Для CNN сравниваются два начальных "
            "шага обучения и выбирается эпоха, для GMM — число компонент, для SVM — C и γ. "
            "Контрольные и зашумлённые варианты GMM и SVM конкурируют по общей метрике. "
            "Параметры и контрольные суммы шести выбранных моделей сохранены до тестирования. "
            "[Все кандидаты на валидации](validation_search.csv) · [Выбранные модели](selection.json)", "",
        ]
    for run in evaluation["runs"]:
        if not robust and (run["split"] != "speaker" or run["seed"] != evaluation["runs"][0]["seed"]):
            continue
        p = run["parameters"]
        keys = {"svm": ("C", "gamma"), "gmm": ("n_components", "variance_floor"),
                "cnn": ("learning_rate", "dropout", "weight_decay", "batch_size")}[run["model"]]
        details = ", ".join(f"{key} = {p[key]}" for key in keys)
        if robust:
            details += f", validation Macro-F1 (среднее) = {run['selection_score']:.3f}"
            if run["model"] == "cnn":
                details += f", эпоха {run['best_epoch']}"
            else:
                recipe = "чистая речь и шумовые смеси" if run["training_recipe"] == "augmented" else "чистая речь"
                details += f", обучение — {recipe}"
        lines.append(f"- {NAMES[run['model']]} · {SPLITS[run['split']]} · {details}")
    lines += ["",
             "## Чистая тестовая выборка", "",
             "| Модель | Разбиение | Macro-F1 | UAR | Accuracy |", "|---|---|---:|---:|---:|"]
    for r in clean:
        values = [f"{r[k]:.3f}" + (f" ± {r[k + '_std']:.3f}" if r[k + "_std"] is not None else "")
                  for k in ("macro_f1", "uar", "accuracy")]
        lines.append(f"| {NAMES[r['model']]} | {SPLITS[r['split']]} | " + " | ".join(values) + " |")
    if not robust:
        lines += ["", "Разброс указан как выборочное стандартное отклонение между запусками."]
    lines += ["", "## Устойчивость к шуму", "",
              "| Модель | Разбиение | F1, белый шум 0 дБ | Падение, п.п. | F1, фон 0 дБ | Падение, п.п. |",
              "|---|---|---:|---:|---:|---:|"]
    for base in clean:
        white, background = [next(r for r in rows if r["model"] == base["model"] and r["split"] == base["split"]
                                  and r["condition"] == kind and r["snr_db"] == 0) for kind in ("white", "background")]
        lines.append(f"| {NAMES[base['model']]} | {SPLITS[base['split']]} | {white['macro_f1']:.3f} | "
                     f"{white['f1_drop_pp']:.1f} | {background['macro_f1']:.3f} | {background['f1_drop_pp']:.1f} |")
    if robust:
        lines += comparison_with_original(folder, evaluation)
        lines += shared_test_comparison(folder)
    lines += ["", "## Выводы и ограничения", ""]
    for split, title in SPLITS.items():
        best = max((r for r in clean if r["split"] == split), key=lambda r: r["macro_f1"])
        lines.append(f"- {title}. На чистой речи максимальный Macro-F1 у {NAMES[best['model']]} ({best['macro_f1']:.3f}).")
    for kind, name in (("white", "При белом шуме"), ("background", "При шуме кондиционера")):
        best = max((r for r in rows if r["split"] == "speaker" and r["condition"] == kind and r["snr_db"] == 0),
                   key=lambda r: r["macro_f1"])
        lines.append(f"- {name} 0 дБ на новых дикторах лидирует {NAMES[best['model']]} ({best['macro_f1']:.3f}).")
    lines += ["- Состав теста различается между разбиениями. Разность результатов включает влияние состава записей.",
              "- Результаты характеризуют постановочную англоязычную речь. Для шума использован один фон кондиционера "
              "и одна реализация каждой смеси.", "", "## Время обработки", ""]
    with (folder / "timings.csv").open(encoding="utf-8-sig", newline="") as stream:
        timings = list(csv.DictReader(stream))
    keys = ("model", "split", "seed", "condition", "snr_db")
    counts = {tuple(str(r[k]) if r[k] is not None else "" for k in keys): r["n_test"] for r in evaluation["results"]}
    lines += ["| Модель | Устройство | Инференс, мс на запись |", "|---|---|---:|"]
    for model, name in NAMES.items():
        selected = [r for r in timings if r["model"] == model]
        milliseconds = np.mean([float(r["inference_seconds"]) * 1000 /
                                counts[tuple(r[k] for k in keys)] for r in selected])
        lines.append(f"| {name} | {selected[0]['device'].upper()} | {milliseconds:.2f} |")
    lines += ["", "Замеры выполнены пакетами по 32 записи. Чтение признаков и построение шумовых смесей "
              "замерены отдельно и выполняются один раз на пакет для всех моделей. Таблица сравнивает фактические "
              "режимы запуска с указанными устройствами.", "", "## Файлы результатов", "",
              "[Сводка по всем 42 условиям](test_summary.csv) · [По запускам](test_per_seed.csv) · "
              "[По классам](test_per_class.csv) · [Замеры времени](timings.csv) · [Предсказания](test_predictions.csv)", "",
              "![Устойчивость к шуму](noise_robustness.png)", "", "![Матрицы ошибок](confusion_clean.png)", "",
              "[Распределения данных](dataset_distribution.png) · [Чистая и зашумлённая спектрограммы](spectrogram_noise.png) · "
              "[Кривые CNN](cnn_learning.png) · [Кривые EM](gmm_learning.png)", ""]
    (folder / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def comparison_with_original(folder, evaluation):
    """Compare identical held-out recordings and matched seed, including the user's example."""
    original = read_json(PROJECT / "reports/stage3/evaluation.json")
    keys = ("model", "split", "seed", "condition", "snr_db")
    def index(series):
        return {tuple(r[k] for k in keys): r for r in series["results"]}

    before, after = index(original), index(evaluation)
    lines = ["", "## Что изменилось на новых дикторах", "",
             "В каждой ячейке слева указана первоначальная модель, справа — новая. "
             "Оба значения рассчитаны для seed 17 на одних и тех же 1 142 записях. "
             "Последний столбец показывает число верных ответов среди всех записей с меткой SAD при фоне 0 дБ.", "",
             "| Модель | Macro-F1, чистая | Macro-F1, белый 0 дБ | Macro-F1, фон 0 дБ | SAD верно, фон 0 дБ |",
             "|---|---:|---:|---:|---:|"]
    for name in NAMES:
        cells = []
        for kind, snr in (("clean", None), ("white", 0), ("background", 0)):
            key = (name, "speaker", 17, kind, snr)
            old, new = before[key], after[key]
            cells.append(f"{old['macro_f1']:.3f} → {new['macro_f1']:.3f}")
        sad = LABELS["SAD"]
        cells.append(" → ".join(f"{r['confusion_matrix'][sad][sad]}/{sum(r['confusion_matrix'][sad])}"
                                for r in (old, new)))
        lines.append(f"| {NAMES[name]} | " + " | ".join(cells) + " |")
    gmm = np.asarray(after["gmm", "speaker", 17, "background", 0]["confusion_matrix"])
    sad = LABELS["SAD"]
    lines += ["", f"При таком фоне новая GMM выбрала SAD {gmm[:,sad].sum()} раз. Из этих ответов "
              f"{gmm[sad,sad]} совпали с меткой. GMM находит большую долю грустных записей, "
              "но часто приписывает грусть и другим эмоциям.", "", "### Запись со скриншотов", "",
              "Для 1003_DFA_SAD_XX эталон — сыгранная грусть. Это запись из теста по дикторам. "
              "При прослушивании оригинала четыре человека выбрали грусть, четыре — нейтральную интонацию "
              "и один — страх. В исходном и новом экспериментах использованы одинаковые тестовые смеси. "
              "[Голоса слушателей CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D/blob/master/processedResults/tabulatedVotes.csv#L225)", "",
              "| Условие | CNN, было → стало | GMM, было → стало | SVM, было → стало |", "|---|---|---|---|"]
    def sample_labels(report_dir):
        with (report_dir / "test_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            return {(r["model"], r["condition"], r["snr_db"]): list(LABELS)[int(r["y_pred"])]
                    for r in csv.DictReader(stream) if r["split"] == "speaker" and r["seed"] == "17"
                    and r["file_id"] == "1003_DFA_SAD_XX"}

    samples = [sample_labels(d) for d in (PROJECT / "reports/stage3", folder)]
    for label, kind, snr in (("Чистая", "clean", ""), ("Фон 20 дБ", "background", "20"),
                             ("Фон 10 дБ", "background", "10"), ("Фон 0 дБ", "background", "0")):
        cells = [" → ".join(s[name, kind, snr] for s in samples) for name in ("cnn", "gmm", "svm")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Цифры описывают повторную оценку на ранее изученном тесте. Различия включают совокупный "
              "эффект изменений признаков CNN, аугментации и подбора. Разброс нового решения между seed "
              "и перенос на другие реальные шумовые среды требуют отдельных измерений.",
              "", "[Аудит исходных данных, разбиений, оценок слушателей и прежних моделей](BASELINE.md)"]
    return lines


def shared_test_comparison(folder):
    """Compare protocols on the same clean utterances, without changing either test split."""
    predictions = {(m, s): {} for m in NAMES for s in SPLITS}
    with (folder / "test_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["condition"] == "clean":
                predictions[row["model"], row["split"]][row["file_id"]] = int(row["y_true"]), int(row["y_pred"])
    common = sorted(set.intersection(*(set(rows) for rows in predictions.values())))
    if not common:
        return ["", "Чистые тестовые выборки двух протоколов не содержат общих записей."]
    labels = [predictions["cnn", "speaker"][file_id][0] for file_id in common]
    lines = ["", "## Сравнение разбиений на одних и тех же записях", "",
             f"Число общих чистых записей в двух тестах — {len(common)}. У моделей speaker все их дикторы "
             "новые. Модели random при обучении слышали другие реплики этих же людей. "
             "Здесь состав записей и их метки совпадают. Состав обучения и выбранные веса различаются.", "",
             "| Модель | Macro-F1, по дикторам | Macro-F1, случайное | Случайное минус по дикторам, п.п. |",
             "|---|---:|---:|---:|"]
    for model in NAMES:
        values = []
        for split in SPLITS:
            reference, predicted = zip(*(predictions[model, split][file_id] for file_id in common))
            if list(reference) != labels:
                raise ValueError("Ground truth differs between the two test splits")
            values.append(metrics(labels, predicted)["macro_f1"])
        lines.append(f"| {NAMES[model]} | {values[0]:.3f} | {values[1]:.3f} | {(values[1]-values[0])*100:+.1f} |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("reports/quality_audit"))
    args = parser.parse_args()
    evaluation = read_json(args.folder / "evaluation.json")
    plots(args.folder, evaluation)
    report(args.folder, evaluation)


if __name__ == "__main__":
    main()
