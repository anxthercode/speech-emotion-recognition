# Обучение и проверка моделей

## Окружение

Все команды выполняются из корня проекта в PowerShell. Создайте `.venv` по инструкции в README и подготовьте CREMA-D. [Установка приложения](../README.md#установка-и-запуск) · [Подготовка данных](dataset.md).

Для обучения CNN на NVIDIA установите сборку PyTorch с CUDA и зависимости обучения.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe -m tools.check_training
```

Для обучения на процессоре установите зависимости из `requirements-train.txt` и передавайте `--device cpu` скриптам, которые принимают этот параметр.

## Дообучение готовой CNN

Подготовьте CREMA-D и скачайте восемь тренировочных шумов из закреплённой версии MS-SNSD. Точные имена и SHA-256 исходников сохраняются в метаданных эксперимента. [Тренировочные шумы MS-SNSD](https://github.com/microsoft/MS-SNSD/tree/fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742/noise_train)

```powershell
$revision = 'fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742'
$noiseDir = 'data/noise/ms-snsd/train'
$files = 'Bus_1.wav', 'Cafe_1.wav', 'Car_1.wav', 'CopyMachine_3.wav',
         'Hallway_1.wav', 'Kitchen_1.wav', 'Metro_1.wav', 'Babble_4.wav'
New-Item -ItemType Directory -Force -Path $noiseDir | Out-Null
foreach ($file in $files) {
    Invoke-WebRequest "https://raw.githubusercontent.com/microsoft/MS-SNSD/$revision/noise_train/$file" -OutFile (Join-Path $noiseDir $file)
}
```

Для внешней оценки сохраните [Berlin EmoDB 1.3](https://zenodo.org/records/7447302) в `.qa/emodb-1.3.0.zip`.

```powershell
.\.venv\Scripts\python.exe -m tools.refine_tone_cnn --device cuda --noise-dir data/noise/ms-snsd/train --output runs/tone_refined_seed113
.\.venv\Scripts\python.exe -m tools.refine_tone_cnn --device cuda --noise-dir data/noise/ms-snsd/train --output runs/tone_refined_hard_labels --listener-weight 0
.\.venv\Scripts\python.exe -m tools.select_refined_tone_cnn --selection runs/tone_refined_seed113/selection.json runs/tone_refined_hard_labels/selection.json --refresh-batchnorm data/noise/ms-snsd/train --output runs/tone_bn_90
.\.venv\Scripts\python.exe -m tools.evaluate_refined_tone_cnn --selection runs/tone_bn_90/selection.json --emodb .qa/emodb-1.3.0.zip --activate
```

Оба запуска начинают с весов из `runs/cnn_voice_current.json` и различаются долей голосов слушателей в разметке. Для первого дообучения использован чекпойнт `894ead08ce69287b`. Если активная модель уже обновилась, укажите новые каталоги `--output` для следующей серии. Веса и их средние сравниваются по валидационным дикторам. Параметр `--refresh-batchnorm` смешивает выбранные веса с исходными в пропорции 90:10 и пересчитывает статистики BatchNorm двух старших блоков на обучающих записях. В приложение загружается один файл весов. [Метод усреднения весов](https://proceedings.mlr.press/v162/wortsman22a.html)

Итоговая оценка на CPU использует отложенных дикторов CREMA-D и Berlin EmoDB. Флаг `--activate` подключает модель, прошедшую критерии точности и устойчивости. Без этого флага последняя команда выполняет оценку и сохраняет результаты в каталоге эксперимента.

## GMM на MFCC

Подготовьте CREMA-D и установите зависимости обучения. Для объединения оценок нужна покадровая GMM из серии `tools.train_robust_classical`. Первый шаг обучает пофразовые GMM, второй подбирает вес объединения на валидации, третий измеряет качество на отложенных дикторах.

```powershell
.\.venv\Scripts\python.exe -m tools.train_utterance_gmm
.\.venv\Scripts\python.exe -m tools.train_utterance_gmm --blend
.\.venv\Scripts\python.exe -m tools.train_utterance_gmm --evaluate
```

[Результаты GMM](../reports/voice_gmm/REPORT.md)

## CNN с акустическими фильтрами AudioSet

Этот эксперимент продолжает сравнение с CNN из раздела ниже. Скачайте [веса PANNs CNN10](https://zenodo.org/records/3987831/files/Cnn10_mAP%3D0.380.pth?download=1) и сохраните их в `.qa/panns-cnn10-audioset.pth`. Создайте папку `.qa`, если её ещё нет. Команда обучения проверяет контрольную сумму. Вход приложения по-прежнему содержит 64 полосы Log-Mel при 16 кГц.

```powershell
.\.venv\Scripts\python.exe -m tools.train_tone_cnn --weights .qa/panns-cnn10-audioset.pth --device cuda
.\.venv\Scripts\python.exe -m tools.evaluate_tone_cnn --activate
```

Первая команда работает с обучающими и валидационными дикторами. Четыре диктора валидации зарезервированы для калибровки процентов. Вторая команда проверяет сохранённую модель на CPU. С параметром `--activate` она подключает её, если до открытия теста зафиксированы рост среднего macro-F1 и сохранение или рост точности на чистой валидационной речи. Для дополнительной внешней проверки можно передать `--emodb путь/к/emodb.zip` с архивом [Berlin EmoDB 1.3](https://zenodo.org/records/7447302).

## Предыдущая CNN и база для сравнения

Из корня проекта в его Python-окружении выполните команды последовательно.

```powershell
.\.venv\Scripts\python.exe -m tools.train_voice_cnn --device cuda
.\.venv\Scripts\python.exe -m tools.refine_voice_cnn --device cuda
.\.venv\Scripts\python.exe -m tools.evaluate_voice_cnn --activate
```

Первый шаг сравнивает прежнюю CNN с новой, обученной на речи с изменением темпа, уровня сигнала и шума. Второй дообучает новую CNN при меньшей скорости обучения и усредняет её веса за последние восемь эпох. Критерий выбора задан до теста — среднее macro-F1 на чистой речи, белом и розовом шуме при 0 дБ на валидационных дикторах. Третий шаг проверяет выбранные веса и прежнюю CNN на CPU в семи тестовых условиях и переключает приложение на победителя валидации. [Результаты рабочей CNN](../reports/voice_cnn/REPORT.md).

## Эксперимент с шумовой аугментацией

Из корня проекта с подготовленным CREMA-D выполните команды ниже. Два обучения можно выполнять параллельно. Оценка требует завершения обоих.

```powershell
.\.venv\Scripts\python.exe -u -m tools.train_robust_classical
.\.venv\Scripts\python.exe -u -m tools.train_robust_cnn --device cuda
.\.venv\Scripts\python.exe -u -m tools.evaluate_models --experiment robust --device cuda --activate
.\.venv\Scripts\python.exe -m tools.report_evaluation --folder reports/quality_audit
.\.venv\Scripts\python.exe -m tools.verify_robust --require-active
```

Оба разбиения используют seed 17. Веса, статистики нормализации и выбор кандидата получены внутри каждого разбиения. Для выбора берётся среднее трёх Macro-F1 по полной валидационной выборке — чистые записи, белый и розовый шум при 0 дБ. Генератор шума валидации детерминирован по идентификатору записи, а перемешивание и аугментация обучения используют отдельные реализации. После фиксации шести моделей каждая оценивается в семи тестовых условиях.

| Модель | Какие варианты сравниваются на валидации |
|---|---|
| CNN | Два начальных шага AdamW, выбор эпохи, до 28 эпох на вариант. Среднее и стандартное отклонение откликов в четырёх частотных полосах. |
| GMM | Чистый контроль с 8 компонентами и аугментация с 4, 8 или 16 компонентами. По 2 EM-инициализации. |
| SVM | Чистый контроль и аугментация с C из {10, 100} и γ из {0.001, 0.01}. |

Журналы подбора и веса находятся в `runs/robust_classical` и `runs/robust_cnn`. Результаты теста, матрицы ошибок, графики и сравнение с первоначальными весами — в [отчёте](../reports/quality_audit/REPORT.md). Параметр `--activate` в этой серии сохраняет набор исследовательских моделей для сравнения. Веса настольного приложения выбираются командами из раздела выше.

## Исходное обучение на чистой речи

Ниже приведён протокол первого эксперимента, сохранённый для воспроизведения исходных результатов. Настройки случайного разбиения в нём были перенесены из подбора по дикторам. Для оценки сохранённых весов этой серии используются `tools.evaluate_models --experiment baseline` и `tools.report_evaluation --folder reports/stage3`.

## Полное обучение

Одна команда последовательно выполняет весь этап:

```powershell
.\.venv\Scripts\python.exe -u -m tools.train_models --device cuda
```

Порядок — SVM → GMM → CNN. GPU используется для CNN; GMM и SVM работают на CPU.
Или запускать по отдельности, дожидаясь завершения каждой команды:

```powershell
.\.venv\Scripts\python.exe -u -m tools.train_models --models svm --device cuda
.\.venv\Scripts\python.exe -u -m tools.train_models --models gmm --device cuda
.\.venv\Scripts\python.exe -u -m tools.train_models --models cnn --device cuda
```

Общий конфиг — `configs/training.json`. Для первого полного эксперимента бюджет задан заранее:

| Модель | Поиск по speaker-validation | Финальные запуски |
|---|---|---|
| SVM | 12 комбинаций C/gamma | Два split, один детерминированный запуск на каждый |
| GMM | 4 значения K × 2 variance floor, по 2 EM-инициализации | Два split × seed 17/29/43 |
| CNN | 2 learning rate × 2 dropout, weight_decay=0.0001 | Два split × seed 17/29/43 |

CNN: batch_size=32, максимум 40 эпох, early stopping patience=8, AMP на CUDA.
GMM: до 60 EM-итераций, абсолютный допуск 0.001 по среднему log-likelihood на кадр,
не более 80 равномерно выбранных train-кадров на запись. При validation используются все кадры.
Ковариации диагональные. K={2,4,8,16}, variance_floor={0.001,0.01}.

Лучший speaker-запуск с seed 17 переиспользуется как финальный. Всего при полном выполнении:
13 SVM-обучений, 13 GMM-классификаторов и 9 CNN-обучений, включая подбор.
В финальную сводку входят 14 моделей: 2 SVM, 6 GMM, 6 CNN.

Test не загружается и не оценивается. Все печатаемые `val_F1` и `validation F1` относятся к validation.
Сопоставление с тестовыми и шумовыми условиями — этап 3.

## Пробный запуск и замер скорости

Пробный запуск тренирует модели на небольшой выборке. Замер скорости использует полную выборку и ограниченное число итераций.

```powershell
.\.venv\Scripts\python.exe -u -m tools.train_models --mode smoke --device cuda
.\.venv\Scripts\python.exe -u -m tools.train_models --mode benchmark --device cuda
```

Результаты сохраняются в `reports/stage2_smoke.json`, `reports/stage2_benchmark.json` и `reports/training_time_estimate.json`.

## Остановка и продолжение

Остановить — Ctrl+C в PowerShell. Затем выполнить **ту же команду** с тем же конфигом и кодом.

- Завершённые конфигурации переиспользуются после сверки SHA-256 модели.
- CNN продолжает с последней сохранённой эпохи: веса, optimizer, AMP scaler и RNG сохранены в `last.pt`.
- Если остановка пришлась на середину эпохи, она запускается заново.
- Незавершённый GMM/SVM-запуск начинается заново; уже завершённые конфигурации сохраняются.

Изменение параметров, кода, версий библиотек, устройства или подготовленного набора создаёт новый
каталог эксперимента. Старые результаты остаются на диске. Не менять эти файлы посреди серии.
Повторный smoke/benchmark с неизменными параметрами также переиспользует готовые результаты.

## Где результаты

В начале выводится каталог `runs/stage2_full_<id>/`. В нём:

- `manifest.json` — конфиг, версии, устройство, fingerprint данных и хеши кода.
- `<model>/selection.json` — результаты всех проверенных гиперпараметров на validation.
- `<model>/selected.json` — выбранная конфигурация.
- `<model>/<split>/<run>/metadata.json` — параметры, классы и train-нормализация.
- Для CNN: `best.pt`, `last.pt`, `history.json`.
- Для GMM: `model.npz`, `em_history.json` с ходом всех EM-инициализаций.
- Для SVM: `model.joblib`.
- В каждом запуске: `validation_predictions.csv`, `result.json`.

После выполнения всех трёх моделей и обоих разбиений в `reports/stage2_full.json`
появится `stage2_complete: true`; `runs/stage2_current.json` укажет завершённую серию.
До этого показатели smoke/benchmark не подменяют итоговые результаты.

SVM выбирает класс своим `predict` (парное голосование). Argmax отображаемых OVR-scores может
отличаться от этого класса. GMM scores — средние логарифмические оценки, а не вероятности.
CNN сохраняет softmax-оценки после усреднения окон одной исходной записи.
