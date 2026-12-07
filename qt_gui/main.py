from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QBuffer, QIODevice, QThread, QUrl, Signal, Slot, Qt
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QFontDatabase, QKeySequence, QPalette, QPainter, QPen, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QComboBox, QFileDialog,
    QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QHeaderView, QLabel, QLayout, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem,
    QToolButton, QScrollArea, QVBoxLayout, QWidget,
)

from .audio import AUDIO_EXTENSIONS, AUDIO_FILTER, AUDIO_FORMATS, SAMPLE_RATE, AudioPreview, load_preview, log_mel_preview
from .plots import SignalPlot
from .theme import ACCENT, STYLE
from ser.inference import PROJECT, deployed_cnn, deployed_gmm
from ser.voice_service import VoiceSession

CLASS_NAMES = [("ANG", "Гнев"), ("DIS", "Отвращение"), ("FEA", "Страх"),
               ("HAP", "Радость"), ("NEU", "Нейтрально"), ("SAD", "Грусть")]
CONDITIONS = [("clean", "Чистая запись", None)] + [
    (kind, name, snr) for kind, name in [("white", "Белый шум"), ("background", "Шум кондиционера")]
    for snr in [20, 10, 0]
]
EMOTION_COLORS = {"ANG": "#ff9090", "DIS": "#b6cf85", "FEA": "#c7b0fc",
                  "HAP": "#f7cb71", "NEU": "#b4bdcd", "SAD": "#85bff4"}


def configure_application(app: QApplication):
    app.setApplicationName("Распознавание эмоций по голосу")
    app.setStyle("Fusion")
    # The Windows offscreen plugin may not enumerate installed system fonts.
    # Load the standard UI font explicitly for reproducible screenshot checks.
    if app.platformName() == "offscreen" and os.name == "nt":
        font_directory = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for font_file in ["segoeui.ttf", "segoeuib.ttf"]:
            font_path = font_directory / font_file
            if font_path.exists():
                QFontDatabase.addApplicationFont(str(font_path))
    app.setFont(QFont("Segoe UI", 9))
    palette = QPalette()
    for role, color in [
        (QPalette.ColorRole.Window, "#0c0c0e"),
        (QPalette.ColorRole.WindowText, "#eaeaf2"),
        (QPalette.ColorRole.Base, "#111114"),
        (QPalette.ColorRole.Text, "#eaeaf2"),
        (QPalette.ColorRole.Button, "#0c0c0e"),
        (QPalette.ColorRole.ButtonText, "#eaeaf2"),
        (QPalette.ColorRole.AlternateBase, "#17171b"),
        (QPalette.ColorRole.ToolTipBase, "#1e1e24"),
        (QPalette.ColorRole.ToolTipText, "#eaeaf2"),
        (QPalette.ColorRole.PlaceholderText, "#85859a"),
        (QPalette.ColorRole.Highlight, "#27395e"),
        (QPalette.ColorRole.HighlightedText, "#eaeaf2"),
    ]:
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)


def label(text: str, muted=False, wrap=False) -> QLabel:
    widget = QLabel(text)
    widget.setWordWrap(wrap)
    if muted:
        widget.setProperty("role", "muted")
    return widget


def table(headers: list[str], rows=0) -> QTableWidget:
    widget = QTableWidget(rows, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.verticalHeader().setVisible(False)
    widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    widget.setAlternatingRowColors(True)
    widget.setShowGrid(False)
    widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    return widget


class AudioWorker(QThread):
    result = Signal(object)
    error = Signal(str)

    def run(self):
        try:
            self.result.emit(self.compute())
        except Exception as error:
            self.error.emit(str(error))


class PreviewWorker(AudioWorker):
    def __init__(self, path):
        super().__init__()
        self.path = path

    def compute(self):
        return load_preview(self.path)


class PredictionWorker(AudioWorker):
    def __init__(self, preview, run, condition, snr, session):
        super().__init__()
        self.preview, self.model_run, self.condition, self.snr = preview, run, condition, snr
        self.session = session

    def compute(self):
        result, mixed = self.session.predict(self.model_run, self.preview.analysis_waveform,
                                             SAMPLE_RATE, self.condition, self.snr)
        comparison = None
        if mixed is not None:
            stream = io.BytesIO()
            gain = 1 / max(1., float(np.max(np.abs(mixed))))
            sf.write(stream, mixed * gain, SAMPLE_RATE, format="WAV", subtype="PCM_16")
            comparison = (mixed, log_mel_preview(mixed), stream.getvalue())
        return result, comparison


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Распознавание эмоций по голосу")
        self.setAcceptDrops(True)
        self.resize(1180, 740)
        self.setMinimumSize(780, 480)
        self.preview: AudioPreview | None = None
        self.thread = None
        self.close_requested = False
        self.session = VoiceSession()
        self.comparison = None
        self.mix_buffer = QBuffer(self)
        self.signal_issue = ""
        self.prediction = None
        self.loading_audio = False
        self.last_audio_dir = ""
        self.samples_dir = None
        self.demo_dir = PROJECT / "data/audio_demos"
        self.background_available = False
        prepared = PROJECT / "data/prepared"
        try:
            directory = json.loads((prepared / "current.json").read_text(encoding="utf-8"))["directory"]
            self.background_available = (prepared / directory / "background.wav").is_file()
            samples = prepared / directory / "samples"
            if samples.is_dir() and any(samples.glob("*.wav")):
                self.samples_dir = samples
        except (OSError, ValueError, KeyError):
            pass
        try:
            self.cnn_run = deployed_cnn()
            model_error = None
        except (OSError, ValueError, KeyError) as error:
            self.cnn_run = None
            model_error = str(error)
        try:
            self.gmm_run = deployed_gmm()
        except (OSError, ValueError, KeyError):
            self.gmm_run = None
        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(1.0)
        self.player.setAudioOutput(self.audio_output)
        self.player.positionChanged.connect(self.update_position)
        self.player.durationChanged.connect(self.update_duration)
        self.player.seekableChanged.connect(self.update_seekability)
        self.player.playbackStateChanged.connect(self.update_playback)
        self.player.mediaStatusChanged.connect(self.update_media_status)
        self.player.errorOccurred.connect(self.playback_error)
        self._build_actions()
        self._build_ui()
        if model_error:
            self.model_state.setToolTip(model_error)

    def _build_actions(self):
        self.open_action = QAction("Открыть запись…", self)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_action.triggered.connect(self.choose_file)
        self.examples_action = QAction("Открыть пример CREMA-D…", self)
        self.examples_action.setEnabled(self.samples_dir is not None)
        self.examples_action.triggered.connect(self.choose_example)
        self.demo_action = QAction("Открыть файл для демонстрации…", self)
        self.demo_action.triggered.connect(self.choose_demo)
        self.export_action = QAction("Сохранить сведения в JSON…", self)
        self.export_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.export_action.setEnabled(False)
        self.export_action.triggered.connect(self.export_metadata)
        close_action = QAction("Выход", self)
        close_action.setShortcut(QKeySequence("Alt+F4"))
        close_action.triggered.connect(self.close)
        file_menu = self.menuBar().addMenu("Файл")
        file_menu.addAction(self.open_action)
        file_menu.addAction(self.examples_action)
        if self.demo_dir.is_dir():
            file_menu.addAction(self.demo_action)
        file_menu.addSeparator()
        file_menu.addAction(self.export_action)
        file_menu.addSeparator()
        file_menu.addAction(close_action)
        help_menu = self.menuBar().addMenu("Справка")
        self.quality_action = help_menu.addAction("Качество моделей…")
        self.quality_action.triggered.connect(self.show_quality)
        about_action = help_menu.addAction("О программе")
        about_action.triggered.connect(lambda: QMessageBox.information(
            self, "О программе", "Распознавание эмоций по голосу с помощью CNN, обученной на голосах из CREMA-D.\n\n"
            f"Поддерживаемые форматы: {AUDIO_FORMATS}."))

    def show_quality(self):
        headers = ["Условие"]
        rows = [[name if snr is None else f"{name} · SNR {snr} дБ"] for _, name, snr in CONDITIONS]
        sources = (
            (self.cnn_run, "CNN", "tone_refined", "candidate_sha256", "calibrated"),
            (self.gmm_run, "GMM", "voice_gmm", "checkpoint_sha256", "current"),
        )
        for run, model, directory, checksum, selected in sources:
            if run is None:
                continue
            try:
                report = json.loads((PROJECT / "reports" / directory / "evaluation.json").read_text(encoding="utf-8"))
                if (report[checksum] != run["checkpoint_sha256"]
                        or report.get("parameters", run["parameters"]) != run["parameters"]):
                    continue
                values = [report["conditions"][kind if snr is None else f"{kind}{snr}"][selected]
                          for kind, _, snr in CONDITIONS]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            headers.extend(f"{model} · {metric}" for metric in ("Accuracy", "Macro-F1", "UAR"))
            for row, value in zip(rows, values):
                row.extend(f"{value[key]:.2%}".replace(".", ",") for key in ("accuracy", "macro_f1", "uar"))
        if len(headers) == 1:
            QMessageBox.information(self, "Качество моделей", "Отчёт для подключённых весов недоступен.")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Качество моделей · CREMA-D")
        dialog.resize(1010 if len(headers) > 4 else 660, 400)
        content = QVBoxLayout(dialog)
        content.addWidget(label("Тест CREMA-D · 1 142 записи · 14 дикторов, отложенных до теста"))
        results = table(headers, len(rows))
        results.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for index, row in enumerate(rows):
            for column, value in enumerate(row):
                item = QTableWidgetItem(value)
                if column:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                results.setItem(index, column, item)
        content.addWidget(results, 1)
        content.addWidget(label(
            "Accuracy — доля верных ответов. Macro-F1 — среднее F1 шести эмоций. UAR — средняя полнота шести эмоций. "
            "Оценки под записью показывают прогноз для конкретного файла.",
            muted=True, wrap=True,
        ))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("Закрыть")
        buttons.rejected.connect(dialog.reject)
        content.addWidget(buttons)
        dialog.exec()
        dialog.deleteLater()

    def _panel(self, title):
        frame = QFrame()
        frame.setObjectName("panel")
        box = QVBoxLayout(frame)
        box.setContentsMargins(16, 14, 16, 14)
        box.setSpacing(12)
        box.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        title_label = label(title)
        title_label.setProperty("role", "section")
        box.addWidget(title_label)
        return frame, box

    def _rule(self):
        line = QFrame()
        line.setProperty("role", "rule")
        return line

    def _scroll_page(self, page):
        page.layout().setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        return scroll

    def _build_ui(self):
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(18, 16, 18, 18)
        layout.setSpacing(10)
        self.error_label = label("", wrap=True)
        self.error_label.setProperty("role", "error")
        self.error_label.hide()
        layout.addWidget(self.error_label)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._welcome_page())
        self.pages.addWidget(self._scroll_page(self._analysis_tab()))
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(central)

    def _welcome_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.drop_card = QFrame()
        self.drop_card.setObjectName("dropCard")
        self.drop_card.setFixedWidth(440)
        body = QVBoxLayout(self.drop_card)
        body.setContentsMargins(36, 30, 36, 30)
        body.setSpacing(0)
        mark = QPixmap(128, 96)
        mark.setDevicePixelRatio(2)
        mark.fill(Qt.GlobalColor.transparent)
        painter = QPainter(mark)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(ACCENT), 3)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        for index, height in enumerate((4, 10, 20, 32, 17, 38, 23, 12, 5)):
            x = 8 + index * 6
            painter.drawLine(x, 24 - height // 2, x, 24 + height // 2)
        painter.end()
        emblem = QLabel()
        emblem.setPixmap(mark)
        body.addWidget(emblem, 0, Qt.AlignmentFlag.AlignHCenter)
        body.addSpacing(14)
        title = label("Анализ голоса")
        title.setProperty("role", "hero")
        body.addWidget(title, 0, Qt.AlignmentFlag.AlignHCenter)
        body.addSpacing(6)
        body.addWidget(label("Перетащите аудиофайл в окно", muted=True), 0, Qt.AlignmentFlag.AlignHCenter)
        body.addSpacing(24)
        actions = QHBoxLayout()
        actions.setSpacing(8)
        actions.addStretch()
        self.welcome_open = QPushButton("Открыть запись…")
        self.welcome_open.setProperty("variant", "primary")
        self.welcome_open.setToolTip(f"{AUDIO_FORMATS} · Ctrl+O")
        self.welcome_open.clicked.connect(self.open_action.trigger)
        actions.addWidget(self.welcome_open)
        if self.samples_dir:
            self.examples_button = QPushButton("Примеры…")
            self.examples_button.setToolTip("Выбрать демонстрационную запись CREMA-D")
            self.examples_button.clicked.connect(self.examples_action.trigger)
            self.examples_action.changed.connect(
                lambda: self.examples_button.setEnabled(self.examples_action.isEnabled()))
            actions.addWidget(self.examples_button)
        actions.addStretch()
        body.addLayout(actions)
        layout.addWidget(self.drop_card, 0, Qt.AlignmentFlag.AlignCenter)
        return page

    def _analysis_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(14)
        layout.addWidget(splitter)

        self.file_panel = QFrame()
        self.file_panel.setObjectName("filePanel")
        audio = QVBoxLayout(self.file_panel)
        audio.setContentsMargins(20, 16, 20, 14)
        audio.setSpacing(10)
        heading = QHBoxLayout()
        name = QVBoxLayout()
        name.setSpacing(1)
        self.path_edit = QLineEdit()
        self.path_edit.setObjectName("fileName")
        self.path_edit.setReadOnly(True)
        self.path_edit.setAcceptDrops(False)
        self.path_edit.setAccessibleName("Имя записи")
        name.addWidget(self.path_edit)
        meta = QHBoxLayout()
        meta.setSpacing(8)
        self.format_label = label("", muted=True)
        self.file_info = label("", muted=True)
        meta.addWidget(self.format_label)
        meta.addWidget(self.file_info, 1)
        name.addLayout(meta)
        heading.addLayout(name, 1)
        self.open_button = QPushButton("Открыть другую…")
        self.open_button.setToolTip("Выбрать аудиофайл · Ctrl+O")
        self.open_button.clicked.connect(self.open_action.trigger)
        heading.addWidget(self.open_button)
        audio.addLayout(heading)
        audio.addWidget(self._rule())
        transport = QHBoxLayout()
        self.play_button = QPushButton("Слушать")
        self.play_button.setAccessibleName("Воспроизведение или пауза")
        self.play_button.setMinimumWidth(92)
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self.toggle_playback)
        transport.addWidget(self.play_button)
        self.position_label = label("00:00 / 00:00", muted=True)
        transport.addWidget(self.position_label)
        transport.addStretch()
        self.listen_combo = QComboBox()
        self.listen_combo.setAccessibleName("Версия записи для прослушивания и графиков")
        self.listen_combo.addItems(["Исходная", "С шумом"])
        self.listen_combo.hide()
        self.listen_combo.currentIndexChanged.connect(self.switch_signal)
        transport.addWidget(self.listen_combo)
        audio.addLayout(transport)
        self.wave_plot = SignalPlot("wave")
        self.wave_plot.seek_requested.connect(self.seek_audio)
        audio.addWidget(self.wave_plot, 2)
        audio.addWidget(self._rule())
        mel_title = label("Log-Mel спектрограмма")
        mel_title.setProperty("role", "section")
        audio.addWidget(mel_title)
        self.mel_plot = SignalPlot("mel")
        audio.addWidget(self.mel_plot, 4)
        splitter.addWidget(self.file_panel)

        inspector = QWidget()
        inspector.setMinimumWidth(292)
        inspector.setMaximumWidth(448)
        rail = QVBoxLayout(inspector)
        rail.setContentsMargins(0, 0, 0, 0)
        panel, box = self._panel("Распознавание" if self.gmm_run else "Распознавание · CNN")
        box.setSpacing(10)
        self.model_state = label("Чекпойнт CNN недоступен", muted=True)
        self.model_state.setVisible(not self.cnn_run)
        box.addWidget(self.model_state)
        self.model_combo = QComboBox()
        self.model_combo.setAccessibleName("Модель распознавания")
        self.model_combo.addItem("CNN · Log-Mel", self.cnn_run)
        if self.gmm_run:
            self.model_combo.addItem("GMM · MFCC", self.gmm_run)
        self.model_combo.setVisible(bool(self.gmm_run))
        box.addWidget(self.model_combo)
        self.details_button = QToolButton()
        self.details_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.details_button.setProperty("variant", "quiet")
        self.details_button.setCheckable(True)
        self.details_button.setAccessibleName("Сравнить с шумом")
        self.details_button.toggled.connect(self.update_details)
        box.addWidget(self.details_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.noise_combo = QComboBox()
        self.noise_combo.setAccessibleName("Тип шума и отношение сигнал/шум")
        self.noise_combo.setToolTip("SNR — отношение сигнал/шум. Чем меньше SNR, тем сильнее добавленный шум.")
        for kind, text, snr in CONDITIONS:
            self.noise_combo.addItem("Исходная запись" if snr is None else f"{text} · SNR {snr} дБ", (kind, snr))
            if kind == "background" and not self.background_available:
                item = self.noise_combo.model().item(self.noise_combo.count() - 1)
                item.setEnabled(False)
                item.setToolTip("Подготовьте фоновый WAV по инструкции в docs/dataset.md.")
        box.addWidget(self.noise_combo)
        self.snr_hint = label("20 дБ — слабый шум · 0 дБ — равная мощность", muted=True, wrap=True)
        box.addWidget(self.snr_hint)
        self.recognize_button = QPushButton("Распознать эмоцию")
        self.recognize_button.setProperty("variant", "primary")
        self.recognize_button.setEnabled(False)
        self.recognize_button.clicked.connect(self.recognize)
        box.addWidget(self.recognize_button)

        self.result_section = QWidget()
        results = QVBoxLayout(self.result_section)
        results.setContentsMargins(0, 6, 0, 0)
        results.setSpacing(5)
        results.addWidget(self._rule())
        results.addSpacing(9)
        self.result_caption = label("Прогноз CNN", muted=True)
        results.addWidget(self.result_caption)
        self.predicted_label = label("—")
        self.predicted_label.setProperty("role", "emotion")
        results.addWidget(self.predicted_label)
        self.noisy_label = label("", wrap=True)
        self.noisy_label.hide()
        results.addWidget(self.noisy_label)
        results.addSpacing(6)
        self.results_table = table(["Эмоция", "Оценка", "С шумом"], 6)
        self.results_table.horizontalHeaderItem(0).setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.results_table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.results_table.setColumnHidden(2, True)
        self.results_table.setAlternatingRowColors(False)
        self.results_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2):
            self.results_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self.results_table.setColumnWidth(col, 72)
        self.results_table.verticalHeader().setDefaultSectionSize(28)
        self.results_table.horizontalHeader().setFixedHeight(28)
        self.results_table.setFixedHeight(30 + 6 * self.results_table.verticalHeader().defaultSectionSize())
        for row_number, (_, text) in enumerate(CLASS_NAMES):
            self.results_table.setItem(row_number, 0, QTableWidgetItem(text))
            for col in (1, 2):
                value = QTableWidgetItem("—")
                value.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.results_table.setItem(row_number, col, value)
        results.addWidget(self.results_table)
        box.addWidget(self.result_section)
        self.result_section.hide()
        self.noise_combo.currentIndexChanged.connect(self.clear_prediction)
        self.model_combo.currentIndexChanged.connect(self.change_model)
        self.update_details()
        rail.addWidget(panel)
        rail.addStretch(1)
        splitter.addWidget(inspector)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([736, 322])
        return page

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть аудиозапись", self.last_audio_dir, AUDIO_FILTER)
        if path:
            self.load_file(path)

    def choose_example(self):
        if self.samples_dir:
            path, _ = QFileDialog.getOpenFileName(self, "Примеры CREMA-D", str(self.samples_dir), AUDIO_FILTER)
            if path:
                self.load_file(path)

    def choose_demo(self):
        path, _ = QFileDialog.getOpenFileName(self, "Файлы для демонстрации", str(self.demo_dir), AUDIO_FILTER)
        if path:
            self.load_file(path)

    def _dropped_audio(self, event):
        urls = event.mimeData().urls()
        if self.thread is not None or len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = Path(urls[0].toLocalFile())
        return str(path) if path.suffix.lower() in AUDIO_EXTENSIONS and path.is_file() else None

    def _highlight_drop(self, active):
        panel = self.file_panel if self.preview else self.drop_card
        panel.setProperty("dropActive", active)
        panel.style().unpolish(panel)
        panel.style().polish(panel)

    def dragEnterEvent(self, event):
        if self._dropped_audio(event):
            self._highlight_drop(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self._highlight_drop(False)
        event.accept()

    def dropEvent(self, event):
        self._highlight_drop(False)
        path = self._dropped_audio(event)
        if path:
            event.acceptProposedAction()
            self.load_file(path)
        else:
            event.ignore()

    def load_file(self, path: str):
        if self.thread is not None:
            return
        self.loading_audio = True
        self.player.stop()
        self.update_media_status(self.player.mediaStatus())
        self.welcome_open.setText("Открываю…")
        self.open_button.setText("Открываю…")
        self.start_worker(PreviewWorker(path), self.apply_preview)

    def start_worker(self, worker, handler):
        self.error_label.hide()
        self.open_action.setEnabled(False)
        self.export_action.setEnabled(False)
        self.examples_action.setEnabled(False)
        self.demo_action.setEnabled(False)
        self.welcome_open.setEnabled(False)
        self.open_button.setEnabled(False)
        for widget in (self.model_combo, self.noise_combo, self.recognize_button, self.details_button):
            widget.setEnabled(False)
        self.thread = worker
        worker.result.connect(handler, Qt.ConnectionType.QueuedConnection)
        worker.error.connect(self.show_error, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(self.finish_loading, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(worker.deleteLater)
        self.thread.start()

    @Slot(object)
    def apply_preview(self, preview: AudioPreview):
        self.signal_issue = ""
        self.clear_prediction()
        self.preview = preview
        self.last_audio_dir = str(Path(preview.path).parent)
        self.pages.setCurrentIndex(1)
        self.path_edit.setText(Path(preview.path).name)
        self.format_label.show()
        self.format_label.setText(Path(preview.path).suffix.lstrip(".").upper())
        self.path_edit.setToolTip(preview.path)
        self.path_edit.setCursorPosition(0)
        self.file_info.setText(f"{preview.duration_s:.2f} с  ·  {preview.sample_rate / 1000:g} кГц  ·  {preview.channels} кан.")
        self.signal_issue = preview.signal_issue()
        self.switch_signal(0)
        if self.signal_issue:
            self.error_label.setText(self.signal_issue)
            self.error_label.show()
        self.update_position(0)

    def switch_signal(self, index):
        if self.preview is None:
            return
        noisy = bool(index and self.comparison is not None)
        wave, mel = (self.comparison[:2] if noisy else (self.preview.waveform, self.preview.log_mel))
        upper = float(self.preview.log_mel.max())
        if self.comparison is not None:
            upper = max(upper, float(self.comparison[1].max()))
        peak = float(np.max(np.abs(self.preview.waveform)))
        if self.comparison is not None:
            peak = max(peak, float(np.max(np.abs(self.comparison[0]))))
        self.wave_plot.set_data(wave, self.preview.duration_s, amplitude_peak=peak)
        self.mel_plot.set_data(mel, self.preview.duration_s, color_max=upper)
        self.player.stop()
        self.player.setSource(QUrl())
        self.mix_buffer.close()
        device = QMediaDevices.defaultAudioOutput()
        if not device.isNull() and device != self.audio_output.device():
            self.audio_output.setDevice(device)
        pcm = self.comparison[2] if noisy else self.preview.playback_wav
        if pcm is not None:
            self.mix_buffer.setData(pcm)
            self.mix_buffer.open(QIODevice.OpenModeFlag.ReadOnly)
            self.player.setSourceDevice(self.mix_buffer, QUrl("memory:/voice.wav"))
        else:
            self.player.setSource(QUrl.fromLocalFile(self.preview.path))
        self.update_media_status(self.player.mediaStatus())
        self.update_position(0)

    @Slot()
    def recognize(self):
        run = self.model_combo.currentData()
        if self.thread is not None or self.preview is None or not run or self.signal_issue:
            return
        self.clear_prediction()
        kind, snr = self.noise_combo.currentData()
        self.recognize_button.setText("Распознаю…")
        self.start_worker(PredictionWorker(self.preview, run, kind, snr, self.session), self.apply_prediction)

    @Slot()
    def change_model(self):
        self.clear_prediction()
        run = self.model_combo.currentData()
        self.model_state.setVisible(run is None)
        self.recognize_button.setEnabled(bool(run and self.preview is not None and not self.signal_issue))

    @Slot()
    def clear_prediction(self):
        self.prediction = None
        self.result_section.hide()
        self.predicted_label.setText("—")
        self.predicted_label.setStyleSheet("")
        self.noisy_label.clear()
        self.result_caption.setText("Прогноз")
        self.noisy_label.setStyleSheet("")
        self.noisy_label.hide()
        if self.comparison is not None:
            self.comparison = None
            self.listen_combo.blockSignals(True)
            self.listen_combo.setCurrentIndex(0)
            self.listen_combo.blockSignals(False)
            self.listen_combo.hide()
            self.switch_signal(0)
        if self.signal_issue:
            self.predicted_label.setText("Недостаточно сигнала")
        self.update_details()
        self.results_table.setColumnHidden(2, True)
        self.results_table.setHorizontalHeaderItem(1, QTableWidgetItem("Оценка"))
        for row in range(6):
            for column in (1, 2):
                self.results_table.item(row, column).setText("—")
                self.results_table.item(row, column).setBackground(QBrush())

    @Slot(object)
    def apply_prediction(self, result):
        if isinstance(result, tuple):
            result, self.comparison = result
        self.prediction = result
        self.result_section.show()
        names = dict(CLASS_NAMES)
        clean = result["clean"]
        noisy = result.get("noisy")
        clean_code = clean["emotion"]
        self.predicted_label.setText(names[clean_code])
        self.predicted_label.setStyleSheet(f"color: {EMOTION_COLORS[clean_code]};")
        probabilities = clean["score_type"] == "softmax_probability"
        model = clean["model"].upper()
        if noisy:
            code = noisy["emotion"]
            self.noisy_label.setText(f"С шумом — {names[code]}" + (" · класс изменился" if code != clean_code else ""))
            self.noisy_label.setStyleSheet(f"color: {EMOTION_COLORS[code]};")
        self.noisy_label.setVisible(bool(noisy))
        caption = f"Исходная запись · {model}" if noisy else f"Прогноз {model}"
        self.result_caption.setText(caption if probabilities else f"{caption} · баллы")
        if self.comparison is not None:
            self.listen_combo.setItemText(1, self.noise_combo.currentText())
            self.listen_combo.show()
            self.listen_combo.setCurrentIndex(1)
        self.results_table.setHorizontalHeaderItem(1, QTableWidgetItem("Исходная" if noisy else "Оценка"))
        self.update_details()
        self.results_table.setColumnHidden(2, noisy is None)
        for column, prediction in enumerate((clean, noisy), 1):
            if prediction is None:
                continue
            for row, (code, _) in enumerate(CLASS_NAMES):
                value = prediction["scores"][code]
                item = self.results_table.item(row, column)
                item.setText(f"{value:.1%}" if probabilities else f"{value:.2f}")
                font = item.font()
                font.setBold(code == prediction["emotion"])
                item.setFont(font)
                if code == prediction["emotion"]:
                    tint = QColor(EMOTION_COLORS[code])
                    tint.setAlpha(55)
                    item.setBackground(QBrush(tint))

    @Slot()
    def update_details(self):
        expanded = self.details_button.isChecked()
        self.noise_combo.setVisible(expanded)
        self.snr_hint.setVisible(expanded)
        self.details_button.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        active_noise = self.noise_combo.currentIndex() > 0
        self.details_button.setText(self.noise_combo.currentText() if active_noise and not expanded else "Сравнить с шумом")

    @Slot()
    def finish_loading(self):
        self.thread = None
        self.loading_audio = False
        self.open_action.setEnabled(True)
        self.export_action.setEnabled(self.preview is not None)
        self.examples_action.setEnabled(self.samples_dir is not None)
        self.demo_action.setEnabled(self.demo_dir.is_dir())
        self.welcome_open.setEnabled(True)
        self.open_button.setEnabled(True)
        self.welcome_open.setText("Открыть запись…")
        self.open_button.setText("Открыть другую…")
        self.recognize_button.setText("Распознать эмоцию")
        self.update_media_status(self.player.mediaStatus())
        for widget in (self.model_combo, self.noise_combo, self.details_button):
            widget.setEnabled(True)
        self.recognize_button.setEnabled(bool(self.model_combo.currentData() and self.preview is not None and not self.signal_issue))
        self.recognize_button.setToolTip(self.signal_issue)
        if self.close_requested:
            self.close()

    @Slot(str)
    def show_error(self, message: str):
        self.error_label.setText(message)
        self.error_label.show()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not isinstance(self.focusWidget(), (QPushButton, QLineEdit, QComboBox)):
            self.toggle_playback()
            event.accept()
            return
        super().keyPressEvent(event)

    def toggle_playback(self):
        if not self.play_button.isEnabled():
            return
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            if (self.player.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia
                    or self.player.position() >= self.player.duration() > 0):
                self.player.setPosition(0)
            self.player.play()

    def update_media_status(self, status):
        ready = not self.loading_audio and self.preview is not None and status in {
            QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferingMedia,
            QMediaPlayer.MediaStatus.BufferedMedia, QMediaPlayer.MediaStatus.StalledMedia,
            QMediaPlayer.MediaStatus.EndOfMedia,
        }
        self.play_button.setEnabled(ready)
        self.update_seekability(self.player.isSeekable())

    def playback_error(self, _error, message):
        if self.player.source().isValid():
            self.show_error(f"Воспроизведение: {message}")

    def update_playback(self, state):
        self.play_button.setText("Пауза" if state == QMediaPlayer.PlaybackState.PlayingState else "Слушать")

    def update_duration(self, duration):
        self.update_position(self.player.position())

    def update_seekability(self, seekable):
        self.wave_plot.set_seekable(bool(seekable and self.preview and not self.loading_audio))

    def seek_audio(self, seconds):
        if self.player.isSeekable():
            position = min(round(seconds * 1000), self.player.duration())
            self.player.setPosition(position)
            self.update_position(self.player.position())

    def update_position(self, position):
        self.wave_plot.set_position(position / 1000)
        duration = self.player.duration() / 1000 or (self.preview.duration_s if self.preview else 0)
        def time_text(seconds):
            value = int(seconds)
            return f"{value//60:02d}:{value%60:02d}"
        self.position_label.setText(f"{time_text(position/1000)} / {time_text(duration)}")

    def export_metadata(self):
        if self.preview is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить сведения", Path(self.preview.path).stem + ".json", "JSON (*.json)")
        if path:
            info = self.preview.metadata()
            info.update(model_connected=bool(self.model_combo.currentData()), prediction=self.prediction)
            self.save_text(path, json.dumps(info, ensure_ascii=False, indent=2))

    def save_text(self, path, content):
        try:
            Path(path).write_text(content, encoding="utf-8")
        except OSError as error:
            self.show_error(str(error))

    def closeEvent(self, event):
        self.session.close(wait=self.thread is None)
        if self.thread is not None:
            self.close_requested = True
            event.ignore()
            return
        self.player.stop()
        self.player.setSource(QUrl())
        super().closeEvent(event)
