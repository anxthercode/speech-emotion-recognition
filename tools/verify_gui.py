"""Offscreen integration probes and captures of the existing application."""
import os
import argparse
import io
import tempfile
import subprocess
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer
from PySide6.QtTest import QTest
from qt_gui.main import MainWindow, configure_application, CONDITIONS, CLASS_NAMES
from qt_gui.audio import load_preview
from ser.inference import Predictor, deployed_cnn
from threadpoolctl import threadpool_limits

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=Path('reports/verification'))
parser.add_argument('--screenshots',action='store_true')
args=parser.parse_args()
OUT=args.output.resolve()
OUT.mkdir(parents=True,exist_ok=True)
app=QApplication([])
configure_application(app)
window=MainWindow()
window.show()
def wait_worker():
    deadline=time.monotonic()+70
    while window.thread is not None and time.monotonic()<deadline:
        app.processEvents()
        time.sleep(.01)
    assert window.thread is None, 'Worker timed out'
    assert not window.error_label.isVisible(),window.error_label.text()

def timed_recognition():
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(40)
    times = [time.perf_counter()]

    def tick():
        times.append(time.perf_counter())
        if window.thread is None or times[-1] - times[0] > 70:
            loop.quit()

    timer.timeout.connect(tick)
    timer.start()
    window.recognize()
    loop.exec()
    timer.stop()
    assert window.thread is None and window.prediction, window.error_label.text()
    gaps = np.diff(times)
    if times[-1] - times[0] > 2:
        assert max(gaps) < 2, f"Qt did not dispatch events for {max(gaps):.2f}s"
    return {"elapsed_s": round(times[-1] - times[0], 3), "longest_ui_interval_s": round(float(max(gaps)), 3)}


report={'predictions':[],'geometry':[],'silence':{},'formats':[]}
screenshot_audio = window.samples_dir / '1003_DFA_NEU_XX_white10.wav'
window.load_file(str(screenshot_audio))
wait_worker()
report["responsiveness"] = {key: timed_recognition() for key in ("first", "repeat")}
record=ROOT/'data/raw/CREMA-D/AudioWAV/1003_DFA_ANG_XX.wav'
window.load_file(str(record))
wait_worker()
window.details_button.setChecked(True)
with threadpool_limits(2):
    model = 'cnn'
    predictor=Predictor(deployed_cnn())
    predictor.torch.set_num_threads(2)
    for condition,snr in [('clean',None),('white',0),('background',10)]:
        window.noise_combo.setCurrentIndex(next(i for i,(kind,_,level) in enumerate(CONDITIONS) if (kind,level)==(condition,snr)))
        window.recognize()
        wait_worker()
        expected=predictor.compare_waveform(window.preview.waveform,window.preview.sample_rate,condition,snr)
        assert window.prediction==expected
        if condition != 'clean':
            assert window.listen_combo.currentIndex() == 1
            assert window.player.sourceDevice() is window.mix_buffer
            decoded, rate = sf.read(io.BytesIO(bytes(window.mix_buffer.data())), dtype='float32')
            mix = window.comparison[0]
            np.testing.assert_allclose(decoded, mix / max(1., float(abs(mix).max())), atol=1/32768)
            assert rate == predictor.config.sample_rate
            np.testing.assert_array_equal(window.wave_plot.data, mix)
            np.testing.assert_array_equal(window.mel_plot.data, window.comparison[1])
            scale = window.mel_plot.vmax
            window.listen_combo.setCurrentIndex(0)
            assert Path(window.player.source().toLocalFile()).samefile(record)
            assert window.mel_plot.vmax == scale
            np.testing.assert_array_equal(window.wave_plot.data, window.preview.waveform)
        inspected = expected['clean'] if condition == 'clean' else expected['noisy']
        report['predictions'].append({'model':model,'condition':condition,'snr_db':snr,
                                      'emotion':inspected['emotion'],'clean_emotion':expected['clean']['emotion'],
                                      'matches_cli_backend':True})
        if args.screenshots and condition=='background':
            window.grab().save(str(OUT/f'gui_{model}_noise.png'))
    for width,height in [(1040,760),(1280,880),(1920,1080)]:
        window.resize(width,height)
        window.details_button.setChecked(False)
        QTest.qWait(50)
        before=[p.geometry().getRect() for p in (window.wave_plot,window.mel_plot)]
        window.details_button.setChecked(True)
        QTest.qWait(50)
        after=[p.geometry().getRect() for p in (window.wave_plot,window.mel_plot)]
        assert before==after, (width,height,before,after)
        assert window.results_table.verticalScrollBar().maximum() == 0
        last_row = window.results_table.visualItemRect(window.results_table.item(5, 1)).center()
        point = window.results_table.viewport().mapTo(window, last_row)
        assert window.childAt(point) is window.results_table.viewport()
        report['geometry'].append({'width':width,'height':height,'plots_do_not_move':True,'six_scores_visible':True})
        if args.screenshots:
            window.grab().save(str(OUT/f'gui_{width}x{height}.png'))
    temporary=tempfile.TemporaryDirectory()
    scratch=Path(temporary.name)
    with patch('qt_gui.main.QFileDialog.getSaveFileName',return_value=(str(scratch/'export_example.json'),'JSON')):
        window.export_metadata()
    exported=json.loads((scratch/'export_example.json').read_text(encoding='utf-8'))
    assert exported['prediction']==window.prediction and exported['model_connected']
    report['json_export']='verified'
    window.load_file(str(screenshot_audio))
    wait_worker()
    window.noise_combo.setCurrentIndex(next(i for i,(kind,_,_) in enumerate(CONDITIONS) if kind == 'clean'))
    report['screenshot_audio'] = {'filename':screenshot_audio.name, 'reference':'NEU', 'predictions':{}}
    window.recognize()
    wait_worker()
    expected = predictor.predict_waveform(window.preview.waveform, window.preview.sample_rate)
    assert window.prediction == {'clean':expected}
    assert window.predicted_label.isVisible()
    assert window.predicted_label.text() == dict(CLASS_NAMES)[expected['emotion']]
    report['screenshot_audio']['predictions'][model] = {
        'emotion':expected['emotion'], 'visible_label':window.predicted_label.text(),
        'checkpoint_sha256':predictor.run['checkpoint_sha256'],
    }
    # A stopped inference process must be replaced on the next recognition.
    previous = window.session.process
    previous.kill()
    previous.wait(timeout=5)
    window.recognize()
    wait_worker()
    assert window.prediction == {"clean": expected}
    assert window.session.process is not previous
    report["worker_recovery"] = True
    tone=(.1*np.sin(2*np.pi*440*np.arange(16000)/16000)).astype(np.float32)
    for ext,fmt,subtype in [('wav','WAV','PCM_16'),('mp3','MP3','MPEG_LAYER_III'),('flac','FLAC','PCM_16'),('ogg','OGG','VORBIS'),('aiff','AIFF','PCM_16')]:
        path=scratch/f'audio.{ext}'
        sf.write(path,tone,16000,format=fmt,subtype=subtype)
        preview=load_preview(str(path))
        assert np.isfinite(preview.log_mel).all()
        report['formats'].append(ext)
    for codec in ("aac", "alac"):
        path = scratch / f"Диктофон {codec}.m4a"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(record), "-ar", "44100", "-c:a", codec,
                        str(path)], check=True)
        window.load_file(str(path))
        wait_worker()
        window.recognize()
        wait_worker()
        expected = predictor.predict_waveform(window.preview.waveform, window.preview.sample_rate)
        assert window.prediction == {"clean": expected}
        report["formats"].append(f"m4a/{codec}")
    silence=scratch/'silence.wav'
    sf.write(silence, np.zeros(64000), 16000)
    window.load_file(str(silence))
    while window.thread is not None:
        QTest.qWait(20)
    assert not window.recognize_button.isEnabled() and window.prediction is None
    assert window.signal_issue and window.preview.path == str(silence.resolve())
    report['silence'] = {'recognition_disabled': True, 'prediction': None}
window.close()
window.deleteLater()
QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
# Qt Multimedia releases native file handles asynchronously on Windows.
deadline = time.monotonic() + 5
while True:
    try:
        temporary.cleanup()
        break
    except PermissionError:
        if time.monotonic() >= deadline:
            raise
        QTest.qWait(50)
(OUT/'gui_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=True,indent=2))
