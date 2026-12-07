"""Persistent CPU inference process. Qt never imports or initializes PyTorch."""
from contextlib import suppress
import json
import os
import subprocess
import sys
import threading

import numpy as np

from .inference import PROJECT


class VoiceSession:
    """One sequential request per window. Killing the child also releases a blocked pipe read."""
    def __init__(self):
        self.process = None
        self.lock = threading.Lock()
        self.closed = False

    @staticmethod
    def _reap(process):
        process.wait()
        for pipe in (process.stdin, process.stdout):
            with suppress(OSError):
                pipe.close()

    def predict(self, run, wave, rate, kind, snr):
        with self.lock:
            if self.closed:
                raise RuntimeError("Окно закрыто.")
            if self.process is None or self.process.poll() is not None:
                if self.process is not None:
                    self._reap(self.process)
                self.process = subprocess.Popen(
                    [sys.executable, "-u", "-m", "ser.voice_service"], cwd=PROJECT,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    env={**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
            process = self.process
        deadline = threading.Timer(60, process.kill)
        deadline.daemon = True
        deadline.start()
        try:
            wave = np.ascontiguousarray(wave, dtype="<f4")
            header = {"run": run, "rate": rate, "samples": len(wave), "kind": kind, "snr": snr}
            process.stdin.write(json.dumps(header).encode() + b"\n")
            process.stdin.write(memoryview(wave))
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise EOFError
            reply = json.loads(line)
            if "error" in reply:
                raise ValueError(reply["error"])
            size = reply["mixed_samples"] * 4
            raw = process.stdout.read(size)
            if len(raw) != size:
                raise EOFError
            return reply["result"], np.frombuffer(raw, dtype="<f4") if size else None
        except (EOFError, BrokenPipeError, OSError) as error:
            process.kill()
            raise RuntimeError("Процесс распознавания остановился. Можно повторить попытку.") from error
        finally:
            deadline.cancel()

    def close(self, wait=True):
        with self.lock:
            self.closed = True
            if self.process is not None:
                self.process.kill()
                if wait:
                    self._reap(self.process)
                    self.process = None


def serve():
    from .inference import Predictor
    import torch

    torch.set_num_threads(2)
    predictors = {}
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    for line in source:
        header = json.loads(line)
        raw = source.read(header["samples"] * 4)
        if len(raw) != header["samples"] * 4:
            break
        mixture = b""
        try:
            run = header["run"]
            name = run["model"]
            predictor = predictors.get(name)
            if predictor is None or predictor.run != run:
                predictor = Predictor(run, "cpu")
                predictors[name] = predictor

            def keep_mix(mixed, rate):
                nonlocal mixture
                mixture = np.asarray(mixed, dtype="<f4").tobytes()

            result = predictor.compare_waveform(np.frombuffer(raw, dtype="<f4"), header["rate"],
                                                header["kind"], header["snr"], on_mixture=keep_mix)
            reply = {"result": result, "mixed_samples": len(mixture) // 4}
        except Exception as error:
            reply, mixture = {"error": str(error)}, b""
        sink.write(json.dumps(reply).encode() + b"\n")
        sink.write(mixture)
        sink.flush()


if __name__ == "__main__":
    serve()
