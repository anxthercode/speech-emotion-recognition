import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from ser.augmentation import validation_waveform
from ser.features import DEFAULT_AUDIO, extract_features, mfcc_features
from tools.train_robust_classical import FRAMES_PER_VIEW, load_views


class RobustClassicalTests(unittest.TestCase):
    def test_labels_and_features_follow_each_waveform_view(self):
        with tempfile.TemporaryDirectory() as folder, threadpool_limits(limits=1):
            root = Path(folder)
            (root / "features").mkdir()
            records = [{"file_id": "clip_a", "label_id": "4"}, {"file_id": "clip_b", "label_id": "2"}]
            waveforms = []
            for i, row in enumerate(records):
                signal = np.random.default_rng(i).normal(0, .05, 20000).astype(np.float32)
                np.savez(root / "features" / f"{row['file_id']}.npz", **extract_features(signal))
                waveforms.append(signal)
            normalization = {key: {"mean": np.zeros(size), "std": np.ones(size)}
                             for key, size in (("svm", 78), ("mfcc", 39))}
            data = SimpleNamespace(root=root, records=records, config=DEFAULT_AUDIO,
                                   subset="train", normalization=normalization)
            training = load_views(data)
            np.testing.assert_array_equal(training["augmented"].labels, [4, 4, 2, 2])
            np.testing.assert_allclose(training["augmented"].vectors[::2], training["clean"].vectors)
            self.assertTrue(all(len(frames) == FRAMES_PER_VIEW for frames in training["augmented"].sequences))
            self.assertFalse(np.allclose(training["augmented"].vectors[0], training["augmented"].vectors[1]))
            data.subset = "validation"
            for kind, view in load_views(data).items():
                np.testing.assert_array_equal(view.labels, [4, 2])
                for i, (row, waveform) in enumerate(zip(records, waveforms)):
                    if kind != "clean":
                        waveform = validation_waveform(waveform, row["file_id"], kind)
                    mfcc = mfcc_features(waveform)
                    np.testing.assert_allclose(view.sequences[i], mfcc)
                    np.testing.assert_allclose(view.vectors[i], np.r_[mfcc.mean(0), mfcc.std(0)])
            data.subset = "test"
            with self.assertRaisesRegex(ValueError, "train and validation only"):
                load_views(data)
