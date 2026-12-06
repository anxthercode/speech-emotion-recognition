"""Check waveform padding, training features and the compatible CNN head."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from ser.cnn import EmotionCNN
from ser.features import DEFAULT_AUDIO, log_mel_window
from tools.train_robust_cnn import AugmentedLogMel, PARAMETERS


class RobustCNNTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        cfg = DEFAULT_AUDIO
        normalization = {"log_mel": {"mean": [-43.] * cfg.n_mels, "std": [16.] * cfg.n_mels}}
        self.frontend = AugmentedLogMel(SimpleNamespace(config=cfg, normalization=normalization), torch.device("cpu"))
        rng = np.random.default_rng(83)
        self.signal = rng.normal(0, .03, size=19000).astype(np.float32)
        self.audio = torch.from_numpy(np.pad(self.signal, (0, cfg.window_samples - len(self.signal)))[None])

    def test_training_log_mel_matches_inference_for_short_padded_audio(self):
        actual = self.frontend.log_mel(self.audio)[0, 0].numpy()
        expected = (log_mel_window(self.signal) + 43.) / 16.
        np.testing.assert_allclose(actual, expected, atol=3e-5)

    def test_white_and_colored_noise_meet_snr_and_only_mix_real_samples(self):
        for white_fraction in (1., 0.):
            params = {**PARAMETERS, "snr_range_db": [10, 10], "clean_fraction": 0, "white_fraction": white_fraction}
            mixed = self.frontend.mix(self.audio, [len(self.signal)], params, torch.Generator().manual_seed(17))[0].numpy()
            np.testing.assert_array_equal(mixed[len(self.signal):], 0)
            residual = mixed[:len(self.signal)] - self.signal
            snr = 10 * np.log10(np.mean(self.signal ** 2) / np.mean(residual ** 2))
            self.assertAlmostEqual(float(snr), 10, places=4)

    def test_frequency_statistics_gradients_are_finite_at_silence(self):
        model = EmotionCNN(0., architecture="frequency_stats")
        logits = model(torch.zeros(2, 1, 64, 397))
        self.assertEqual(logits.shape, (2, 6))
        logits.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
