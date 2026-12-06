import unittest

import numpy as np

from ser.confidence import confidence_metrics, scale_probabilities


class ToneScoreTests(unittest.TestCase):
    def test_temperature_preserves_decision_and_normalizes_file_scores(self):
        scores = np.array([[.6, .2, .2], [0., .1, .9]])
        calibrated = scale_probabilities(scores, 2.)
        np.testing.assert_array_equal(calibrated.argmax(1), scores.argmax(1))
        np.testing.assert_allclose(calibrated.sum(1), 1.)
        self.assertTrue((calibrated.max(1) < scores.max(1)).all())
        np.testing.assert_array_equal(scale_probabilities(scores, 1.), scores)

    def test_confidence_bins_cover_certain_and_incorrect_predictions(self):
        scores = np.array([[1., 0.], [.3, .7], [.3, .7]])
        measured = confidence_metrics([0, 1, 0], scores)
        self.assertEqual(sum(b["count"] for b in measured["bins"]), 3)
        self.assertAlmostEqual(measured["ece_10"], .2 * 2 / 3)
        self.assertAlmostEqual(measured["bins"][0]["accuracy"], .5)
