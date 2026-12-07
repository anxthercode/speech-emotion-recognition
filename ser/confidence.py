"""File-level temperature scaling and diagnostics for the six emotion scores."""
import numpy as np


def scale_probabilities(probabilities, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid calibration temperature")
    if temperature == 1:
        return probabilities
    logits = np.log(np.maximum(probabilities, 1e-12)) / temperature
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def fit_temperature(labels, probabilities):
    from scipy.optimize import minimize_scalar

    def nll(temperature):
        calibrated = scale_probabilities(probabilities, temperature)
        return -np.log(calibrated[np.arange(len(labels)), labels].clip(1e-12)).mean()

    fit = minimize_scalar(nll, bounds=(.4, 4.), method="bounded")
    return float(fit.x) if fit.success and nll(fit.x) < nll(1.) else 1.


def confidence_metrics(labels, probabilities):
    labels = np.asarray(labels)
    predicted = probabilities.argmax(1)
    confidence = probabilities.max(1)
    correct = predicted == labels
    bins = []
    indices = np.minimum((confidence * 10).astype(int), 9)
    calibration_error = 0.
    for i in range(10):
        mask = indices == i
        if mask.any():
            observed, estimate = correct[mask].mean(), confidence[mask].mean()
            calibration_error += mask.mean() * abs(estimate - observed)
            bins.append({"lower": i / 10, "count": int(mask.sum()), "accuracy": float(observed),
                         "mean_confidence": float(estimate)})
    return {"nll": float(-np.log(probabilities[np.arange(len(labels)), labels].clip(1e-12)).mean()),
            "brier": float(np.square(probabilities - np.eye(probabilities.shape[1])[labels]).sum(1).mean()),
            "ece_10": float(calibration_error), "bins": bins}
