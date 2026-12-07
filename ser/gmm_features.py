"""Utterance-level statistics of MFCCs for the NumPy Gaussian mixtures."""
import numpy as np


def utterance_mfcc(frames, recipe):
    static = frames[:, :frames.shape[1] // 3]
    if recipe == "moments":
        return np.concatenate((static.mean(axis=0), frames.std(axis=0)))

    active = frames[frames[:, 0] >= np.quantile(frames[:, 0], .30)]
    cepstra = active[:, :static.shape[1]]
    summary = (cepstra.mean(axis=0), active.std(axis=0))
    if recipe == "active":
        return np.concatenate(summary)
    if recipe == "quantiles":
        low, middle, high = np.quantile(cepstra, [.10, .50, .90], axis=0)
        return np.concatenate((*summary, middle - low, high - middle))
    raise ValueError(f"Unknown utterance MFCC recipe: {recipe}")


def project_mfcc(vectors, transform):
    matrix = np.asarray(vectors, dtype=np.float64)
    standardized = (matrix - transform["mean"]) / transform["std"]
    return standardized @ transform["projection"]


def blend_log_scores(frame, utterance, utterance_weight):
    def standardized(scores):
        return (scores - scores.mean(axis=1, keepdims=True)) / np.maximum(scores.std(axis=1, keepdims=True), 1e-8)

    return (1 - utterance_weight) * standardized(frame) + utterance_weight * standardized(utterance)
