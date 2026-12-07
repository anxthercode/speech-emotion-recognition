"""Select one CNN from two refinements and fixed weight averages on validation speakers."""
import argparse
import json
from pathlib import Path

from filelock import FileLock
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from ser.confidence import fit_temperature
from ser.dataset import PreparedDataset
from ser.inference import Predictor
from ser.train_cnn import save_torch, seed_everything
from ser.training_common import digest, write_json
from .refine_tone_cnn import CONDITIONS, assess, training_batch, training_noise
from .train_robust_cnn import AugmentedLogMel, ValidationData
from .train_voice_cnn import RecorderAudio


WEIGHTS = ((0., 1., 0.), (0., 0., 1.), (.25, .75, 0.), (.5, .5, 0.),
           (.25, 0., .75), (.5, 0., .5), (0., .5, .5), (.25, .375, .375), (.5, .25, .25))


def average_states(states, weights):
    indices = [index for index, value in enumerate(weights) if value > 0]
    reference = states[indices[0]]
    for key, tensor in reference.items():
        if tensor.is_floating_point():
            yield key, sum(states[index][key] * weights[index] for index in indices)
        else:
            yield key, torch.stack([states[index][key] for index in indices]).amax(dim=0)


@torch.no_grad()
def refresh_batchnorm(model, data, noise_dir, parameters, device):
    seed = 719
    files = 1536
    seed_everything(seed)
    training = RecorderAudio(data)
    frontend = AugmentedLogMel(data, device)
    noises, sources = training_noise(noise_dir, data)
    if sources != parameters["noise_sources"]:
        raise ValueError("BatchNorm refresh requires the same training noise recordings")
    rng = np.random.default_rng(seed)
    noise_rng = torch.Generator(device=device).manual_seed(seed)
    indices = rng.choice(len(data), size=files, replace=False)
    model.eval()
    for block in (model.conv_block3, model.conv_block4):
        for layer in (block.bn1, block.bn2):
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
    for start in range(0, files, parameters["batch_size"]):
        ids = indices[start:start + parameters["batch_size"]]
        batch = training_batch(training, frontend, noises, ids, parameters, rng, noise_rng)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            model(batch)
    model.eval()
    return {"seed": seed, "training_files": files}


def select(paths, output, device, noise_dir=None):
    selections = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    parent = selections[0]["previous"]
    runs = [parent, *(entry["candidate"] for entry in selections)]
    parent_sha = parent["checkpoint_sha256"]
    if any(entry["previous"]["checkpoint_sha256"] != parent_sha for entry in selections):
        raise ValueError("Both refinements must start from the same checkpoint")
    models = [Predictor(run, device.type) for run in runs]
    data = PreparedDataset(split="speaker", subset="validation")
    split_sha = digest(data.root / "splits/speaker.csv")
    for predictor in models:
        if (predictor.metadata["split_sha256"] != split_sha or predictor.config != data.config
                or predictor.metadata["normalization"] != data.normalization
                or predictor.metadata["dataset_fingerprint"] != data.report["fingerprint"]):
            raise ValueError("Prepared data differs from the checkpoints")

    calibration_actors = models[0].metadata["calibration_speakers"]
    if any(model.metadata["calibration_speakers"] != calibration_actors for model in models):
        raise ValueError("Calibration speakers must be identical")
    calibration = np.isin([r["speaker_id"] for r in data.records], calibration_actors)
    if not calibration.any() or calibration.all():
        raise ValueError("Missing validation or calibration speakers")
    views = {name: ValidationData(data, name, device) for name in CONDITIONS}
    amp = device.type == "cuda"
    model = models[0].model
    states = [{key: value.detach().clone() for key, value in predictor.model.state_dict().items()}
              for predictor in models]
    old_score, old, _ = assess(model, views, ~calibration, amp)
    old_accuracy = old["clean"]["accuracy"]
    history = []
    for weights in WEIGHTS:
        model.load_state_dict(dict(average_states(states, weights)))
        score, measured, _ = assess(model, views, ~calibration, amp)
        accuracy = measured["clean"]["accuracy"]
        history.append({"weights": list(weights), "selection_score": score, "clean_accuracy": accuracy,
                        "promote": score > old_score and accuracy >= old_accuracy})
        print(f"{weights}: clean accuracy {accuracy:.4f}, validation Macro-F1 {score:.4f}", flush=True)
    best = max(history, key=lambda row: (row["promote"], row["selection_score"], row["clean_accuracy"]))
    weights = best["weights"]
    representative = max(zip(runs[1:], weights[1:]), key=lambda pair: pair[1])[0]
    params = {**representative["parameters"]}
    if noise_dir is not None:
        weights = [.9 * value for value in weights]
        weights[0] += 1 - .9
    model.load_state_dict(dict(average_states(states, weights)))
    if noise_dir is not None:
        train = PreparedDataset(root=data.root, split="speaker", subset="train")
        params["batchnorm_refresh"] = {
            **refresh_batchnorm(model, train, noise_dir, params, device), "weights": weights,
        }
    score, measured, p = assess(model, views, ~calibration, amp)
    promote = score > old_score and measured["clean"]["accuracy"] >= old_accuracy
    labels = views["clean"].labels[calibration]
    temperature = fit_temperature(np.tile(labels, len(CONDITIONS)), np.concatenate([a[calibration] for a in p.values()]))
    sources = [{"checkpoint_sha256": run["checkpoint_sha256"], "best_epoch": run["best_epoch"], "weight": weight}
               for run, weight in zip(runs, weights) if weight]
    params["merged_from"] = sources
    info = {**models[0].metadata, "seed": representative["seed"], "parameters": params,
            "temperature": temperature, "amp_enabled": amp}
    model_path = output / "model.pt"
    write_json(output / "metadata.json", info)
    save_torch(model_path, {"state_dict": model.cpu().state_dict(), "metadata": info})
    candidate = {**representative, "parameters": params, "run_directory": output.as_posix(),
                 "checkpoint": model_path.name, "checkpoint_sha256": digest(model_path), "validation": measured["clean"],
                 "selection_score": score}
    write_json(output / "selection.json", {"previous": parent, "candidate": candidate, "promote": promote,
               "rule": selections[0]["rule"], "selection_files": int((~calibration).sum()),
               "calibration_files": int(calibration.sum()), "old_score": old_score, "old": old,
               "new": measured, "temperature": temperature, "weight_search": history})
    print(f"Frozen single CNN {weights}: validation Macro-F1 {score:.4f}, "
          f"clean accuracy {measured['clean']['accuracy']:.4f}, passes validation={promote}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--refresh-batchnorm", type=Path, metavar="TRAINING_NOISE_DIR")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with FileLock(str(args.output / "train.lock"), timeout=0), threadpool_limits(2):
        select(args.selection, args.output, torch.device(args.device), args.refresh_batchnorm)
