"""Fine-tune the recorder CNN, average late weights, and freeze a validation-only choice."""
import argparse
import json
from pathlib import Path

from .train_voice_cnn import RecorderAudio
from .train_robust_cnn import AugmentedLogMel, ValidationData, validation_scores
from filelock import FileLock
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ser.dataset import PreparedDataset
from ser.inference import Predictor
from ser.train_cnn import seed_everything, save_torch
from ser.training_common import digest, metadata, write_json


def refine(device):
    root = Path("runs/voice_cnn")
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    parent = selection["candidate"]
    dataset = PreparedDataset(split="speaker", subset="train")
    validation = PreparedDataset(split="speaker", subset="validation")
    training = RecorderAudio(dataset)
    frontend = AugmentedLogMel(dataset, device)
    predictor = Predictor(parent, device.type)
    if (predictor.config != dataset.config or predictor.metadata["normalization"] != dataset.normalization
            or predictor.metadata["split_sha256"] != digest(dataset.root / "splits/speaker.csv")):
        raise ValueError("Training data changed since the parent checkpoint.")
    model = predictor.model
    params = {**parent["parameters"], "parent_sha256": parent["checkpoint_sha256"],
              "learning_rate": .0001, "max_epochs": 12, "average_from": 5, "snr_range_db": [-2, 18],
              "scheduler": "constant", "recipe_sha256": digest(__file__)}
    directory = root / "speaker_refined"
    directory.mkdir(exist_ok=True)
    seed_everything(43)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    average = torch.optim.swa_utils.AveragedModel(model)
    amp = params["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def batches(epoch):
        rng = np.random.default_rng(430000 + epoch)
        noise = torch.Generator(device=device).manual_seed(430000 + epoch)
        order = rng.permutation(len(dataset))
        for start in range(0, len(order), params["batch_size"]):
            indices = order[start:start + params["batch_size"]]
            raw, lengths = training.crop_batch(indices, rng)
            mixed = frontend.mix(torch.as_tensor(raw, device=device), lengths, params, noise)
            yield frontend.log_mel(mixed), torch.as_tensor(training.labels[indices], device=device)

    for epoch in range(1, params["max_epochs"] + 1):
        model.train()
        for inputs, targets in batches(epoch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = torch.nn.functional.cross_entropy(model(inputs), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        if epoch >= params["average_from"]:
            average.update_parameters(model)
        print(f"Fine-tuning epoch {epoch:02d}, last batch loss {loss.item():.3f}", flush=True)

    torch.optim.swa_utils.update_bn((x for x, _ in batches(0)), average)
    views = {k: ValidationData(validation, k, device) for k in ("clean", "white", "pink")}
    score, measured, _ = validation_scores(average.module, views, params["batch_size"], amp)
    info = metadata(dataset, "cnn", params, 43)
    info.update(amp_enabled=amp, device=str(device))
    write_json(directory / "metadata.json", info)
    save_torch(directory / "best.pt", {"metadata": info, "state_dict": average.module.state_dict()})
    trial = {"complete": True, "model": "cnn", "split": "speaker", "seed": 43, "parameters": params,
             "validation": measured["clean"], "validation_conditions": measured, "selection_score": score,
             "train_files": len(dataset), "validation_files": len(validation), "run_directory": directory.as_posix(),
             "checkpoint": "best.pt", "checkpoint_sha256": digest(directory / "best.pt")}
    write_json(directory / "result.json", trial)
    selected = max([selection["selected"], trial], key=lambda run: run["selection_score"])
    write_json(root / "final_selection.json", {**selection, "refined": trial, "selected": selected})
    print(f"Selected {selected['run_directory']} by validation macro-F1 {selected['selection_score']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with FileLock("runs/voice_cnn/train.lock", timeout=0), threadpool_limits(2):
        refine(torch.device(args.device))
