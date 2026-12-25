"""Local supervised adaptation using separate CSV manifests, original label encoding."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Dataset

from .predict import MEAN, STD


class Chips(Dataset):
    def __init__(self, root, rows):
        self.root, self.rows = root, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with rasterio.open(self.root / r["image"]) as f:
            x = f.read()
        with rasterio.open(self.root / r["label"]) as f:
            y = f.read(1)
        if (
            x.shape != (3, 256, 256)
            or x.dtype != np.uint8
            or y.shape != (256, 256)
            or not np.isin(y, [0, 1, 2]).all()
            or not (y != 0).any()
        ):
            raise ValueError(r)
        return torch.from_numpy((x.astype(np.float32) / 255 - MEAN) / STD), torch.from_numpy(
            np.where(y == 1, 1, np.where(y == 2, 0, 255)).astype(np.int64)
        )


def load_rows(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def loss(z, y):
    z = z.float()
    ce = torch.nn.functional.cross_entropy(z, y, ignore_index=255)
    v = y != 255
    p = z.softmax(1)[:, 1][v]
    t = (y[v] == 1).float()
    d1 = (2 * (p * t).sum() + 1) / ((p + t).sum() + 1)
    d0 = (2 * ((1 - p) * (1 - t)).sum() + 1) / ((2 - p - t).sum() + 1)
    return 0.5 * ce + 0.5 * (1 - (d1 + d0) / 2)


def evaluate(m, loader, device):
    m.eval()
    c = torch.zeros(4, dtype=torch.long, device=device)
    with torch.inference_mode():
        for x, y in loader:
            y = y.to(device)
            z = m(x.to(device))
            v = y != 255
            c += torch.bincount((2 * y[v] + z.argmax(1)[v]), minlength=4)
    tn, fp, fn, tp = c.tolist()

    def d(a, b):
        return a / b if b else None

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "water_iou": d(tp, tp + fp + fn),
        "water_f1": d(2 * tp, 2 * tp + fp + fn),
        "precision": d(tp, tp + fp),
        "recall": d(tp, tp + fn),
        "nonwater_iou": d(tn, tn + fp + fn),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "train", "validation", "weights", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--test", type=Path)
    p.add_argument("--backbone", choices=["frozen", "full"], default="frozen")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    datasets = [load_rows(a.train), load_rows(a.validation)] + ([load_rows(a.test)] if a.test else [])
    seen = set()
    for rr in datasets:
        ids = {(a.root / r["image"]).resolve() for r in rr}
        if not rr or len(ids) != len(rr) or seen & ids:
            raise ValueError("Empty, duplicate or overlapping manifests")
        seen |= ids
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=2).to(device)
    model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True), strict=True)
    enc = {id(p) for p in model.encoder.parameters()}
    for p in model.encoder.parameters():
        p.requires_grad_(a.backbone == "full")
    groups = [{"params": [p for p in model.parameters() if id(p) not in enc], "lr": a.lr}]
    if a.backbone == "full":
        groups.append({"params": list(model.encoder.parameters()), "lr": a.lr / 10})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    train, val, *test = [
        DataLoader(Chips(a.root, r), batch_size=a.batch_size, shuffle=i == 0, num_workers=0)
        for i, r in enumerate(datasets)
    ]
    baseline = evaluate(model, val, device)
    best = baseline["water_iou"]
    if best is None:
        raise ValueError("Validation requires water annotations")

    def state():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    weights = state()
    best_epoch = 0
    history = []
    for e in range(a.epochs):
        model.train()
        if a.backbone == "frozen":
            model.encoder.eval()
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eval()
        total = 0.0
        for x, y in train:
            optimizer.zero_grad(set_to_none=True)
            batch_loss = loss(model(x.to(device)), y.to(device))
            if not torch.isfinite(batch_loss):
                raise RuntimeError("Nonfinite loss")
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(batch_loss.item())
        metrics = evaluate(model, val, device)
        history.append({"epoch": e + 1, "train_loss": total / len(train), "validation": metrics})
        if metrics["water_iou"] is not None and metrics["water_iou"] > best:
            best = metrics["water_iou"]
            weights = state()
            best_epoch = e + 1
        print(history[-1], flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    model.load_state_dict(weights)
    torch.save(weights, a.out / "fine_tuned.pth")
    report = {
        "backbone": a.backbone,
        "best_epoch": best_epoch,
        "baseline_validation": baseline,
        "best_validation": evaluate(model, val, device),
        "history": history,
    }
    if test:
        report["fine_tuned_test"] = evaluate(model, test[0], device)
        model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True))
        report["baseline_test"] = evaluate(model, test[0], device)
    (a.out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
