"""Train and evaluate one architecture on PAD-UFES-20.

  python ml/train.py --data /path/to/pad-ufes-20 --arch efficientnet_b0 --epochs 25 --loss focal
Outputs models/<arch>.pt (weights + temperature) and models/<arch>.metrics.json (history, val and test metrics).
Run it for each architecture you want to compare, then run ml/compare.py."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.ml.archs import ARCHS, build  # noqa: E402
from dataset import CLASSES, SkinDataset, class_weights, load_metadata, split  # noqa: E402
from evaluate import compute, plot_confusion  # noqa: E402

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class Focal(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__(); self.w, self.g = weight, gamma

    def forward(self, x, y):
        ce = F.cross_entropy(x, y, weight=self.w, reduction="none")
        return (((1 - torch.exp(-ce)) ** self.g) * ce).mean()


def transforms(size):
    train = T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                       T.RandomRotation(30), T.ColorJitter(0.25, 0.25, 0.2, 0.03), T.ToTensor(), T.Normalize(MEAN, STD)])
    ev = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train, ev


@torch.no_grad()
def logits_of(model, loader, dev):
    model.eval(); out, ys = [], []
    for x, y in loader:
        out.append(model(x.to(dev)).float().cpu()); ys.append(y)
    return torch.cat(out), torch.cat(ys)


def fit_temperature(lg, y):
    """Temperature scaling on the validation set so reported confidence is better calibrated."""
    t = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=50)
    def closure():
        opt.zero_grad(); l = F.cross_entropy(lg / t.clamp(min=0.05), y); l.backward(); return l
    opt.step(closure)
    return float(t.clamp(min=0.05))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--arch", default="efficientnet_b0", choices=ARCHS)
    ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--loss", choices=["ce", "weighted_ce", "focal"], default="focal")
    ap.add_argument("--sampler", action="store_true", help="oversample rare classes (e.g. melanoma)")
    ap.add_argument("--patience", type=int, default=6); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models"); ap.add_argument("--mlflow", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path(a.out); out.mkdir(exist_ok=True)

    tr, va, te = split(load_metadata(a.data), a.seed)
    print({k: len(v) for k, v in dict(train=tr, val=va, test=te).items()}, "device:", dev)
    ttr, tev = transforms(a.size)
    nw = 2 if dev != "cpu" else 0
    sampler = None
    if a.sampler:
        cw = class_weights(tr["label"].values)
        sampler = WeightedRandomSampler(cw[tr["label"].values], len(tr), replacement=True)
    dl_tr = DataLoader(SkinDataset(tr, ttr), a.bs, shuffle=sampler is None, sampler=sampler, num_workers=nw)
    dl_va = DataLoader(SkinDataset(va, tev), a.bs, num_workers=nw)
    dl_te = DataLoader(SkinDataset(te, tev), a.bs, num_workers=nw)

    model, _ = build(a.arch, len(CLASSES), pretrained=True); model.to(dev)
    w = torch.tensor(class_weights(tr["label"].values), dtype=torch.float32, device=dev)
    crit = {"ce": nn.CrossEntropyLoss(), "weighted_ce": nn.CrossEntropyLoss(weight=w), "focal": Focal(w)}[a.loss]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    if a.mlflow:
        import mlflow; mlflow.start_run(run_name=a.arch); mlflow.log_params(vars(a))

    best, bad, hist, ck = -1.0, 0, [], out / f"{a.arch}.pt"
    for ep in range(a.epochs):
        model.train(); t0, tot = time.time(), 0.0
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step(); tot += loss.item() * len(y)
        sched.step()
        lg, y = logits_of(model, dl_va, dev)
        m = compute(y.numpy(), torch.softmax(lg, 1).numpy(), CLASSES)
        row = {"epoch": ep + 1, "train_loss": tot / len(tr), "val_macro_f1": m["macro_f1"], "val_balanced_acc": m["balanced_accuracy"], "sec": round(time.time() - t0)}
        hist.append(row); print(row)
        if a.mlflow:
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=ep)
        if m["macro_f1"] > best:  # model selection by macro F1 (accuracy is misleading with this imbalance)
            best, bad = m["macro_f1"], 0
            torch.save({"arch": a.arch, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "classes": CLASSES}, ck)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping"); break

    state = torch.load(ck, map_location="cpu"); model.load_state_dict(state["state_dict"]); model.to(dev)
    lg, y = logits_of(model, dl_va, dev); T_ = fit_temperature(lg, y)
    state["temperature"] = T_; state["version"] = a.arch; torch.save(state, ck)
    lg, y = logits_of(model, dl_te, dev)
    test = compute(y.numpy(), torch.softmax(lg / T_, 1).numpy(), CLASSES)
    plot_confusion(test["confusion_matrix"], CLASSES, out / f"{a.arch}.confusion.png")
    meta = {"arch": a.arch, "args": vars(a), "classes": CLASSES, "temperature": T_, "history": hist, "test": test,
            "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)}}
    (out / f"{a.arch}.metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"TEST macro-F1 {test['macro_f1']:.3f}  balanced-acc {test['balanced_accuracy']:.3f}  MCC {test['mcc']:.3f}")
    if a.mlflow:
        mlflow.log_metrics({"test_macro_f1": test["macro_f1"], "test_balanced_acc": test["balanced_accuracy"]}); mlflow.end_run()


if __name__ == "__main__":
    main()
