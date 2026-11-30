"""Train and evaluate one architecture on the supported combined image datasets.

  python ml/training/train.py --data data/combined_datasets --arch efficientnet_b0 --epochs 25 --loss focal
Outputs models/<arch>.pt (weights + temperature) and models/<arch>.metrics.json (history, val and test metrics).
Run it for each architecture you want to compare, then run ml/compare.py."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ml.archs import ARCHS, build, classification_head, set_trainable  # noqa: E402
import dataset as dataset_module  # noqa: E402
from dataset import SkinDataset, class_weights, load_metadata, split  # noqa: E402
from evaluate import compute, plot_confusion  # noqa: E402

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class Focal(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__(); self.w, self.g = weight, gamma

    def forward(self, x, y):
        ce = F.cross_entropy(x, y, weight=self.w, reduction="none")
        return (((1 - torch.exp(-ce)) ** self.g) * ce).mean()


def transforms(size, augmentation=True):
    ev = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
                    T.ToTensor(), T.Normalize(MEAN, STD)])
    if not augmentation:
        return ev, ev
    train = T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                       T.RandomRotation(30), T.ColorJitter(0.25, 0.25, 0.2, 0.03), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train, ev


@torch.no_grad()
def logits_of(model, loader, dev):
    model.eval(); out, ys = [], []
    for x, y in loader:
        out.append(model(x.to(dev)).float().cpu()); ys.append(y[:, 0])
    return torch.cat(out), torch.cat(ys)


@torch.no_grad()
def timed_logits_of(model, loader, dev):
    """Measure model-forward latency per image after one batch warmup.

    Image decoding, transforms, and host-to-device transfer are excluded; GPU
    work is synchronized so asynchronous kernels are included in the timing.
    """
    model.eval()
    first_batch = next(iter(loader), None)
    if first_batch is None:
        raise ValueError("Cannot time inference on an empty loader")

    def synchronize():
        if dev == "cuda":
            torch.cuda.synchronize()
        elif dev == "mps":
            torch.mps.synchronize()

    model(first_batch[0].to(dev))  # warmup
    synchronize()
    outputs, labels = [], []
    elapsed, count = 0.0, 0
    for x, y in loader:
        x = x.to(dev)
        synchronize()
        start = time.perf_counter()
        logits = model(x).float()
        synchronize()
        elapsed += time.perf_counter() - start
        count += len(x)
        outputs.append(logits.cpu())
        labels.append(y[:, 0])
    return torch.cat(outputs), torch.cat(labels), elapsed / max(1, count)


@torch.no_grad()
def evaluate_epoch(model, loader, dev, class_to_main, class_to_super, criterion):
    model.eval()
    total_loss, count, outputs, labels = 0.0, 0, [], []
    for x, targets in loader:
        x, targets = x.to(dev), targets.to(dev)
        logits = model(x).float()
        loss = hierarchy_loss(logits, targets, class_to_main, class_to_super, criterion)
        total_loss += float(loss) * len(targets)
        count += len(targets)
        outputs.append(logits.cpu())
        labels.append(targets[:, 0].cpu())
    return total_loss / max(1, count), torch.cat(outputs), torch.cat(labels)


def save_history_plot(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, (ax_loss, ax_metric) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax_loss.plot(epochs, [row["train_loss"] for row in history], marker="o", label="Train loss")
    ax_loss.plot(epochs, [row["val_loss"] for row in history], marker="o", label="Validation loss")
    ax_loss.set(title="Training and validation loss", xlabel="Epoch", ylabel="Hierarchical loss")
    ax_loss.grid(alpha=0.25); ax_loss.legend()
    ax_metric.plot(epochs, [row["train_accuracy"] for row in history], marker="o", label="Training accuracy")
    ax_metric.plot(epochs, [row["val_accuracy"] for row in history], marker="o", label="Validation accuracy")
    ax_metric.set(title="Accuracy", xlabel="Epoch", ylabel="Score", ylim=(0, 1))
    ax_metric.grid(alpha=0.25); ax_metric.legend()
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def save_curve_plots(y, probabilities, classes, out):
    """Save one-vs-rest ROC and precision-recall plots from the held-out test predictions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve, auc, average_precision_score

    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(9, 7))
    for idx, name in enumerate(classes):
        binary = (y == idx).astype(int)
        if binary.min() == binary.max():
            continue
        fpr, tpr, _ = roc_curve(binary, probabilities[:, idx])
        ax.plot(fpr, tpr, linewidth=0.8, alpha=0.55, label=f"{name} (AUC {auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(title="Test one-vs-rest ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    ax.grid(alpha=0.25)
    if len(classes) <= 12:
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "roc_curves.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    for idx, name in enumerate(classes):
        binary = (y == idx).astype(int)
        if binary.sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(binary, probabilities[:, idx])
        ap = average_precision_score(binary, probabilities[:, idx])
        ax.plot(recall, precision, linewidth=0.8, alpha=0.55, label=f"{name} (AP {ap:.2f})")
    ax.set(title="Test one-vs-rest precision-recall curves", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=0.25)
    if len(classes) <= 12:
        ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "precision_recall_curves.png", dpi=160); plt.close(fig)


def metadata_fingerprint(frame):
    cols = [c for c in ("dataset", "original_label", "class_name", "patient_group", "isic_id", "img_id") if c in frame]
    payload = frame[cols].sort_values(cols).to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def split_fingerprint(frame):
    payload = frame[["dataset", "patient_group", "class_name"]].sort_values(
        ["dataset", "patient_group", "class_name"]).to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_temperature(lg, y):
    """Temperature scaling on the validation set so reported confidence is better calibrated."""
    t = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=50)
    def closure():
        opt.zero_grad(); l = F.cross_entropy(lg / t.clamp(min=0.05), y); l.backward(); return l
    opt.step(closure)
    return float(t.detach().clamp(min=0.05))


def hierarchy_loss(logits, batch, class_to_main, class_to_super, leaf_loss):
    """Supervise leaf labels and their induced main-class and superclass targets."""
    leaf = batch[:, 0]
    main = batch[:, 1]
    superclass = batch[:, 2]
    def aggregate(groups):
        return torch.stack([torch.logsumexp(logits[:, idx], dim=1) for idx in groups], dim=1)
    return (leaf_loss(logits, leaf)
            + F.cross_entropy(aggregate(class_to_main), main)
            + F.cross_entropy(aggregate(class_to_super), superclass)) / 3


def main():
    ap = argparse.ArgumentParser()
    config_probe = argparse.ArgumentParser(add_help=False)
    config_probe.add_argument("--config")
    config_path, _ = config_probe.parse_known_args()
    if config_path.config:
        ap.set_defaults(**json.loads(Path(config_path.config).read_text(encoding="utf-8-sig")))
    ap.add_argument("--config", default=None, help="JSON file with CLI training settings; explicit CLI flags override it")
    ap.add_argument("--data", default=None); ap.add_argument("--arch", default="efficientnet_b0", choices=ARCHS)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3, help="initial classification-head learning rate")
    ap.add_argument("--finetune-lr", type=float, default=1e-4, help="initial backbone learning rate after unfreezing")
    ap.add_argument("--freeze-epochs", type=int, default=2, help="head-only warmup epochs before backbone fine-tuning")
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--samples-per-epoch", type=int, default=None,
                    help="cap the balanced sample draw each epoch for CPU-limited training")
    ap.add_argument("--skip-image-validation", action="store_true",
                    help="skip the expensive full-image verification pass when the dataset audit has already passed")
    ap.add_argument("--loss", choices=["ce", "weighted_ce", "focal"], default="focal")
    ap.add_argument("--augmentation", action=argparse.BooleanOptionalAction, default=True,
                    help="apply random crops, flips, rotation and color jitter to training images")
    ap.add_argument("--sampler", action=argparse.BooleanOptionalAction, default=False,
                    help="oversample rare classes (use --no-sampler for class-weighted loss alone)")
    ap.add_argument("--patience", type=int, default=6); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models"); ap.add_argument("--run-name", default=None)
    ap.add_argument("--mlflow", action="store_true")
    a = ap.parse_args()
    if not a.data:
        ap.error("--data is required (supply it directly or in --config)")
    if a.freeze_epochs < 0 or a.freeze_epochs >= a.epochs:
        ap.error("--freeze-epochs must be nonnegative and smaller than --epochs")
    random.seed(a.seed); torch.manual_seed(a.seed); np.random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(4, torch.get_num_threads()))
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(a.data, validate_images=not a.skip_image_validation)
    CLASSES = dataset_module.CLASSES
    tr, va, te = split(metadata, a.seed)
    print({k: len(v) for k, v in dict(train=tr, val=va, test=te).items()}, "device:", dev)
    print("validation selection: highest val_macro_f1; early stop after", a.patience,
          "consecutive non-improving epochs; scheduler: cosine annealing")
    ttr, tev = transforms(a.size, augmentation=a.augmentation)
    nw = 0 if os.name == "nt" else 2
    loader_generator = torch.Generator().manual_seed(a.seed)
    sampler = None
    if a.sampler:
        cw = class_weights(tr["label"].values, len(CLASSES))
        sample_count = a.samples_per_epoch or len(tr)
        if sample_count < 1:
            ap.error("--samples-per-epoch must be positive")
        sampler = WeightedRandomSampler(cw[tr["label"].values], sample_count, replacement=True, generator=loader_generator)
    dl_tr = DataLoader(SkinDataset(tr, ttr), a.bs, shuffle=sampler is None, sampler=sampler,
                       num_workers=nw, generator=loader_generator)
    dl_va = DataLoader(SkinDataset(va, tev), a.bs, num_workers=nw)
    dl_te = DataLoader(SkinDataset(te, tev), a.bs, num_workers=nw)

    model, _ = build(a.arch, len(CLASSES), pretrained=True); model.to(dev)
    set_trainable(model, a.arch, train_backbone=False)
    head = classification_head(a.arch, model)
    head_params = list(head.parameters())
    head_ids = {id(parameter) for parameter in head_params}
    backbone_params = [parameter for parameter in model.parameters() if id(parameter) not in head_ids]
    # The weighted sampler already balances classes. Applying inverse-frequency
    # weights again in the loss over-corrects rare classes and can suppress NEV.
    w = None if a.sampler else torch.tensor(class_weights(tr["label"].values, len(CLASSES)), dtype=torch.float32, device=dev)
    leaf_crit = {"ce": nn.CrossEntropyLoss(), "weighted_ce": nn.CrossEntropyLoss(weight=w), "focal": Focal(w)}[a.loss]
    class_lookup = metadata.drop_duplicates("class_name").set_index("label")
    main_ids = sorted(metadata.main_class.unique())
    super_ids = sorted(metadata.superclass.unique())
    class_to_main = [torch.tensor(class_lookup.index[class_lookup.main_class == i].tolist(), device=dev) for i in main_ids]
    class_to_super = [torch.tensor(class_lookup.index[class_lookup.superclass == i].tolist(), device=dev) for i in super_ids]
    opt = torch.optim.AdamW([{"params": head_params, "lr": a.lr},
                             {"params": backbone_params, "lr": a.finetune_lr}], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.min_lr)
    if a.mlflow:
        import mlflow; mlflow.start_run(run_name=a.arch); mlflow.log_params(vars(a))

    best, bad, best_epoch, hist = -1.0, 0, 0, []
    stopped_early = False
    train_start = time.perf_counter()
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ck = out / f"{a.arch}.pt"
    for ep in range(a.epochs):
        model.train(); t0, tot, train_seen, train_correct = time.time(), 0.0, 0, 0
        fine_tuning = ep >= a.freeze_epochs
        set_trainable(model, a.arch, train_backbone=fine_tuning)
        if not fine_tuning:
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        current_lr_head, current_lr_backbone = [group["lr"] for group in opt.param_groups]
        for batch_idx, (x, targets) in enumerate(dl_tr):
            x, targets = x.to(dev), targets.to(dev)
            opt.zero_grad(); batch_logits = model(x); loss = hierarchy_loss(batch_logits, targets, class_to_main, class_to_super, leaf_crit); loss.backward(); opt.step(); tot += loss.item() * len(targets)
            train_correct += int((batch_logits.detach().argmax(1) == targets[:, 0]).sum())
            train_seen += len(targets)
            if (batch_idx + 1) % 10 == 0:
                print(f"epoch {ep + 1}: batch {batch_idx + 1}/{len(dl_tr)}", flush=True)
        train_loss = tot / max(1, train_seen)
        val_loss, lg, y = evaluate_epoch(model, dl_va, dev, class_to_main, class_to_super, leaf_crit)
        m = compute(y.numpy(), torch.softmax(lg, 1).numpy(), CLASSES)
        sched.step()
        row = {"epoch": ep + 1, "train_loss": train_loss, "val_loss": val_loss,
               "val_macro_f1": m["macro_f1"], "val_balanced_acc": m["balanced_accuracy"],
               "train_accuracy": train_correct / max(1, train_seen), "val_accuracy": m["accuracy"],
               "phase": "fine_tune" if fine_tuning else "head_only",
               "head_lr": current_lr_head, "backbone_lr": current_lr_backbone,
               "head_lr_next": opt.param_groups[0]["lr"], "backbone_lr_next": opt.param_groups[1]["lr"],
               "sec": round(time.time() - t0)}
        hist.append(row); print(row)
        if a.mlflow:
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=ep)
        if m["macro_f1"] > best:  # fixed selection rule: validation macro-F1, never test performance
            best, bad, best_epoch = m["macro_f1"], 0, ep + 1
            torch.save({"arch": a.arch, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "classes": CLASSES, "input_size": a.size, "best_epoch": best_epoch,
                        "selection_metric": "val_macro_f1", "selection_value": best}, ck)
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stopping at epoch {ep + 1}; best epoch {best_epoch} val_macro_f1={best:.4f}")
                stopped_early = True
                break
    training_duration_seconds = time.perf_counter() - train_start
    peak_gpu_memory_bytes = torch.cuda.max_memory_allocated() if dev == "cuda" else None

    state = torch.load(ck, map_location="cpu")
    if state.get("best_epoch") != best_epoch or state.get("selection_metric") != "val_macro_f1":
        raise RuntimeError("Best-checkpoint verification failed: saved checkpoint metadata does not match the selected epoch")
    print(f"verified best checkpoint: epoch {best_epoch}, val_macro_f1={state['selection_value']:.4f}; restoring it for final evaluation")
    model.load_state_dict(state["state_dict"]); model.to(dev)
    lg, y = logits_of(model, dl_va, dev); T_ = fit_temperature(lg, y)
    best_validation = compute(y.numpy(), torch.softmax(lg, 1).numpy(), CLASSES)
    state["temperature"] = T_; state["version"] = a.arch
    state["best_epoch"] = best_epoch
    state["selection_metric"] = "val_macro_f1"
    state["selection_value"] = best
    torch.save(state, ck)
    lg, y, test_inference_seconds_per_image = timed_logits_of(model, dl_te, dev)
    test_probs = torch.softmax(lg / T_, 1).numpy()
    test = compute(y.numpy(), test_probs, CLASSES)
    test_by_dataset = {}
    for dataset_name in sorted(te["dataset"].unique()):
        mask = te["dataset"].to_numpy() == dataset_name
        test_by_dataset[dataset_name] = compute(y.numpy()[mask], test_probs[mask], CLASSES)
    plot_confusion(test["confusion_matrix"], CLASSES, out / f"{a.arch}.confusion.png")
    save_curve_plots(y.numpy(), test_probs, CLASSES, out)
    with (out / "classification_report.csv").open("w", newline="", encoding="utf-8") as fh:
        report_columns = ["class", "support", "precision", "recall_sensitivity", "f1", "specificity", "auc_ovr"]
        writer = csv.DictWriter(fh, fieldnames=report_columns)
        writer.writeheader()
        for class_name, metrics in test["per_class"].items():
            writer.writerow({"class": class_name, **{key: metrics.get(key) for key in report_columns[1:]}})
    run_name = a.run_name or a.arch
    try:
        import importlib.metadata as package_meta
        software = {name: package_meta.version(name) for name in ("torch", "torchvision", "numpy", "pandas", "scikit-learn")}
    except Exception:
        software = {"python": platform.python_version(), "torch": torch.__version__}
    config = {"run_name": run_name, "settings": vars(a), "optimizer": "AdamW",
              "optimizer_weight_decay": 1e-2, "loss": a.loss,
              "hierarchy_loss": "(leaf + main-class + superclass loss) / 3",
              "training_stages": {"head_only_epochs": a.freeze_epochs,
                                  "fine_tune_epochs": a.epochs - a.freeze_epochs,
                                  "initial_head_lr": a.lr, "initial_backbone_lr": a.finetune_lr},
              "scheduler": {"name": "CosineAnnealingLR", "T_max": a.epochs, "eta_min": a.min_lr},
              "early_stopping": {"criterion": "val_macro_f1", "patience": a.patience},
              "checkpoint_selection": "highest validation macro-F1; test split is not used for selection",
              "seed": a.seed, "device": dev, "python": platform.python_version(), "software": software,
              "code_sha256": {"train.py": file_sha256(__file__),
                              "dataset.py": file_sha256(dataset_module.__file__),
                              "archs.py": file_sha256(Path(__file__).resolve().parents[2] / "backend" / "app" / "ml" / "archs.py")},
              "dataset_metadata_sha256": metadata_fingerprint(metadata),
              "split_sha256": {"train": split_fingerprint(tr), "validation": split_fingerprint(va), "test": split_fingerprint(te)},
              "split_rows": {"train": len(tr), "validation": len(va), "test": len(te)},
              "split_audit": dataset_module.SPLIT_AUDIT}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(hist[0]) if hist else ["epoch"])
        writer.writeheader(); writer.writerows(hist)
    save_history_plot(hist, out / "training_history.png")
    training = {"best_epoch": best_epoch, "epochs_ran": len(hist), "best_val_macro_f1": best,
                "best_val_loss": hist[best_epoch - 1]["val_loss"], "stopped_early": stopped_early,
                "stopping_rule": f"stop after {a.patience} consecutive epochs without validation macro-F1 improvement",
                "best_checkpoint": str(ck), "duration_seconds": training_duration_seconds,
                "peak_gpu_memory_bytes": peak_gpu_memory_bytes, "torch_cpu_threads": torch.get_num_threads(),
                "test_forward_seconds_per_image": test_inference_seconds_per_image,
                "test_forward_ms_per_image": test_inference_seconds_per_image * 1000,
                "inference_timing_scope": "model forward only; excludes decode, transforms, and transfer; one batch warmup; device synchronized"}
    meta = {"arch": a.arch, "run_name": run_name, "args": vars(a), "config": config,
            "training": training, "classes": CLASSES, "temperature": T_, "history": hist,
            "best_validation": best_validation, "test": test,
            "test_by_dataset": test_by_dataset,
            "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
            "split_counts": {
                part: {f"{dataset}/{class_name}": int(count)
                       for (dataset, class_name), count in frame.groupby(["dataset", "class_name"]).size().items()}
                for part, frame in (("train", tr), ("val", va), ("test", te))}}
    (out / f"{a.arch}.metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"TEST macro-F1 {test['macro_f1']:.3f}  balanced-acc {test['balanced_accuracy']:.3f}  MCC {test['mcc']:.3f}")
    for dataset_name, metrics in test_by_dataset.items():
        print(f"TEST {dataset_name} macro-F1 {metrics['macro_f1']:.3f}  balanced-acc {metrics['balanced_accuracy']:.3f}  MCC {metrics['mcc']:.3f}")
    if a.mlflow:
        mlflow.log_metrics({"test_macro_f1": test["macro_f1"], "test_balanced_acc": test["balanced_accuracy"]}); mlflow.end_run()


if __name__ == "__main__":
    main()
