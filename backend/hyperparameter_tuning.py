"""
backend/hyperparameter_tuning.py

DermAI Module 10 – Automated Hyperparameter Tuning Engine
=========================================================
Lightweight, resource-conscious automated hyperparameter tuning coordinator
designed for clinical dermatology deep learning (PAD-UFES-20 dataset).

Reuses existing core DermAI infrastructure:
- train_pipeline() from backend/train_model.py
- Windows physical kernel RAM monitoring via get_available_ram_gb()
- LowMemoryError and atomic checkpoint/history serialization
- Model factory, loss definitions, and augmentation pipelines
- Strictly enforces evaluate_test=False to guarantee zero test-set leakage

Supported Capabilities:
1. Cartesian grid-based candidate configuration generation.
2. Reproducible randomized sampling with deterministic seed.
3. Candidate configuration validation against bounded parameter spaces.
4. Strictly sequential trial execution with inter-trial garbage collection.
5. In-flight and pre-trial physical RAM monitoring (safety stop threshold: 2.0 GB).
6. Validation Macro F1-based candidate ranking and leaderboards.
7. Structured RFC 8259 JSON results and Markdown summary tables.
8. Clear trial lifecycle statuses: 'completed', 'skipped', 'failed', 'stopped_low_ram'.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import argparse
import copy
import gc
import itertools
import json
import os
import random
import sys
import time

from train_model import (
    LowMemoryError,
    OUTPUT_DIR,
    PROJECT_DIR,
    get_available_ram_gb,
    save_history_atomic,
    train_pipeline,
)
from model_factory import (
    SUPPORTED_ARCHITECTURES,
    normalize_arch_name,
)
from losses import SUPPORTED_LOSS_TYPES
from augmentations import SUPPORTED_AUG_MODES


# -----------------------------------------------------------------------------
# 1. Default Bounded Search Space & Constants
# -----------------------------------------------------------------------------

PHASE10_DIR = PROJECT_DIR / "backend" / "experiments" / "phase10"

DEFAULT_TUNING_SPACE: Dict[str, List[Any]] = {
    "lr": [0.0001, 0.0005, 0.001],
    "batch_size": [16, 32],
    "loss_type": ["weighted_cross_entropy", "focal_loss"],
    "focal_gamma": [1.5, 2.0],
    "focal_alpha": ["class_weights", "none"],
    "aug_mode": ["standard", "advanced"],
}


# -----------------------------------------------------------------------------
# 2. Configuration Generation & Validation
# -----------------------------------------------------------------------------

def validate_candidate_config(config: Dict[str, Any]) -> None:
    """
    Validate that a hyperparameter configuration adheres to strict parameter bounds.
    Raises ValueError or TypeError if an invalid value is supplied.
    """
    if not isinstance(config, dict):
        raise TypeError(f"Config must be a dictionary, got {type(config)}.")

    # Learning rate validation
    if "lr" in config:
        lr = config["lr"]
        if not isinstance(lr, (int, float)) or lr <= 0 or lr > 1.0:
            raise ValueError(f"Invalid learning rate: {lr}. Must be in range (0.0, 1.0].")

    # Batch size validation
    if "batch_size" in config:
        bs = config["batch_size"]
        if not isinstance(bs, int) or bs <= 0 or (bs & (bs - 1) != 0 and bs not in [12, 20, 24]):
            raise ValueError(f"Invalid batch size: {bs}. Must be a positive integer.")

    # Loss function validation
    if "loss_type" in config:
        loss = config["loss_type"]
        if loss not in SUPPORTED_LOSS_TYPES:
            raise ValueError(
                f"Unsupported loss_type: '{loss}'. Choices: {list(SUPPORTED_LOSS_TYPES)}."
            )

    # Focal loss gamma validation
    if "focal_gamma" in config and config["focal_gamma"] is not None:
        gamma = config["focal_gamma"]
        if not isinstance(gamma, (int, float)) or gamma < 0.0:
            raise ValueError(f"Invalid focal_gamma: {gamma}. Must be >= 0.0.")

    # Augmentation mode validation
    if "aug_mode" in config:
        mode = config["aug_mode"]
        if mode not in SUPPORTED_AUG_MODES:
            raise ValueError(
                f"Unsupported aug_mode: '{mode}'. Choices: {list(SUPPORTED_AUG_MODES)}."
            )

    # Epochs validation
    if "epochs" in config:
        ep = config["epochs"]
        if not isinstance(ep, int) or ep <= 0:
            raise ValueError(f"Invalid epochs: {ep}. Must be positive integer.")


def generate_candidate_grid(search_space: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """
    Generate Cartesian product grid of hyperparameter candidates from a search space dictionary.
    Prunes redundant focal loss combinations when loss_type is weighted_cross_entropy.
    """
    if not search_space:
        return []

    # Sort keys for deterministic parameter ordering
    keys = sorted(search_space.keys())
    value_lists = [search_space[k] for k in keys]

    raw_grid = [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]
    pruned_grid: List[Dict[str, Any]] = []
    seen_signatures = set()

    for candidate in raw_grid:
        cfg = copy.deepcopy(candidate)

        # Prune non-focal loss redundancies
        if cfg.get("loss_type") == "weighted_cross_entropy":
            cfg["focal_gamma"] = None
            cfg["focal_alpha"] = None

        # Build deduplication signature
        sig = tuple((k, str(cfg[k])) for k in sorted(cfg.keys()))
        if sig not in seen_signatures:
            seen_signatures.add(sig)
            validate_candidate_config(cfg)
            pruned_grid.append(cfg)

    return pruned_grid


def sample_candidates(
    candidates: List[Dict[str, Any]],
    max_trials: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Deterministically sample up to max_trials from candidate list using a fixed random seed.
    """
    if max_trials <= 0:
        return []
    if len(candidates) <= max_trials:
        return list(candidates)

    rng = random.Random(seed)
    sampled = list(candidates)
    rng.shuffle(sampled)
    return sampled[:max_trials]


# -----------------------------------------------------------------------------
# 3. Hyperparameter Tuning Coordinator
# -----------------------------------------------------------------------------

class HyperparameterTuner:
    """
    Resource-conscious sequential hyperparameter tuner for DermAI transfer learning.
    """

    def __init__(
        self,
        arch: str = "resnet18",
        epochs_per_trial: int = 5,
        search_space: Optional[Dict[str, List[Any]]] = None,
        search_mode: str = "grid",
        max_trials: int = 6,
        seed: int = 42,
        output_dir: Optional[Union[str, Path]] = None,
        min_safe_ram_gb: float = 2.0,
        early_stopping_patience: Optional[int] = 2,
        lr_scheduler_type: Optional[str] = "plateau",
    ):
        self.arch = normalize_arch_name(arch)
        self.epochs_per_trial = int(epochs_per_trial)
        self.search_space = search_space or DEFAULT_TUNING_SPACE
        self.search_mode = str(search_mode).lower().strip()
        self.max_trials = int(max_trials)
        self.seed = int(seed)
        self.output_dir = Path(output_dir) if output_dir else PHASE10_DIR
        self.min_safe_ram_gb = float(min_safe_ram_gb)
        self.early_stopping_patience = early_stopping_patience
        self.lr_scheduler_type = lr_scheduler_type

        if self.search_mode not in ("grid", "random"):
            raise ValueError(
                f"Unsupported search_mode: '{self.search_mode}'. Must be 'grid' or 'random'."
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_trials(self) -> List[Dict[str, Any]]:
        """
        Generate candidate hyperparameter configurations according to search_mode.
        """
        all_candidates = generate_candidate_grid(self.search_space)
        if self.search_mode == "random":
            return sample_candidates(all_candidates, max_trials=self.max_trials, seed=self.seed)
        return all_candidates[: self.max_trials]

    def run_trial(self, trial_id: int, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a single hyperparameter tuning trial strictly sequentially with safety checks.
        """
        trial_dir = self.output_dir / f"trial_{trial_id:03d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        model_name = f"model_trial_{trial_id:03d}.pth"
        history_name = f"history_trial_{trial_id:03d}.json"
        model_path = trial_dir / model_name
        history_path = trial_dir / history_name

        trial_record: Dict[str, Any] = {
            "trial_id": trial_id,
            "architecture": self.arch,
            "config": copy.deepcopy(config),
            "status": "in_progress",
            "best_val_macro_f1": None,
            "best_epoch": None,
            "duration_seconds": 0.0,
            "checkpoint_path": str(model_path.resolve()),
            "history_path": str(history_path.resolve()),
            "error_message": None,
        }

        # Pre-trial Physical RAM verification
        current_ram = get_available_ram_gb()
        if current_ram < self.min_safe_ram_gb:
            trial_record["status"] = "stopped_low_ram"
            trial_record["error_message"] = (
                f"Aborted before trial start: physical RAM ({current_ram:.2f} GB) "
                f"is below safety threshold ({self.min_safe_ram_gb:.2f} GB)."
            )
            print(f"  [TRIAL {trial_id:03d} SAFETY STOP] {trial_record['error_message']}")
            return trial_record

        # Checkpoint collision protection
        if model_path.exists():
            trial_record["status"] = "skipped"
            trial_record["error_message"] = f"Checkpoint already exists: {model_path.name}"
            print(f"  [TRIAL {trial_id:03d} SKIPPED] {trial_record['error_message']}")
            return trial_record

        start_time = time.time()
        print(f"\n========================================================")
        print(f"  STARTING TRIAL {trial_id:03d} | Arch: {self.arch}")
        print(f"  Config: {config}")
        print(f"  Available RAM: {current_ram:.2f} GB (Threshold: {self.min_safe_ram_gb:.2f} GB)")
        print(f"========================================================")

        try:
            # Extract candidate parameters with safe defaults
            lr = float(config.get("lr", 0.0005))
            batch_size = int(config.get("batch_size", 16))
            loss_type = str(config.get("loss_type", "weighted_cross_entropy"))
            focal_gamma = float(config["focal_gamma"]) if config.get("focal_gamma") is not None else 2.0
            focal_alpha = config.get("focal_alpha", "class_weights")
            aug_mode = str(config.get("aug_mode", "standard"))
            use_affine = bool(config.get("use_affine", False))
            use_erasing = bool(config.get("use_erasing", False))
            mixup_prob = float(config.get("mixup_prob", 0.0))
            cutmix_prob = float(config.get("cutmix_prob", 0.0))

            train_pipeline(
                arch=self.arch,
                epochs=self.epochs_per_trial,
                batch_size=batch_size,
                lr=lr,
                output_model_name=model_name,
                output_history_name=history_name,
                unfreeze_layer4=True,
                loss_type=loss_type,
                focal_gamma=focal_gamma,
                focal_alpha=focal_alpha,
                aug_mode=aug_mode,
                use_affine=use_affine,
                use_erasing=use_erasing,
                mixup_prob=mixup_prob,
                cutmix_prob=cutmix_prob,
                output_dir=trial_dir,
                evaluate_test=False,  # Strict Zero Test-Set Ingestion
                early_stopping_patience=self.early_stopping_patience,
                lr_scheduler_type=self.lr_scheduler_type,
                allow_overwrite=False,
                min_safe_ram_gb=self.min_safe_ram_gb,
                check_ram_per_batch=True,
            )

            # Ingest trial history metrics
            if history_path.exists():
                with open(history_path, "r", encoding="utf-8") as f:
                    history_payload = json.load(f)

                cfg_meta = history_payload.get("config", {})
                trial_record["best_val_macro_f1"] = cfg_meta.get("best_val_macro_f1")
                trial_record["best_epoch"] = cfg_meta.get("best_epoch")
                trial_record["status"] = "completed"
            else:
                trial_record["status"] = "failed"
                trial_record["error_message"] = "History JSON not found after trial execution."

        except LowMemoryError as lme:
            trial_record["status"] = "stopped_low_ram"
            trial_record["error_message"] = str(lme)
            print(f"  [TRIAL {trial_id:03d} LOW RAM STOP] {lme}")
        except Exception as e:
            trial_record["status"] = "failed"
            trial_record["error_message"] = f"{type(e).__name__}: {str(e)}"
            print(f"  [TRIAL {trial_id:03d} FAILED] {trial_record['error_message']}")
        finally:
            trial_record["duration_seconds"] = round(time.time() - start_time, 2)
            # Release PyTorch and CPU memory
            gc.collect()

        return trial_record

    def run_tuning(self) -> Dict[str, Any]:
        """
        Execute the full automated hyperparameter sweep sequentially.
        """
        start_time = time.time()
        trials_to_run = self.generate_trials()

        print(f"\n========================================================")
        print(f" DermAI Hyperparameter Tuning Coordinator Initiated")
        print(f" Target Architecture : {self.arch}")
        print(f" Search Mode         : {self.search_mode}")
        print(f" Total Trials Planned: {len(trials_to_run)}")
        print(f" Epochs Per Trial    : {self.epochs_per_trial}")
        print(f" Output Directory    : {self.output_dir}")
        print(f"========================================================\n")

        trial_records: List[Dict[str, Any]] = []

        for idx, config in enumerate(trials_to_run, start=1):
            record = self.run_trial(trial_id=idx, config=config)
            trial_records.append(record)

            # Check if execution should abort due to system memory starvation
            if record["status"] == "stopped_low_ram":
                print("\n[Tuning Loop Aborted]: Available physical RAM critically low. Halting remaining trials.")
                break

        ranked_trials = self.rank_results(trial_records)
        total_duration = round(time.time() - start_time, 2)

        summary: Dict[str, Any] = {
            "tuning_metadata": {
                "architecture": self.arch,
                "search_mode": self.search_mode,
                "total_trials_planned": len(trials_to_run),
                "trials_executed": len(trial_records),
                "completed_trials": sum(1 for r in trial_records if r["status"] == "completed"),
                "stopped_low_ram_trials": sum(1 for r in trial_records if r["status"] == "stopped_low_ram"),
                "failed_trials": sum(1 for r in trial_records if r["status"] == "failed"),
                "skipped_trials": sum(1 for r in trial_records if r["status"] == "skipped"),
                "epochs_per_trial": self.epochs_per_trial,
                "early_stopping_patience": self.early_stopping_patience,
                "lr_scheduler_type": self.lr_scheduler_type,
                "total_duration_seconds": total_duration,
                "seed": self.seed,
            },
            "best_trial": ranked_trials[0] if ranked_trials else None,
            "trials": trial_records,
            "leaderboard": ranked_trials,
        }

        self.save_tuning_summary(summary)
        return summary

    def rank_results(self, trial_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rank completed trials in descending order of validation Macro F1 score.
        Non-completed trials are placed at the bottom.
        """
        def _sort_key(record: Dict[str, Any]) -> Tuple[int, float]:
            if record.get("status") == "completed" and record.get("best_val_macro_f1") is not None:
                return (1, float(record["best_val_macro_f1"]))
            return (0, -1.0)

        return sorted(trial_records, key=_sort_key, reverse=True)

    def save_tuning_summary(self, results: Dict[str, Any]) -> None:
        """
        Atomically write tuning results JSON and generate Markdown leaderboard.
        """
        json_path = self.output_dir / "tuning_results.json"
        save_history_atomic(json_path, results)

        md_path = self.output_dir / "tuning_leaderboard.md"
        md_content = self.format_leaderboard(results["leaderboard"])
        temp_md = md_path.with_suffix(".md.tmp")
        try:
            with open(temp_md, "w", encoding="utf-8") as f:
                f.write(md_content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_md, md_path)
        except Exception:
            if temp_md.exists():
                try:
                    temp_md.unlink()
                except OSError:
                    pass

        print(f"\nTuning summary saved to: {json_path}")
        print(f"Leaderboard saved to:      {md_path}")

    def format_leaderboard(self, ranked_trials: List[Dict[str, Any]]) -> str:
        """
        Format tuning results into a clean GitHub Flavored Markdown leaderboard table.
        """
        lines: List[str] = [
            f"# DermAI Hyperparameter Tuning Leaderboard – {self.arch.upper()}",
            "",
            "> **Dataset Note**: Optimization conducted strictly against validation partition (`val.csv`).",
            "> Held-out test set (`test.csv`) was sealed and never accessed (`evaluate_test=False`).",
            "",
            "| Rank | Trial ID | Status | Val Macro F1 | Best Epoch | LR | Batch Size | Loss Function | Aug Mode | Duration |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for rank, trial in enumerate(ranked_trials, start=1):
            t_id = trial.get("trial_id", 0)
            status = trial.get("status", "unknown")
            f1 = trial.get("best_val_macro_f1")
            f1_str = f"**{f1:.4f}**" if f1 is not None else "N/A"
            best_ep = trial.get("best_epoch", "N/A")
            duration = f"{trial.get('duration_seconds', 0.0):.1f}s"

            cfg = trial.get("config", {})
            lr = cfg.get("lr", "N/A")
            bs = cfg.get("batch_size", "N/A")
            loss = cfg.get("loss_type", "N/A")
            aug = cfg.get("aug_mode", "standard")

            lines.append(
                f"| {rank} | Trial {t_id:03d} | `{status}` | {f1_str} | {best_ep} | {lr} | {bs} | {loss} | {aug} | {duration} |"
            )

        lines.append("")
        lines.append("*Experimental AI prediction prototype. Not a medical diagnosis.*")
        return "\n".join(lines)


# -----------------------------------------------------------------------------
# 4. Command Line Interface
# -----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="DermAI Automated Hyperparameter Tuning Engine (Module 10)"
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="resnet18",
        choices=list(SUPPORTED_ARCHITECTURES),
        help=f"Target architecture for tuning (default: resnet18; choices: {list(SUPPORTED_ARCHITECTURES)})",
    )
    parser.add_argument(
        "--epochs-per-trial",
        type=int,
        default=5,
        help="Training epochs allocated per tuning trial (default: 5)",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=6,
        help="Maximum candidate configurations to evaluate (default: 6)",
    )
    parser.add_argument(
        "--search-mode",
        type=str,
        default="grid",
        choices=["grid", "random"],
        help="Search strategy: 'grid' (ordered grid) or 'random' (reproducible sampling; default: grid)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for candidate sampling (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to store tuning trial artifacts (default: backend/experiments/phase10)",
    )
    parser.add_argument(
        "--min-safe-ram-gb",
        type=float,
        default=2.0,
        help="Minimum physical RAM in GB required to execute a trial (default: 2.0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect candidate configurations without instantiating models or running training.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    tuner = HyperparameterTuner(
        arch=args.arch,
        epochs_per_trial=args.epochs_per_trial,
        search_mode=args.search_mode,
        max_trials=args.max_trials,
        seed=args.seed,
        output_dir=args.output_dir,
        min_safe_ram_gb=args.min_safe_ram_gb,
    )

    if args.dry_run:
        candidates = tuner.generate_trials()
        print(f"\n[DRY RUN]: Generated {len(candidates)} candidate configurations for {args.arch}:")
        for i, c in enumerate(candidates, start=1):
            print(f"  Trial {i:03d}: {c}")
        print("\nDry run completed successfully. No training was executed.")
        return

    tuner.run_tuning()


if __name__ == "__main__":
    main()

