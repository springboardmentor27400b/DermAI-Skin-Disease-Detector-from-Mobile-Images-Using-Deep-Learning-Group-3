"""Load an optional checkpoint and produce model-backed probabilities only."""
import json
from pathlib import Path

import numpy as np
from .lesion_info import LESIONS, all_lesion_info, get_lesion_info

CLASSES = sorted(LESIONS)
NAMES = {c: row[0] for c, row in LESIONS.items()}
CANCER = {"BCC", "MEL", "SCC"}


class Predictor:
    def __init__(self):
        self.model = self.target = None
        self.explanation_members = []
        self.version, self.arch, self.demo, self.T = "demo-v0", "simulated", True, 1.0
        self.confidence_calibrated, self.confidence_calibration = False, None
        self.input_size = 224
        self.input_mode = "full_frame"
        self.classes = list(CLASSES)
        self.load_error = None

    def load(self, path, version=None):
        try:
            import torch
            from ..ml.archs import build
            checkpoint_path = Path(path).resolve()
            if checkpoint_path.name.endswith(".ensemble.json"):
                ck = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                self._load_ensemble(ck, checkpoint_path, torch, build)
                self.version = version or ck.get("version", checkpoint_path.stem)
                self.arch, self.demo, self.load_error = "soft_voting_ensemble", False, None
                return
            ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            classes = list(ck.get("classes", []))
            if classes != CLASSES:
                raise ValueError("Checkpoint class vocabulary/order does not match PAD-UFES-20")
            net, target = build(ck["arch"], len(classes), pretrained=False)
            net.load_state_dict(ck["state_dict"])
            self.model, self.target = net.eval(), target
            self.arch, self.T = ck["arch"], float(ck.get("temperature", 1.0))
            self.explanation_members = [(self.model, target, 1.0, self.T)]
            self.confidence_calibration = ck.get("confidence_calibration")
            self.confidence_calibrated = bool(self.confidence_calibration)
            self.classes = classes
            self.input_size = int(ck.get("input_size", ck.get("size", 224)))
            self.input_mode = str(ck.get("input_mode", "full_frame"))
            if self.input_mode not in {"full_frame", "roi"}:
                raise ValueError("Checkpoint input_mode must be 'full_frame' or 'roi'")
            self.version, self.demo = version or ck.get("version", ck["arch"]), False
            self.load_error = None
        except Exception as exc:
            self.reset_demo()
            self.load_error = f"{type(exc).__name__}: {exc}"

    def _load_ensemble(self, config, config_path, torch, build):
        if config.get("type") != "soft_voting_ensemble":
            raise ValueError("Unknown ensemble configuration type")
        classes = list(config.get("classes", []))
        if classes != CLASSES:
            raise ValueError("Ensemble class vocabulary is invalid")
        cohort = config.get("config") or {}
        dataset_hash, split_hash = cohort.get("dataset_metadata_sha256"), cohort.get("split_sha256")
        if not dataset_hash or not split_hash:
            raise ValueError("Ensemble dataset and split fingerprints are required")
        specs = config.get("members") or []
        if len(specs) < 2:
            raise ValueError("An ensemble needs at least two checkpoint members")
        root = config_path.parent.resolve()
        nets, targets, weights, temperatures, sizes = [], [], [], [], set()
        input_mode = str(config.get("input_mode", "full_frame"))
        if input_mode not in {"full_frame", "roi"}:
            raise ValueError("Ensemble input_mode must be 'full_frame' or 'roi'")
        for spec in specs:
            relative_path = Path(str(spec.get("path", "")))
            if relative_path.is_absolute() or relative_path.name != str(relative_path):
                raise ValueError("Ensemble member paths must be filenames in the model directory")
            member_path = (root / relative_path).resolve()
            if member_path.parent != root or not member_path.is_file():
                raise FileNotFoundError(f"Ensemble checkpoint not found: {relative_path}")
            metrics_path = member_path.with_suffix(".metrics.json")
            if not metrics_path.is_file():
                raise FileNotFoundError(f"Ensemble member metrics not found: {metrics_path.name}")
            member_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            member_cohort = member_metrics.get("config") or {}
            if (member_cohort.get("dataset_metadata_sha256") != dataset_hash
                    or member_cohort.get("split_sha256") != split_hash
                    or list(member_metrics.get("classes", [])) != classes):
                raise ValueError("Ensemble checkpoints must share the configured dataset, split, and labels")
            member = torch.load(member_path, map_location="cpu", weights_only=True)
            member_classes = list(member.get("classes", CLASSES))
            if member_classes != classes:
                raise ValueError("Ensemble checkpoints must use the same class order")
            member_input_mode = str(member.get("input_mode", "full_frame"))
            if member_input_mode != input_mode:
                raise ValueError("Ensemble members must use the configured input mode")
            model, target = build(member["arch"], len(classes), pretrained=False)
            model.load_state_dict(member["state_dict"])
            nets.append(model.eval())
            targets.append(target)
            weights.append(float(spec.get("weight", 0.0)))
            # An ensemble's validation-fitted calibration lives in its member
            # specification; old single-model checkpoints remain compatible.
            temperatures.append(float(spec.get("temperature", member.get("temperature", 1.0))))
            sizes.add(int(member.get("input_size", member.get("size", 224))))
        if any(not torch.isfinite(torch.tensor(value)) or value <= 0 for value in weights):
            raise ValueError("Ensemble weights must be finite and positive")
        if any(not torch.isfinite(torch.tensor(value)) or value <= 0 for value in temperatures):
            raise ValueError("Ensemble temperatures must be finite and positive")
        expected_size = int(config.get("input_size", 224))
        if sizes != {expected_size}:
            raise ValueError("Ensemble members must use the configured shared input size")
        weight_sum = sum(weights)
        weights = [weight / weight_sum for weight in weights]
        self.explanation_members = list(zip(nets, targets, weights, temperatures))

        class SoftVotingModel(torch.nn.Module):
            def __init__(self, member_models, member_weights, member_temperatures):
                super().__init__()
                self.members = torch.nn.ModuleList(member_models)
                self.member_weights = member_weights
                self.member_temperatures = member_temperatures

            def forward(self, image):
                average = None
                for model, weight, temperature in zip(
                    self.members, self.member_weights, self.member_temperatures
                ):
                    probabilities = torch.softmax(model(image) / temperature, dim=1)
                    average = probabilities * weight if average is None else average + probabilities * weight
                # Predictor.predict applies softmax to logits; log probabilities
                # preserve the equal-weight soft-voting result exactly.
                return torch.log(average.clamp_min(1e-8))

        self.model = SoftVotingModel(nets, weights, temperatures).eval()
        self.target, self.classes = None, classes
        self.input_size = expected_size
        self.input_mode = input_mode
        self.T = float(config.get("confidence_temperature", 1.0))
        if not torch.isfinite(torch.tensor(self.T)) or self.T <= 0:
            raise ValueError("Ensemble confidence temperature must be finite and positive")
        calibration = config.get("confidence_calibration") or {}
        method = calibration.get("method")
        self.confidence_calibration = calibration if method and method != "none" else None
        self.confidence_calibrated = self.confidence_calibration is not None

    def reset_demo(self):
        self.model = self.target = None
        self.explanation_members = []
        self.version, self.arch, self.demo, self.T = "demo-v0", "simulated", True, 1.0
        self.confidence_calibrated, self.confidence_calibration = False, None
        self.input_size = 224
        self.input_mode = "full_frame"
        self.classes = list(CLASSES)
        self.load_error = None

    def predict(self, arr: np.ndarray) -> list[float]:
        if self.model is None:
            raise RuntimeError("No trained checkpoint is loaded; prediction is unavailable")
        import torch
        with torch.no_grad():
            lg = self.model(torch.from_numpy(arr)[None]) / self.T
            if lg.ndim != 2 or lg.shape[1] != len(self.classes):
                raise RuntimeError("Loaded model output does not match its class vocabulary")
            return torch.softmax(lg, 1)[0].tolist()


predictor = Predictor()


def risk_category(cls: str) -> str | None:
    """Return only the PAD-UFES-20 label-group review flag.

    Raw model confidence is not a validated clinical risk threshold and is
    surfaced separately as a low-confidence notification.
    """
    if cls in CANCER:
        return "Requires Clinical Review"
    return None


def meta_of(path):
    try:
        return json.loads(open(str(path).replace(".pt", ".metrics.json")).read())
    except OSError:
        return {}
