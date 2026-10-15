"""Model loading and prediction. Falls back to a clearly flagged simulated model when torch or weights are missing."""
import hashlib
import json

import numpy as np

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
NAMES = {"ACK": "Actinic keratosis", "BCC": "Basal cell carcinoma", "MEL": "Melanoma", "NEV": "Nevus (mole)",
         "SCC": "Squamous cell carcinoma (incl. Bowen's disease)", "SEK": "Seborrheic keratosis"}
CANCER = {"BCC", "SCC", "MEL"}  # the dataset's own skin-cancer grouping; no invented clinical thresholds


class Predictor:
    def __init__(self):
        self.model = self.target = None
        self.version, self.arch, self.demo, self.T = "demo-v0", "simulated", True, 1.0

    def load(self, path, version=None):
        try:
            import torch
            from ..ml.archs import build
        except ImportError:
            return self.reset_demo()
        ck = torch.load(path, map_location="cpu")
        net, target = build(ck["arch"], len(CLASSES), pretrained=False)
        net.load_state_dict(ck["state_dict"])
        self.model, self.target = net.eval(), target
        self.arch, self.T = ck["arch"], float(ck.get("temperature", 1.0))
        self.version, self.demo = version or ck.get("version", ck["arch"]), False

    def reset_demo(self):
        self.model = self.target = None
        self.version, self.arch, self.demo, self.T = "demo-v0", "simulated", True, 1.0

    def predict(self, arr: np.ndarray) -> list[float]:
        if self.model is None:  # deterministic pseudo-probabilities from the pixels
            seed = int(hashlib.sha256(arr.tobytes()).hexdigest()[:8], 16)
            z = np.random.default_rng(seed).normal(size=len(CLASSES)) * 1.4
            e = np.exp(z - z.max())
            return (e / e.sum()).tolist()
        import torch
        with torch.no_grad():
            lg = self.model(torch.from_numpy(arr)[None]) / self.T
            return torch.softmax(lg, 1)[0].tolist()


predictor = Predictor()


def risk_category(cls: str, conf: float, low: float) -> str:
    if cls in CANCER or conf < low:
        return "Requires Clinical Review"
    return "Not flagged by dataset grouping"


def meta_of(path):
    try:
        return json.loads(open(str(path).replace(".pt", ".metrics.json")).read())
    except OSError:
        return {}
