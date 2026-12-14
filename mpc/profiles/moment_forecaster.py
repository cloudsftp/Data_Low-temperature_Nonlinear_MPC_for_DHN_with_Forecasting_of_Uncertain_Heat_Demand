"""
moment_forecaster.py
====================

24-h-Prognose mit feingetunten MOMENT-Modellen für die NMPC-Schleife.
Historie (>= 512 Stunden Verbrauch bis einschließlich Prognoseursprung t) rein -> 24 Werte (t+1 ... t+24) raus.

Aufbau:
- Das Basismodell MOMENT-1-large (~1,4 GB) wird EINMAL geladen.
- Pro Cluster wird nur der trainierte Head gehalten (~6 MB) und vor der Vorhersage eingesetzt.

Beispiel:
    fc = MomentForecaster()                                   # Basismodell laden
    fc.add_head("C1", "data/best_model_aggregated_SFH_alt_5_features.pth")
    y_hat = fc.predict(history, head="C1")                    # (24,)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

SEQ_LEN = 512
HORIZON = 24
MODEL_KWARGS = {
    "task_name": "forecasting",
    "forecast_horizon": HORIZON,
    "head_dropout": 0.1,
    "weight_decay": 0,
    "freeze_encoder": True,
    "freeze_embedder": True,
    "freeze_head": False,
}


def load_head_state(path: str | Path) -> dict[str, torch.Tensor]:
    """Liest nur die Head-Gewichte aus einem vollen Checkpoint oder einem exportierten Head."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # eigene, vertrauenswürdige Datei
        state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "head_state_dict" in state:
        state = state["head_state_dict"]
    head = {k: v.clone() for k, v in state.items() if k.startswith("head.")}
    if not head:
        raise KeyError(f"Keine 'head.*'-Gewichte in {path}")
    return head


class MomentForecaster:
    H = HORIZON
    seq_len = SEQ_LEN

    def __init__(self, pretrained: str = "AutonLab/MOMENT-1-large", device: str = "auto", model=None):
        """`model` nur für Tests sonst wird MOMENT von Hugging Face bzw. aus dem Cache geladen."""
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if model is None:
            from momentfm import MOMENTPipeline

            model = MOMENTPipeline.from_pretrained(pretrained, model_kwargs=MODEL_KWARGS)
            model.init()
        self.model = model.to(self.device).eval()
        self.heads: dict[str, dict[str, torch.Tensor]] = {}
        self._active: str | None = None

    def add_head(self, name: str, path: str | Path) -> None:
        head = load_head_state(path)
        expected = {k for k in self.model.state_dict() if k.startswith("head.")}
        if set(head) != expected:
            raise KeyError(f"Head '{name}' passt nicht zum Modell: {sorted(set(head) ^ expected)[:5]}")
        self.heads[name] = head

    def _activate(self, name: str) -> None:
        if name not in self.heads:
            raise KeyError(f"Unbekannter Head '{name}'. Geladen: {list(self.heads)}")
        if self._active != name:
            self.model.load_state_dict(self.heads[name], strict=False)
            self._active = name

    @staticmethod
    def _window(history) -> tuple[np.ndarray, float]:
        x = np.asarray(history, dtype=np.float64).ravel()
        if len(x) < SEQ_LEN:
            raise ValueError(f"Historie zu kurz: {len(x)} < {SEQ_LEN} Stunden")
        x = x[-SEQ_LEN:]
        if not np.isfinite(x).all():
            raise ValueError("Historie enthält NaN/inf")
        scale = float(np.mean(np.abs(x)))
        if scale <= 0:
            raise ValueError("Historie ist durchgehend 0")
        return x / scale, scale

    @torch.no_grad()
    def predict(self, history, head: str) -> np.ndarray:
        """history: 1D, >= 512 Werte bis einschließlich t. Rückgabe: (24,) für t+1 ... t+24."""
        self._activate(head)
        x, scale = self._window(history)
        x_t = torch.from_numpy(x[None, None, :]).float().to(self.device)            # (1, 1, 512)
        mask = torch.from_numpy(np.ones((1, SEQ_LEN))).to(self.device)              # wie im Training
        out = self.model(x_enc=x_t, input_mask=mask).forecast[0, 0, :]
        return out.float().cpu().numpy().astype(np.float64) * scale
