"""
MomentDemandForecaster - MOMENT-Transformer mit derselben Schnittstelle wie DemandForecaster (LightGBM).

Das Basismodell (MOMENT-1-large, ~1,4 GB) wird je Prozess EINMAL geladen und von allen Clustern geteilt;
je Cluster wird nur der Kopf (~6 MB, volles Checkpoint oder exportierter Head) gehalten.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence, Union

import numpy as np

from mpc.profiles.moment_forecaster import SEQ_LEN, MomentForecaster


class MomentDemandForecaster:
    needs_history = True
    feature_names = None  # keine Merkmalsspalten noetig

    _shared: dict = {}  # (pretrained, device) -> MomentForecaster

    def __init__(
        self,
        head_path: Union[str, Path],
        pretrained: str = "AutonLab/MOMENT-1-large",
        device: str = "auto",
        model=None,  # nur fuer Tests (Mock)
    ):
        self.models_path = Path(head_path)
        if model is not None:
            self._fc = MomentForecaster(pretrained, device, model=model)
        else:
            key = (pretrained, device)
            if key not in MomentDemandForecaster._shared:
                MomentDemandForecaster._shared[key] = MomentForecaster(pretrained, device)
            self._fc = MomentDemandForecaster._shared[key]

        self.head_name = str(self.models_path)
        if self.head_name not in self._fc.heads:
            self._fc.add_head(self.head_name, self.models_path)

        self.H = self._fc.H
        self.seq_len = SEQ_LEN

    # --- Historie aus der Verbrauchsreihe schneiden -------------------------------------------
    def history_for(self, consumption: Union[Sequence[float], np.ndarray], iteration: int) -> np.ndarray:
        """Verbrauch der Zeilen iteration-511 ... iteration (einschliesslich)."""
        values = np.asarray(consumption, dtype=float)
        end = iteration + 1
        start = end - self.seq_len
        if start < 0:
            raise IndexError(
                f"Iteration {iteration}: es werden {self.seq_len} Stunden Historie benoetigt, "
                f"vorhanden sind nur {end}."
            )
        if end > len(values):
            raise IndexError(f"Iteration {iteration} liegt ausserhalb der Verbrauchsreihe (Laenge {len(values)}).")
        return values[start:end]

    # --- gleiche Methoden wie DemandForecaster --------------------------------------------------
    def predict_single(self, history) -> np.ndarray:
        """history: >= 512 Werte bis einschliesslich t. Rueckgabe: (H,) fuer t+1 ... t+H."""
        return self._fc.predict(history, head=self.head_name)

    def predict(self, histories) -> np.ndarray:
        """histories: Liste von Historien. Rueckgabe: (N, H)."""
        return np.stack([self.predict_single(h) for h in histories])

    def predict_signal_json(self, history, time_step: int = 60) -> str:
        profile = self.predict_single(history)
        return json.dumps([[i * time_step, float(v)] for i, v in enumerate(profile)], indent=2)
