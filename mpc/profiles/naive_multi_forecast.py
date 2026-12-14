"""
NaiveMultiDemandForecaster - saisonal-naive Prognose (gleiche Stunde am Vortag) als Ersatz fuer
MultiDemandForecaster (LightGBM). Im NMPC wird nur die Zeile ausgetauscht, die den Forecaster erzeugt:

    forecast_all = MultiDemandForecaster(consumer_data_directory, cluster_config)        # LightGBM
    forecast_all = NaiveMultiDemandForecaster(consumer_data_directory, cluster_config)   # naiv

cluster_config: dieselbe ClusterConfig wie fuer LightGBM; data_file_name wird genutzt,
models_file_name wird ignoriert (es gibt kein Modell).

Prognose fuer Zeile i (Zeitpunkt t), Horizont h = 1..24:
    y(t+h-24) = cons_lag_(24-h)   fuer h = 1..23
    y(t-24)   = cons_lag_24       fuer h = 24   (y(t) = Verbrauch [t, t+1) ist bei t noch nicht gemessen)
Damit kennt die naive Prognose genau dieselben Werte wie LightGBM (Verbrauch bis t-1) und nutzt dieselben
Zeilen.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from mpc.profiles.multi_consumer_forecast import ClusterConfig, MultiDemandForecaster

H = 24
NAIVE_COLUMNS = [f"cons_lag_{24 - h}" for h in range(1, H)] + ["cons_lag_24"]


class NaiveDemandForecaster:
    """Gleiche Schnittstelle wie DemandForecaster; erwartet eine Merkmalszeile mit NAIVE_COLUMNS."""

    H = H
    feature_names = NAIVE_COLUMNS
    models_path = None

    def predict(self, X) -> np.ndarray:
        if isinstance(X, pd.Series):
            X = X.to_frame().T
        if isinstance(X, pd.DataFrame):
            missing = [c for c in NAIVE_COLUMNS if c not in X.columns]
            if missing:
                raise KeyError(f"Spalten fehlen fuer die naive Prognose: {missing}")
            return X[NAIVE_COLUMNS].to_numpy(dtype=float)
        arr = np.asarray(X, dtype=float)  # bereits in NAIVE_COLUMNS-Reihenfolge
        return arr.reshape(1, -1) if arr.ndim == 1 else arr

    def predict_single(self, x_row) -> np.ndarray:
        return self.predict(x_row)[0]

    def predict_signal_json(self, x_row, time_step: int = 60) -> str:
        profile = self.predict_single(x_row)
        return json.dumps(
            [[i * time_step, float(v)] for i, v in enumerate(profile)], indent=2
        )


class NaiveMultiDemandForecaster(MultiDemandForecaster):
    def __init__(self, base_dir: Path, cluster_config: dict[str, ClusterConfig]):
        self.base_dir = Path(base_dir)
        self.cluster_config = cluster_config
        self.forecasters: dict[str, NaiveDemandForecaster] = {}
        self.features: dict[str, pd.DataFrame] = {}
        self.consumptions: dict[str, pd.DataFrame] = {}

        for consumer, cfg in cluster_config.items():
            feat_path = self.base_dir / "consumer_cluster_data" / cfg.data_file_name
            logger.info("[LOAD naiv] {}: Daten {}", consumer, feat_path)
            df = pd.read_csv(feat_path)
            if "date" not in df.columns or "consumption_kWh" not in df.columns:
                raise KeyError(f"'date' oder 'consumption_kWh' fehlt in {feat_path}")
            # identisch zu MultiDemandForecaster -> gleiche Zeilen, gleiche Iterationsnummern
            df["date"] = pd.to_datetime(df["date"], utc=False, format="mixed")
            df = (
                df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
            )
            missing = [c for c in NAIVE_COLUMNS if c not in df.columns]
            if missing:
                raise KeyError(f"Spalten fehlen in {feat_path}: {missing}")

            self.forecasters[consumer] = NaiveDemandForecaster()
            self.consumptions[consumer] = df[["date", "consumption_kWh"]].copy()
            self.features[consumer] = df[NAIVE_COLUMNS].copy()
