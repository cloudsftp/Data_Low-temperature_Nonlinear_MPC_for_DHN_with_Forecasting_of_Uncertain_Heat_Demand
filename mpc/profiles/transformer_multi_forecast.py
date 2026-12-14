"""
TransformerMultiDemandForecaster - MOMENT-Transformer als Ersatz fuer MultiDemandForecaster (LightGBM).

Keine Aenderung an bestehendem Code noetig: die Klasse erbt von MultiDemandForecaster und hat dieselbe
Schnittstelle (get_demands_for_hour, get_previous_real_data, get_future_real_data, forecasters, features,
consumptions). In der NMPC wird nur die Zeile ausgetauscht, die den Forecaster erzeugt:

    # vorher
    forecast_all = MultiDemandForecaster(consumer_data_directory, cluster_config)
    # Transformer
    forecast_all = TransformerMultiDemandForecaster(consumer_data_directory, cluster_config_transformer)

cluster_config_transformer nutzt dieselbe ClusterConfig:
    data_file_name   = dieselbe ..._features+lags.csv wie bisher (daraus wird nur der Verbrauch gelesen)
    models_file_name = MOMENT-Checkpoint (best_model_*.pth) oder exportierter Head (head_*.pth) in <base_dir>/models

Ausrichtung wie LightGBM: get_demands_for_hour(i) liefert 24 Werte fuer die Zeilen i+1 ... i+24.
Historie = Verbrauch der Zeilen i-511 ... i (einschliesslich i; LightGBM kennt nur bis i-1).
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger

from mpc.profiles.moment_demand_forecaster import MomentDemandForecaster
from mpc.profiles.multi_consumer_forecast import (
    ClusterConfig,
    HistoricalDemandData,
    MultiDemandForecaster,
)


class TransformerMultiDemandForecaster(MultiDemandForecaster):
    def __init__(self, base_dir: Path, cluster_config: dict[str, ClusterConfig], **moment_kwargs):
        HistoricalDemandData.__init__(self, Path(base_dir), cluster_config)
        self.forecasters: dict[str, MomentDemandForecaster] = {}

        for consumer, cfg in cluster_config.items():
            model_path = self.base_dir / "models" / cfg.models_file_name
            data_path = self.base_dir / "consumer_cluster_data" / cfg.data_file_name
            logger.info("[LOAD transformer] {}: Modell {} | Daten {}", consumer, model_path, data_path)

            self.forecasters[consumer] = MomentDemandForecaster(model_path, **moment_kwargs)

            self.features[consumer] = self.consumptions[consumer].copy()  # nur fuer Laengen-Pruefungen

    def get_demands_for_hour(self, iteration: int) -> dict[str, list[float]]:
        demands: dict[str, list[float]] = {}
        for consumer, forecaster in self.forecasters.items():
            history = forecaster.history_for(self.consumptions[consumer]["consumption_kWh"].to_numpy(), iteration)
            demands[consumer] = forecaster.predict_single(history).tolist()
        return demands

    # plot_multi_shift_forecasts_multi ruft diesen Namen auf
    def get_demands_for_iteration(self, iteration: int) -> dict[str, list[float]]:
        return self.get_demands_for_hour(iteration)
