from enum import Enum
from pathlib import Path

from loguru import logger

from mpc.config import (
    aroma,
    aroma_size10,
    aroma_size20,
    aroma_transformer,
    aroma_transformer_size10,
    aroma_transformer_size20,
    aroma_naive,
    aroma_naive_size10,
    aroma_naive_size20,
    random100,
)
from mpc.config.classes import Config, NaiveConfig, TransformerConfig
from mpc.demand import (
    DemandProvider,
    DemandProviderI,
    HistoricalDemandProvider,
    NaiveDemandProvider,
    TransformerDemandProvider,
)

CONSUMER_DATA_DIRECOTRY: Path = Path("data/Profiles")


_CONFIG: Config | None = None

config_mapping: dict[str, Config] = {
    "aroma": aroma.config,
    "aroma-size10": aroma_size10.config,
    "aroma-size20": aroma_size20.config,
    "aroma-transformer": aroma_transformer.config,
    "aroma-transformer-size10": aroma_transformer_size10.config,
    "aroma-transformer-size20": aroma_transformer_size20.config,
    "aroma-naive": aroma_naive.config,
    "aroma-naive-size10": aroma_naive_size10.config,
    "aroma-naive-size20": aroma_naive_size20.config,
    "random100": random100.config,
}


def set_config(name: str) -> None:
    logger.info(f"setting config for '{name}'")
    config = config_mapping.get(name)
    if not config:
        raise RuntimeError(f"no configuration registered for '{name}'")

    global _CONFIG
    _CONFIG = config
    logger.debug(_CONFIG)


def get_config() -> Config:
    if _CONFIG is None:
        raise RuntimeError("Configuration has not been set")
    return _CONFIG


class FutureDataMode(Enum):
    Forecasted = "forecast"
    Actual = "actual"


def get_demand_provider(
    mode: FutureDataMode,
    base_hour: int,
    horizon_hours: int,
    prediction_update_hours: int = 1,
) -> DemandProviderI:
    num_points = horizon_hours + 1

    cluster_config = get_config().network_config.cluster_config
    match mode:
        case FutureDataMode.Forecasted:
            if isinstance(cluster_config, TransformerConfig):
                demand_provider: DemandProviderI = TransformerDemandProvider(
                    CONSUMER_DATA_DIRECOTRY,
                    cluster_config.clusters,
                    base_hour,
                    num_points,
                    prediction_update_hours,
                )
            elif isinstance(cluster_config, NaiveConfig):
                demand_provider = NaiveDemandProvider(
                    CONSUMER_DATA_DIRECOTRY,
                    cluster_config.clusters,
                    base_hour,
                    num_points,
                    prediction_update_hours,
                )
            else:
                demand_provider = DemandProvider(
                    CONSUMER_DATA_DIRECOTRY,
                    cluster_config.clusters,
                    base_hour,
                    num_points,
                    prediction_update_hours,
                )
        case FutureDataMode.Actual:
            demand_provider = HistoricalDemandProvider(
                CONSUMER_DATA_DIRECOTRY,
                cluster_config.clusters,
                base_hour,
                num_points,
            )

    return demand_provider
