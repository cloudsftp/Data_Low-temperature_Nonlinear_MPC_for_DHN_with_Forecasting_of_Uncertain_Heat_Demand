from dataclasses import dataclass
from pathlib import Path

from mpc.profiles.multi_consumer_forecast import (
    ClusterConfig,
)


@dataclass
class LightGBMConfig:
    clusters: dict[str, ClusterConfig]


@dataclass
class TransformerConfig:
    clusters: dict[str, ClusterConfig]


@dataclass
class NaiveConfig:
    clusters: dict[str, ClusterConfig]


ForecasterConfig = LightGBMConfig | TransformerConfig | NaiveConfig


@dataclass
class NetworkConfig:
    directory: Path
    initial_temperature: float
    furthest_consumer: str
    ignore_constraints_hours: float
    cluster_config: ForecasterConfig


@dataclass
class GraphConfig:
    temperature_range: tuple[float, float]
    relevant_consumers: list[str]


@dataclass
class ConstantPreviousControl:
    temperature: float


@dataclass
class CustomPreviousControl:
    values: list[float]


@dataclass
class BufferPreviousControl:
    temperature: float


@dataclass
class CurvePreviousControl:
    pass


PreviousControl = (
    ConstantPreviousControl
    | CustomPreviousControl
    | BufferPreviousControl
    | CurvePreviousControl
)


@dataclass
class EvaluationControl:
    previous_control: PreviousControl
    control: list[float]


@dataclass
class Controls:
    previous_controls: dict[float, list[float]]  # map of buffer -> control
    evaluation_controls: dict[
        str, EvaluationControl
    ]  # map of name -> EvaluationControl


@dataclass
class Config:
    name: str
    network_config: NetworkConfig
    graph_config: GraphConfig
    controls: Controls

    def get_previous_control(self, buffer_temperature: float = 0) -> list[float]:
        previous_control = self.controls.previous_controls.get(buffer_temperature)
        if not previous_control:
            raise RuntimeError(
                f"no previous control found for buffer temperature {buffer_temperature}"
            )

        return [self.network_config.initial_temperature] * 13 + previous_control
