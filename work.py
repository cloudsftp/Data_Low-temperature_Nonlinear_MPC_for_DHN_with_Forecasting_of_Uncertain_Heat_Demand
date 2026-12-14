from dataclasses import dataclass
from pathlib import Path

from loguru import logger
import numpy as np
from scipy import integrate

from main import (
    BASE_HOUR,
)
from mpc import time_delay, visualize
from mpc.config import (
    FutureDataMode,
    get_config,
    get_demand_provider,
)
from mpc.config.classes import (
    BufferPreviousControl,
    ConstantPreviousControl,
    CurvePreviousControl,
    CustomPreviousControl,
    EvaluationControl,
)
from mpc.curve import Curve
from mpc.simulator import HOURS, Simulator
from mpc.simulator.parsing import evaluate_result_file, _read_output_csv
from mpc.time import MINUTES
from mpc.water import MIN_TEMPERATURE, temperature


@dataclass
class ControlConfig:
    control: list[float]
    previous_control: list[float]


base_hour = BASE_HOUR
demand_provider = get_demand_provider(
    FutureDataMode.Forecasted,
    base_hour,
    24,
)

actual_demands = demand_provider.get_previous_demands()

data_directory = Path("data")
previous_demands = demand_provider.get_previous_demands()
future_demands = demand_provider.get_actual_future_demands()

config = get_config()
network_config = config.network_config


def simulate_and_visualize(name: str, evaluation_control: EvaluationControl) -> None:
    previous_control_length = 25

    previous_control = [network_config.initial_temperature] * previous_control_length
    match evaluation_control.previous_control:
        case ConstantPreviousControl(feed_temperature):
            previous_control = [feed_temperature] * previous_control_length
        case CustomPreviousControl(control):
            previous_control = control
        case BufferPreviousControl(buffer_temp):
            previous_control = config.get_previous_control(buffer_temp)
        case CurvePreviousControl():
            previous_control = Curve(base_hour - 24).control()
            previous_control.append(previous_control[-1])
        case _:
            raise RuntimeError(f"unkown previous control for '{name}'")

    control = evaluation_control.control

    simulator = Simulator(
        network_config.directory,
        previous_control,
        previous_demands,
        24 * HOURS,
        0,
        MIN_TEMPERATURE,
    )
    simulator.set_demands(future_demands)

    simulator.set_controls(control)
    simulator._simulate()
    result_file = data_directory / "compare" / config.name / f"{name}.csv"
    result_file.parent.mkdir(parents=True, exist_ok=True)
    simulator._export_outputs(Path(f"../compare/{config.name}/{name}.csv"))

    results = evaluate_result_file(
        result_file,
        simulator.num_time_steps,
        1,
        24,
        0,
        0,
        MIN_TEMPERATURE,
        network_config.furthest_consumer,
    )
    logger.info(f"{name}: {results.objective}")

    results_df = _read_output_csv(result_file)

    # compute most cooled consumers

    time_delay.compute_time_delay(
        config.network_config.directory / "main.json",
        result_file,
    )

    # compute violation metrics

    num_ignore_constraints = int(
        config.network_config.ignore_constraints_hours * HOURS / (15 * MINUTES)
    )
    time_hours = results_df.index.to_numpy(dtype=float)[num_ignore_constraints:] / HOURS
    area = 0.0
    max_depth = 0.0
    duration = 0.0

    for consumer in config.graph_config.relevant_consumers:
        consumer_temperature = temperature(results_df[f"{consumer}.0.e"].copy())
        deficit = np.maximum(MIN_TEMPERATURE - consumer_temperature.to_numpy(), 0)[
            num_ignore_constraints:
        ]

        area += float(np.trapezoid(deficit, x=time_hours))
        max_depth = max(max_depth, float(deficit.max()))
        duration += float(np.trapezoid(deficit > 0, x=time_hours))

    logger.info(f"violation metrics: duration={duration}, max={max_depth}, area={area}")

    # compute energy loss

    columns = list(map(str, results_df.columns))

    def extract_name(prefix: str) -> list[str]:
        return list(
            set(
                map(
                    lambda v: v.split(".")[0],
                    filter(
                        lambda v: v.startswith(prefix),
                        columns,
                    ),
                )
            )
        )

    consumers = extract_name("C")
    sources = extract_name("S")

    logger.debug(f"consumers: {consumers}")
    logger.debug(f"sources: {sources}")

    loss = 0.0
    total = 0.0

    def add_energy(name: str):
        nonlocal loss, total

        Qin = name + ".0.Q"
        Qout = name + ".1.Q"

        energy = integrate.trapezoid(
            results_df[Qin] + results_df[Qout],
            dx=0.25,
        )

        loss += energy
        if name.startswith("S"):
            total += energy

    for consumer in consumers:
        add_energy(consumer)

    for source in sources:
        add_energy(source)

    logger.info(f"energy lost: {loss} (total: {total} -> {loss/total*100} %)")

    # plot simulation

    result_file = Path("results") / config.name / f"{name}-evaluation.png"
    result_file.parent.mkdir(parents=True, exist_ok=True)
    visualize.plot_simulation_result(
        results_df,
        result_file,
    )


for name, evaluation_control in config.controls.evaluation_controls.items():
    simulate_and_visualize(name, evaluation_control)
