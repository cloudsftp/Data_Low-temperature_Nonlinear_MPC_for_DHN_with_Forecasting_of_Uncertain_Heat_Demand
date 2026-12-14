from dataclasses import replace

from mpc.config import aroma
from mpc.config.classes import (
    BufferPreviousControl,
    Controls,
    EvaluationControl,
    NaiveConfig,
)
from mpc.profiles.multi_consumer_forecast import ClusterConfig

naive_cluster_config = {
    f"C{i}": ClusterConfig(
        data_file_name=f"aggregated_SFH_alt_20_{i:02d}_features+lags.csv",
        models_file_name="",
    )
    for i in range(1, 6)
}

base_config = aroma.config
config = replace(
    base_config,
    name="aroma-naive-size20",
    network_config=replace(
        base_config.network_config,
        cluster_config=NaiveConfig(naive_cluster_config),
    ),
    controls=Controls(
        previous_controls=base_config.controls.previous_controls,
        evaluation_controls={
            "open-forecast": EvaluationControl(
                BufferPreviousControl(0),
                [
                    74.27241421289551,
                    74.0390682679918,
                    74.07365922511715,
                    73.95273020787067,
                    73.78787437230862,
                    73.39384627729562,
                    73.13891591298582,
                    73.47266707266645,
                    73.85489393267528,
                    74.71841665300957,
                    75.41051864162894,
                    76.06874387068683,
                    76.05741395822103,
                    75.9549175070995,
                    76.00823704360987,
                    76.19442292198171,
                    75.6789283175601,
                    75.15619438180873,
                    75.28918790350768,
                    74.71913370651687,
                    74.7409789316391,
                    74.78473133750668,
                    74.79836072026309,
                    74.81697025287042,
                ],
            ),
            "mpc": EvaluationControl(
                BufferPreviousControl(0),
                [
                    74.27452720547447,
                    74.04227882851173,
                    74.0708528274554,
                    73.95465745484547,
                    73.78733969905389,
                    73.39363567188529,
                    73.14848881304749,
                    73.47668787816326,
                    73.81483886625642,
                    74.74599044590934,
                    75.4424200901141,
                    76.08198076476873,
                    76.09722067544332,
                    75.94945534248393,
                    75.98824159929218,
                    76.23505140321494,
                    75.60271908266796,
                    75.2417349300191,
                    75.23371386754292,
                    74.75682295259053,
                    74.62639200524357,
                    74.54553624382365,
                    74.56875940869695,
                    74.73856738581011,
                ],
            ),
        },
    ),
)
