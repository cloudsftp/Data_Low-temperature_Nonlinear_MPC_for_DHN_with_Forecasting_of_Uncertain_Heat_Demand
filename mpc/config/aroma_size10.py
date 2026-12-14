from dataclasses import replace

from mpc.config import aroma
from mpc.config.classes import (
    BufferPreviousControl,
    EvaluationControl,
    LightGBMConfig,
)
from mpc.profiles.multi_consumer_forecast import ClusterConfig

cluster_config = {
    f"C{i}": ClusterConfig(
        data_file_name=f"aggregated_SFH_alt_10_{i:02d}_features+lags.csv",
        models_file_name=f"lightgbm_models_aggregated_SFH_alt_10_{i:02d}_features+lags.pkl",
    )
    for i in range(1, 6)
}

base_config = aroma.config
config = replace(
    base_config,
    name="aroma-size10",
    network_config=replace(
        base_config.network_config,
        cluster_config=LightGBMConfig(cluster_config),
    ),
    controls=replace(
        base_config.controls,
        evaluation_controls={
            "open-forecast": EvaluationControl(
                BufferPreviousControl(0),
                [
                    74.2416824040797,
                    74.15174990759039,
                    73.97421961218926,
                    73.8544351665398,
                    73.67514694620176,
                    73.5131560267743,
                    73.46777218189722,
                    73.56004938707997,
                    73.85281981936498,
                    74.17745082586117,
                    74.32251099626146,
                    74.4502687520168,
                    74.3397924449659,
                    74.56158061380468,
                    74.58060467350104,
                    74.50709932261732,
                    74.47905777945644,
                    74.59138837234732,
                    74.58796083284165,
                    74.60599967748568,
                    74.6664896051513,
                    74.64723677201958,
                    74.65606756287983,
                    74.65038016977718,
                ],
            ),
            "mpc": EvaluationControl(
                BufferPreviousControl(0),
                [
                    74.13422670846823,
                    74.556225073144,
                    74.02393697409741,
                    74.0465309958741,
                    73.60724570952726,
                    73.52351011524549,
                    73.49991904630447,
                    73.52035534823662,
                    73.85691973048709,
                    74.11200586495359,
                    74.34693748013137,
                    74.3805526332739,
                    74.63352443654959,
                    74.64672701857137,
                    75.99419562136511,
                    75.00495102199724,
                    75.23845079541861,
                    75.84144907978687,
                    75.0195639432959,
                    75.36839425494681,
                    74.92753847502269,
                    75.03260453530174,
                    74.76073187710915,
                    75.49628620619559,
                ],
            ),
        },
    ),
)
