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
        data_file_name=f"aggregated_SFH_alt_5_{i:02d}_features+lags.csv",
        models_file_name="",
    )
    for i in range(1, 6)
}

base_config = aroma.config
config = replace(
    base_config,
    name="aroma-naive",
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
                    77.16485681880144,
                    74.8912176771119,
                    74.96507071416922,
                    74.10191481604913,
                    72.8229665706074,
                    72.738711487054,
                    73.317565767378,
                    73.36137079528416,
                    74.06763060401617,
                    74.42985927785637,
                    74.72288050605965,
                    75.2872390495194,
                    76.15501210648831,
                    75.29197609551747,
                    73.63703917084585,
                    75.93222526256143,
                    74.52441992572102,
                    73.97769397332479,
                    73.7718836147592,
                    74.17322844725129,
                    75.98558215759294,
                    76.40948125593924,
                    76.02147632418269,
                    79.81231517791792,
                ],
            ),
            "mpc": EvaluationControl(
                BufferPreviousControl(0),
                [
                    78.32453886521752,
                    74.71694201332421,
                    75.14884497958207,
                    74.37151687672701,
                    73.60092638135731,
                    72.67645040298589,
                    73.0639891977166,
                    73.34598784624053,
                    73.61081297638074,
                    74.31216835509004,
                    74.52243214198617,
                    75.10372587726353,
                    75.88655852123264,
                    75.64884849135485,
                    74.21524508425293,
                    75.15985636520992,
                    75.05175376098238,
                    74.28783845865911,
                    73.9339217539458,
                    74.15864783102941,
                    74.34826659866476,
                    73.94436994265446,
                    73.96226569962657,
                    74.31175981588258,
                ],
            ),
        },
    ),
)
