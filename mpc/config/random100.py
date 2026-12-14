from pathlib import Path

from mpc.config.classes import (
    BufferPreviousControl,
    Config,
    ConstantPreviousControl,
    Controls,
    CurvePreviousControl,
    EvaluationControl,
    GraphConfig,
    LightGBMConfig,
    NetworkConfig,
)
from mpc.profiles.multi_consumer_forecast import ClusterConfig

cluster_config = {
    f"C{i:02d}": ClusterConfig(
        data_file_name=f"aggregated_SFH_alt_5_{i:02d}_features+lags.csv",
        models_file_name=f"lightgbm_models_aggregated_SFH_alt_5_{i:02d}_features+lags.pkl",
    )
    for i in range(1, 16)
}

config = Config(
    "random100",
    NetworkConfig(
        directory=Path("data/random100"),
        initial_temperature=80,
        furthest_consumer="C14",
        ignore_constraints_hours=1.25,
        cluster_config=LightGBMConfig(cluster_config),
    ),
    GraphConfig(
        temperature_range=(68.5, 76.0),
        relevant_consumers=["C18", "C59", "C14"],
    ),
    Controls(
        previous_controls={
            0: [
                76.00000011898173,
                72.47258956040827,
                73.13061087470167,
                73.12606601636539,
                72.57718839350122,
                73.1883092611183,
                72.27655706759045,
                72.69701908306733,
                72.41427482088832,
                72.85639868457092,
                72.00845041296934,
                72.16812820219263,
            ],
        },
        evaluation_controls={
            "full-send": EvaluationControl(
                ConstantPreviousControl(90.0),
                [90.0] * 24,
            ),
            "curve": EvaluationControl(
                CurvePreviousControl(),
                [92.0] * 3 + [90.25] * 21,
            ),
            "open-forecast": EvaluationControl(
                BufferPreviousControl(0),
                [
                    72.71353772882838,
                    72.43425061581128,
                    72.39089295753811,
                    72.31530366603243,
                    72.27049495233635,
                    72.3582638427758,
                    72.19057828001912,
                    72.11366636128776,
                    72.19713622805322,
                    72.56986402967146,
                    72.160038522133,
                    71.93727221853052,
                    71.66819508476436,
                    72.74119830862593,
                    72.18802800393523,
                    71.96908895534982,
                    71.94583822778206,
                    71.83715428736723,
                    71.86960003671166,
                    71.9010071737847,
                    71.73895682010783,
                    71.86758378403258,
                    72.64211974635248,
                    71.94072165649011,
                ],
            ),
            "mpc": EvaluationControl(
                BufferPreviousControl(0),
                [
                    72.71697518583184,
                    71.95976751551366,
                    72.53856403081504,
                    72.28578503178701,
                    72.20398122249041,
                    72.46248551468881,
                    72.19510296095247,
                    72.26085903571992,
                    72.12500680638627,
                    72.42443799419426,
                    72.25885452802669,
                    71.99763794205647,
                    72.35331011639478,
                    72.16801147923675,
                    73.30103464538836,
                    72.30419083554149,
                    73.12808944469096,
                    72.85633932329073,
                    72.64659408150432,
                    72.43567490251974,
                    72.18287217657105,
                    72.42793893910576,
                    71.9291913874828,
                    72.45507897116009,
                ],
            ),
        },
    ),
)
