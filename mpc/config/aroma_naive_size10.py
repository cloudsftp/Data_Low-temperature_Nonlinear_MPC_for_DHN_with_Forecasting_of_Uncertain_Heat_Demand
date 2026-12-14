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
        data_file_name=f"aggregated_SFH_alt_10_{i:02d}_features+lags.csv",
        models_file_name="",
    )
    for i in range(1, 6)
}

base_config = aroma.config
config = replace(
    base_config,
    name="aroma-naive-size10",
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
                    76.03948162578035,
                    74.46398777594831,
                    74.74076483235048,
                    74.61661453294633,
                    74.46649040375314,
                    73.98412697424763,
                    73.7491713827319,
                    74.0344574837229,
                    74.57984042907466,
                    74.71379341177798,
                    75.75211928818118,
                    76.68205696274505,
                    75.60938298804393,
                    76.30536029684016,
                    75.85734019721335,
                    76.03484962743342,
                    75.81968051247263,
                    74.2981111278228,
                    74.96036497224217,
                    75.22808269190759,
                    75.01497831465129,
                    75.21478178056705,
                    75.1401489713518,
                    78.3027114665233,
                ],
            ),
            "mpc": EvaluationControl(
                BufferPreviousControl(0),
                [
                    76.5268380823455,
                    74.4363750573948,
                    74.69193312527992,
                    74.63048391991356,
                    74.45740689846912,
                    73.9840692953446,
                    73.74834418670461,
                    74.0408472712537,
                    74.584845694083,
                    74.71790766116824,
                    75.7265608209501,
                    76.76606192329142,
                    75.73120235239843,
                    76.23826323638775,
                    76.0738946388236,
                    75.79955371413638,
                    75.96197156180817,
                    74.22010243686115,
                    75.09982883209005,
                    75.09673326133493,
                    75.49944265270183,
                    74.67069672583871,
                    75.17966377518415,
                    75.36298773974902,
                ],
            ),
        },
    ),
)
