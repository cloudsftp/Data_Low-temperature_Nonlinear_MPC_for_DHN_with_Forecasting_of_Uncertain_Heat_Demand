from pathlib import Path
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
        data_file_name=f"aggregated_SFH_alt_20_{i:02d}_features+lags.csv",
        models_file_name=f"lightgbm_models_aggregated_SFH_alt_20_{i:02d}_features+lags.pkl",
    )
    for i in range(1, 6)
}

base_config = aroma.config
config = replace(
    base_config,
    name="aroma-size20",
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
                    73.93891226993473,
                    74.01478028109649,
                    73.80956909099302,
                    73.65175953844685,
                    73.47146413840153,
                    73.18633400436175,
                    73.20809814218386,
                    73.31577514250563,
                    73.48866079943338,
                    73.82779257850292,
                    74.25969207411244,
                    74.57450834421438,
                    74.5860952684446,
                    74.58071709792407,
                    74.4525692148361,
                    74.32074698537528,
                    74.35292197224499,
                    74.36802456533283,
                    74.39769794404977,
                    74.50196532022767,
                    74.43333199600912,
                    74.34756480148341,
                    74.34008856093361,
                    74.32633506075456,
                ],
            ),
            "mpc": EvaluationControl(
                BufferPreviousControl(0),
                [
                    73.93885913098553,
                    74.11889412097945,
                    73.90305885856795,
                    73.85228765534443,
                    73.69373374303548,
                    73.33142206633698,
                    73.30660803791963,
                    73.42480134982729,
                    73.6723756634755,
                    73.8332167097656,
                    74.18036254026549,
                    74.3720894209395,
                    74.63084037025595,
                    75.08710209494471,
                    75.33886414017937,
                    76.36359259990323,
                    74.71280108509072,
                    76.24860754930644,
                    74.84120194276694,
                    75.28175997582234,
                    74.91206675810396,
                    75.15396138910823,
                    74.84072044341308,
                    74.9687749958871,
                ],
            ),
        },
    ),
)
