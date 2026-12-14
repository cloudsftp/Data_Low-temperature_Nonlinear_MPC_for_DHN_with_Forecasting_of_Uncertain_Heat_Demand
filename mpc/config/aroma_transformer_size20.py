from dataclasses import replace

from mpc.config import aroma_transformer
from mpc.config.classes import (
    BufferPreviousControl,
    EvaluationControl,
    TransformerConfig,
)
from mpc.profiles.multi_consumer_forecast import ClusterConfig

transformer_cluster_config = {
    f"C{i}": ClusterConfig(
        data_file_name=f"aggregated_SFH_alt_20_{i:02d}_features+lags.csv",
        models_file_name=f"head_aggregated_SFH_alt_20_{i:02d}_features+lags.pth",
    )
    for i in range(1, 6)
}

base_config = aroma_transformer.config
config = replace(
    base_config,
    name="aroma-transformer-size20",
    network_config=replace(
        base_config.network_config,
        cluster_config=TransformerConfig(transformer_cluster_config),
    ),
    controls=replace(
        base_config.controls,
        evaluation_controls={
            "open-forecast": EvaluationControl(
                BufferPreviousControl(0),
                [
                    74.63297596530616,
                    74.34025225374954,
                    74.25301438819208,
                    74.10214011382493,
                    74.11195012613173,
                    74.1598976855132,
                    74.3109128960596,
                    74.7272639046955,
                    75.03163804237883,
                    75.34214023008465,
                    75.5975358680856,
                    75.73909414356474,
                    75.51963785001097,
                    75.49563259776193,
                    75.24823803663145,
                    75.28218964349249,
                    75.24023989499578,
                    75.31757513284974,
                    75.2752078053348,
                    75.31454092147924,
                    75.2184478214438,
                    75.19911814910341,
                    75.23445818114844,
                    75.15340981388346,
                ],
            ),
            "mpc": EvaluationControl(
                BufferPreviousControl(0),
                [
                    74.6341878953809,
                    74.34147912659168,
                    74.25314848098205,
                    74.07595025390584,
                    74.06722969009897,
                    74.06755941126598,
                    74.20865484282038,
                    74.43720975833526,
                    74.52370236535347,
                    74.92709210914255,
                    75.229801543972,
                    75.40950820664023,
                    75.34861888333256,
                    75.09400513053603,
                    75.51653508695857,
                    74.92121088416614,
                    75.18006621734341,
                    75.31169454732353,
                    74.99377217433387,
                    75.05545245668424,
                    74.72996011130599,
                    74.82323633506158,
                    74.87023939428845,
                    74.40305779597088,
                ],
            ),
        },
    ),
)
