from dataclasses import replace

from mpc.config import aroma
from mpc.config.classes import (
    BufferPreviousControl,
    EvaluationControl,
    TransformerConfig,
)
from mpc.profiles.multi_consumer_forecast import ClusterConfig

transformer_cluster_config = {
    f"C{i}": ClusterConfig(
        data_file_name=f"aggregated_SFH_alt_5_{i:02d}_features+lags.csv",
        models_file_name=f"head_aggregated_SFH_alt_5_{i:02d}_features+lags.pth",
    )
    for i in range(1, 6)
}

base_config = aroma.config
config = replace(
    base_config,
    name="aroma-transformer",
    network_config=replace(
        base_config.network_config,
        ignore_constraints_hours=4.0,
        cluster_config=TransformerConfig(transformer_cluster_config),
    ),
    controls=replace(
        base_config.controls,
        evaluation_controls={
            "open-forecast": EvaluationControl(
                BufferPreviousControl(0),
                [
                    76.12627233293883,
                    74.56641148433764,
                    74.74047090512374,
                    74.37434211560146,
                    74.23611457190567,
                    74.24982889213017,
                    74.4120177624738,
                    74.56617720998754,
                    74.76479762402695,
                    74.87045689492273,
                    75.1459938071638,
                    75.39460696409114,
                    75.51632759430676,
                    75.31538314844646,
                    75.08107111203624,
                    75.0195020804153,
                    75.11957391343729,
                    75.16122587825056,
                    75.16772753083185,
                    75.48824903520561,
                    75.3496181387969,
                    75.55998662618187,
                    75.46084155085448,
                    75.8090109680087,
                ],
            ),
            "mpc": EvaluationControl(
                BufferPreviousControl(0),
                [
                    76.13853984363205,
                    74.50015207561765,
                    74.50663587939673,
                    74.3566704833713,
                    74.1996249810068,
                    74.3199082040947,
                    74.1587457311253,
                    74.10895041698485,
                    74.23297031799399,
                    74.41534801617937,
                    74.59396499938154,
                    75.08786580571619,
                    74.8823978158434,
                    75.04168500548879,
                    74.64609473901137,
                    74.64755299788837,
                    74.56435715270554,
                    74.76693637178957,
                    74.60038449834524,
                    75.15030161405838,
                    74.8983392717216,
                    75.31854589729826,
                    75.09161012569638,
                    74.86877258716684,
                ],
            ),
        },
    ),
)
