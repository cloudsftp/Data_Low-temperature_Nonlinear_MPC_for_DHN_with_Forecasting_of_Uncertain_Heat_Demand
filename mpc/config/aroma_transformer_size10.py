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
        data_file_name=f"aggregated_SFH_alt_10_{i:02d}_features+lags.csv",
        models_file_name=f"head_aggregated_SFH_alt_10_{i:02d}_features+lags.pth",
    )
    for i in range(1, 6)
}

base_config = aroma_transformer.config
config = replace(
    base_config,
    name="aroma-transformer-size10",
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
                    76.60622703394549,
                    74.77448490276305,
                    75.17318725655574,
                    74.92571796615545,
                    74.79103937100976,
                    74.81978693564997,
                    75.00629644304921,
                    75.37602291936234,
                    75.69024408411272,
                    76.02843373206397,
                    75.82870179163245,
                    75.98153851256001,
                    75.8335290113042,
                    75.64760202491773,
                    75.84697718487406,
                    75.89146027155938,
                    75.84016952008292,
                    76.14439685191422,
                    76.28836809051826,
                    76.0564695144271,
                    76.3169451393108,
                    76.3196398996765,
                    75.99823562207101,
                    77.836367582415,
                ],
            ),
            "mpc": EvaluationControl(
                BufferPreviousControl(0),
                [
                    76.61404462583845,
                    74.69486309341534,
                    75.0907257202402,
                    74.54533458065026,
                    74.51949013251777,
                    74.80794616691539,
                    74.79170267804354,
                    75.0196686865899,
                    75.19976992335411,
                    75.74431187272118,
                    75.25719614079232,
                    75.49668017575303,
                    75.1298428402746,
                    75.47222985787194,
                    75.23153961679479,
                    75.48059771441984,
                    75.41034086880032,
                    75.69204006042769,
                    75.64117381183506,
                    75.3627645773977,
                    75.49659566939022,
                    75.59657468302697,
                    75.44124989660763,
                    75.18217768186784,
                ],
            ),
        },
    ),
)
