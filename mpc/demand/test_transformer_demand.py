import pytest

from mpc.config import (
    CONSUMER_DATA_DIRECOTRY,
    FutureDataMode,
    get_demand_provider,
    set_config,
)
from mpc.config.aroma import cluster_config
from mpc.config.aroma_transformer import transformer_cluster_config
from mpc.demand import (
    DemandProviderI,
    HistoricalDemandProvider,
    TransformerDemandProvider,
)

BASE_HOUR = 15740
NUM_POINTS = 4


def _get_transformer_provider(prediction_update_hours: int) -> DemandProviderI:
    return TransformerDemandProvider(
        CONSUMER_DATA_DIRECOTRY,
        transformer_cluster_config,
        BASE_HOUR,
        NUM_POINTS,
        prediction_update_hours,
    )


def test_transformer_config_builds_provider():
    pytest.importorskip("torch")
    pytest.importorskip("momentfm")

    set_config("aroma-transformer")

    demand_provider = get_demand_provider(
        FutureDataMode.Forecasted,
        BASE_HOUR,
        8,
    )

    assert isinstance(demand_provider, TransformerDemandProvider)
    predicted = demand_provider.get_predicted_future_demands()
    assert set(predicted) == set(transformer_cluster_config)


def test_transformer_prediction_update_hours():
    pytest.importorskip("torch")
    pytest.importorskip("momentfm")

    continuously_updating = _get_transformer_provider(1)
    sparingly_updating = _get_transformer_provider(4)

    continuously_updating_forecasts = []
    sparingly_updating_forecasts = []

    for i in range(10):
        continuously_updating_forecasts.append(
            continuously_updating.get_predicted_future_demands()["C1"]
        )
        sparingly_updating_forecasts.append(
            sparingly_updating.get_predicted_future_demands()["C1"]
        )

        continuously_updating.advance_step()
        sparingly_updating.advance_step()

    assert continuously_updating_forecasts[0] == sparingly_updating_forecasts[0]
    assert continuously_updating_forecasts[1] != sparingly_updating_forecasts[1]
    assert continuously_updating_forecasts[2] != sparingly_updating_forecasts[2]
    assert continuously_updating_forecasts[3] != sparingly_updating_forecasts[3]
    assert continuously_updating_forecasts[4] == sparingly_updating_forecasts[4]

    assert continuously_updating_forecasts[0][1] == sparingly_updating_forecasts[1][0]

    assert continuously_updating_forecasts[0][2] == sparingly_updating_forecasts[1][1]
    assert continuously_updating_forecasts[0][2] == sparingly_updating_forecasts[2][0]

    assert continuously_updating_forecasts[0][3] == sparingly_updating_forecasts[1][2]
    assert continuously_updating_forecasts[0][3] == sparingly_updating_forecasts[2][1]
    assert continuously_updating_forecasts[0][3] == sparingly_updating_forecasts[3][0]


def test_real_data_windows_match_historical_provider():
    pytest.importorskip("torch")
    pytest.importorskip("momentfm")

    num_points = 9

    historical = HistoricalDemandProvider(
        CONSUMER_DATA_DIRECOTRY,
        cluster_config,
        BASE_HOUR,
        num_points,
    )
    transformer = TransformerDemandProvider(
        CONSUMER_DATA_DIRECOTRY,
        transformer_cluster_config,
        BASE_HOUR,
        num_points,
        1,
    )

    # same row basis: real-data windows mean the same rows on both backends
    assert transformer.get_previous_demands() == historical.get_previous_demands()
    assert transformer.get_actual_future_demands() == (
        historical.get_actual_future_demands()
    )

    predicted = transformer.get_predicted_future_demands()
    assert set(predicted) == set(transformer_cluster_config)
    assert all(len(values) == num_points for values in predicted.values())


def test_assert_enough_data_available_rejects_short_history():
    pytest.importorskip("torch")
    pytest.importorskip("momentfm")

    provider = TransformerDemandProvider(
        CONSUMER_DATA_DIRECOTRY,
        transformer_cluster_config,
        100,
        NUM_POINTS,
        1,
    )

    with pytest.raises(ValueError, match="history"):
        provider.assert_enough_data_available(24)
