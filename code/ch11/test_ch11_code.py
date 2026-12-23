import json

import numpy as np
import pytest

pytest.importorskip("pandas", reason="Chapter 11 needs pandas: python -m pip install pandas scikit-learn")
pytest.importorskip("sklearn", reason="Chapter 11 needs scikit-learn: python -m pip install pandas scikit-learn")

from backtest import COLUMNS, FIRST, forecasts, gain_by_date, make_rows, relative_gain, rolling_origins
from blocks import block_interval
from demand import DELAY, LEAD, features, known, make_world
from models import ridge_pipeline, tree_pipeline


@pytest.fixture(scope="module")
def rows():
    return make_rows(make_world())


def test_world_and_rows(rows):
    world = make_world()
    assert np.array_equal(world.hours, make_world().hours) and world.hours.shape == (200, 40) and (world.hours > 0).all()
    assert len(rows) == 40 * (200 - LEAD - FIRST) and rows["origin"].min() == FIRST and not rows[COLUMNS].isna().any().any()
    row = rows[(rows["origin"] == 70) & (rows["team"] == 3)].iloc[0]
    assert row["last"] == pytest.approx(world.hours[68, 3]) and row["real"] == world.hours[74, 3]
    y = np.log(world.hours[:, 3])
    assert row["change_4"] == pytest.approx(y[68] - y[64]) and row["season"] == pytest.approx(y[74 - 52] - y[68 - 52])
    assert known(world, 70).shape == (69, 40) and np.isnan(features(world, 40)["season"]).all()


def test_rolling_origins_uses_only_published_targets(rows):
    origin = rows["origin"].to_numpy()
    folds = list(rolling_origins(origin, 106))
    assert len(folds) == 90
    for train, test in folds:
        now = origin[test[0]]
        assert (origin[test] == now).all() and origin[train].max() + LEAD + DELAY == now


def test_the_table_of_section_11_6(rows):
    found = {}
    for name, model in (("ridge", ridge_pipeline()), ("trees", tree_pipeline())):
        found[name] = [round(100 * relative_gain(forecasts(model, rows, 106, embargo=e)), 1) for e in (LEAD + DELAY, 1)]
    assert found == {"ridge": [-6.0, 0.6], "trees": [-4.8, 2.8]}


def test_forecasts_do_not_see_the_future(rows):
    """Change every row whose target was not published in week 130: the forecast of week 130 stays."""
    later = rows.copy()
    unknown = later["origin"] + LEAD + DELAY > 130
    later.loc[unknown, "target"] = 9.0
    for model in (ridge_pipeline(), tree_pipeline(max_iter=10)):
        a, b = (forecasts(model, table[table["origin"] <= 130].reset_index(drop=True), 130)["forecast"] for table in (rows, later))
        assert np.array_equal(a, b)
        leak = forecasts(model, later[later["origin"] <= 130].reset_index(drop=True), 130, embargo=1)["forecast"]
        assert not np.allclose(a, leak)  # the test can fail


def test_blocks():
    rng = np.random.default_rng(0)
    steps = rng.normal(size=105)
    gain = np.array([steps[k:k + 6].sum() for k in range(100)])
    width = {b: np.subtract(*block_interval(gain, b)[::-1]) for b in (1, 12)}
    assert width[12] > 1.5 * width[1]
    assert block_interval(np.full(7, 2.0), 3) == (2.0, 2.0) and block_interval(gain, 5) == block_interval(gain, 5)


def test_gain_by_date():
    import pandas as pd

    table = pd.DataFrame({"origin": [1, 1, 2], "real": [10.0, 20, 5], "last": [8.0, 20, 9], "forecast": [10.0, 21, 5]})
    assert gain_by_date(table).tolist() == [0.5, 4.0]
    assert relative_gain(table) == pytest.approx(2.25 / 2.0)


def test_unknown_kinds_and_holes(rows):
    strange = rows[COLUMNS].head(2).assign(kind="robotics", season=np.nan)
    for model in (ridge_pipeline(), tree_pipeline(max_iter=5)):
        assert np.isfinite(model.fit(rows[COLUMNS], rows["target"]).predict(strange)).all()
    assert json.dumps(COLUMNS)
