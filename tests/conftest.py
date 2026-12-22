import numpy as np
import pandas as pd
import pytest

from fss.data import PROCESS, TARGET, LAB_FEED


@pytest.fixture(scope="session")
def synthetic_hourly():
    """Маленький синтетический «почасовой» набор с разрывом, той же структуры, что и настоящий."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2017-01-01", periods=600, freq="h", name="hour")
    cols = {}
    for v in PROCESS:
        base = rng.normal(size=len(idx)).cumsum() * 0.05
        cols[f"{v}_mean"] = base + rng.normal(size=len(idx)) * 0.1
        cols[f"{v}_std"] = np.abs(rng.normal(size=len(idx)))
        cols[f"{v}_last"] = cols[f"{v}_mean"] + rng.normal(size=len(idx)) * 0.05
    for v in LAB_FEED:
        cols[v] = np.repeat(rng.normal(size=60), 10)
    cols[TARGET] = rng.normal(size=len(idx)).cumsum() * 0.1
    cols["fe_conc"] = -cols[TARGET] + rng.normal(size=len(idx)) * 0.1
    cols["n_rows"] = np.full(len(idx), 180.0)
    h = pd.DataFrame(cols, index=idx)
    h.iloc[300:330] = np.nan            # разрыв в 30 часов
    return h
