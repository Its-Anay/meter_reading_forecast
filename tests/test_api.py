"""API tests (need mlflow.db with registered models and the processed Parquet files)."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from meter_analysis.api.main import app, load_household_means
from meter_analysis.config import ROOT
from meter_analysis.features import (
    FEATURE_COLS,
    FEATURES_PATH,
    READINGS_PATH,
    household_means,
)

if not ((ROOT / "mlflow.db").exists() and READINGS_PATH.exists() and FEATURES_PATH.exists()):
    pytest.skip("needs mlflow.db and processed parquet files", allow_module_level=True)

DAY = "2013-11-12"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def hid(client):
    return client.get("/households").json()[0]["household_id"]


def _day_readings(hid: str, day: str) -> list[float]:
    t = pd.read_parquet(READINGS_PATH, filters=[("household_id", "==", hid)])
    d = t[(t["ts"] >= day) & (t["ts"] < pd.Timestamp(day) + pd.Timedelta(days=1))]
    return d["kwh"].tolist()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert {m["name"] for m in body["models"]} == {"load_forecaster", "anomaly_detector"}
    assert all(m["version"] for m in body["models"])


def test_households(client):
    rows = client.get("/households").json()
    assert len(rows) == 300
    assert set(rows[0]) == {"household_id", "tariff", "acorn_group", "first_ts", "last_ts"}


def test_forecast(client, hid):
    r = client.get(f"/forecast/{hid}", params={"date": DAY})
    assert r.status_code == 200
    body = r.json()
    assert len(body["points"]) == 48
    assert all(p["forecast_kwh"] >= 0 for p in body["points"])
    assert body["mae_forecast"] is not None and body["mae_baseline"] is not None
    assert body["total_forecast_kwh"] == pytest.approx(
        sum(p["forecast_kwh"] for p in body["points"])
    )


def test_train_serve_consistency(client, hid):
    """API features == offline training features: predictions must match."""
    body = client.get(f"/forecast/{hid}", params={"date": DAY}).json()
    feats = pq.read_table(FEATURES_PATH, filters=[("household_id", "==", hid)]).to_pandas()
    day = feats[(feats["ts"] >= DAY) & (feats["ts"] < pd.Timestamp(DAY) + pd.Timedelta(days=1))]
    assert len(day) == 48
    expected = np.clip(app.state.forecaster.predict(day[FEATURE_COLS]), 0, None)
    got = [p["forecast_kwh"] for p in body["points"]]
    np.testing.assert_allclose(got, expected, atol=1e-5)


def test_household_means_sql_matches_pandas(client):
    sql = load_household_means()
    ids = list(client.app.state.households.index[:3])
    t = pd.read_parquet(READINGS_PATH, filters=[("household_id", "in", ids)])
    ref = household_means(t)
    for h in ids:
        assert sql[h] == pytest.approx(ref[h])


def test_forecast_errors(client, hid):
    assert client.get("/forecast/NOPE", params={"date": DAY}).status_code == 404
    assert client.get(f"/forecast/{hid}", params={"date": "not-a-date"}).status_code == 422
    assert client.get(f"/forecast/{hid}", params={"date": "2030-01-01"}).status_code == 422
    assert client.get(f"/forecast/{hid}", params={"date": "2011-01-01"}).status_code == 422
    first = client.app.state.households.loc[hid, "first_ts"].date()
    too_early = (first + pd.Timedelta(days=3)).isoformat()
    assert client.get(f"/forecast/{hid}", params={"date": too_early}).status_code == 422


def test_anomaly_score(client, hid):
    normal = _day_readings(hid, DAY)
    assert len(normal) == 48
    a = client.post("/anomaly/score", json={"household_id": hid, "readings": normal}).json()
    z = client.post("/anomaly/score", json={"household_id": hid, "readings": [0.0] * 48}).json()
    assert a["known_household"] is True
    assert z["anomaly_score"] > a["anomaly_score"]
    assert z["is_anomaly"] is True
    assert z["threshold"] == a["threshold"]


def test_anomaly_validation(client, hid):
    post = lambda r, h=hid: client.post(  # noqa: E731
        "/anomaly/score", json={"household_id": h, "readings": r}
    )
    assert post([0.1] * 47).status_code == 422
    assert post([0.1] * 47 + [-0.1]).status_code == 422
    raw = '{"household_id": "x", "readings": [' + "0.1, " * 47 + "Infinity]}"
    bad = client.post("/anomaly/score", content=raw, headers={"content-type": "application/json"})
    assert bad.status_code == 422
    r = post([0.1] * 48, "UNKNOWN_HH")
    assert r.status_code == 200 and r.json()["known_household"] is False
