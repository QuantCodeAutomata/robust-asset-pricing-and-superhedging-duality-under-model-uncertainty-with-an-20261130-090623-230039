"""Shared pytest fixtures and marker registration.

Tests marked ``market_data`` load a reduced real-data slice through
``data/data_loader.py`` and are skipped when ``DATALOADER_API_KEY`` /
``MASSIVE_API_KEY`` are not set in the environment.
"""
from __future__ import annotations

import os

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "market_data: test loads real market data through data/data_loader.py"
    )


@pytest.fixture(scope="session")
def has_market_data_credentials() -> bool:
    return bool(os.environ.get("DATALOADER_API_KEY")) and bool(os.environ.get("MASSIVE_API_KEY"))


@pytest.fixture(scope="session")
def sp500_slice(request: pytest.FixtureRequest, has_market_data_credentials: bool):
    """A short cached slice of monthly S&P 500 bars for market-data tests."""
    if not has_market_data_credentials:
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    cache_dir = request.config.cache.mkdir("sp500_slice_cache")
    cache_file = cache_dir / "bars.json"
    import json

    if cache_file.exists():
        import pandas as pd

        payload = json.loads(cache_file.read_text())
        bars = pd.read_json(payload["bars"], orient="split")
        bars["date"] = pd.to_datetime(bars["date"])
        return bars, payload["meta"]

    from data.data_loader import load_ohlcv

    bars, meta = load_ohlcv(
        ["SPY"], start_date="2015-01-01", end_date="2017-12-31", timeframe="1mo"
    )
    cache_file.write_text(json.dumps({"bars": bars.to_json(orient="split", date_format="iso"), "meta": {}}))
    return bars, meta


@pytest.fixture(scope="session")
def sp500_monthly_slice(request: pytest.FixtureRequest, has_market_data_credentials: bool):
    """A short cached monthly S&P 500 price-index slice (the production
    ``load_sp500_monthly`` path) used to exercise the calibration pipeline on
    real data with proportionally shorter lookback windows than the paper's
    36/60/120-month calibration."""
    if not has_market_data_credentials:
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    cache_dir = request.config.cache.mkdir("sp500_monthly_slice_cache")
    cache_file = cache_dir / "series.json"
    import json

    import pandas as pd

    if cache_file.exists():
        payload = json.loads(cache_file.read_text())
        series = pd.read_json(payload["series"], typ="series", orient="split")
        series.index = pd.to_datetime(series.index)
        return series, payload["meta"]

    from data.data_loader import load_sp500_monthly

    series, meta = load_sp500_monthly("2014-01-01", "2017-12-31")
    cache_file.write_text(json.dumps({"series": series.to_json(orient="split", date_format="iso"), "meta": {}}))
    return series, meta
