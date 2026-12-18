"""Strictly causal t - 1 rolling card-window aggregations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from fti_pipelines.shared.core.contracts import CARD_WINDOW_AGGS_CONTRACT

_EARTH_RADIUS_KM = 6371.0088
_ONE_DAY_NS = 24 * 3600 * 1_000_000_000


@dataclass(frozen=True)
class _WindowArrays:
    """Strictly causal rolling arrays for a single day-window length."""

    count: npt.NDArray[np.int64]
    amount_mavg: npt.NDArray[np.float64]
    amount_mstd: npt.NDArray[np.float64]
    loc_delta_mavg: npt.NDArray[np.float64]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    sin_half_phi = math.sin(d_phi / 2.0)
    sin_half_lambda = math.sin(d_lambda / 2.0)
    a = sin_half_phi * sin_half_phi + math.cos(phi1) * math.cos(phi2) * (
        sin_half_lambda * sin_half_lambda
    )
    return 2.0 * _EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def _compute_causal_window_metrics(
    card_events: pd.DataFrame,
    *,
    window_days: tuple[int, ...],
    history_events: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[int, _WindowArrays]]:
    """Compute strictly causal (< t) rolling window metrics keyed by day count."""
    n_target = len(card_events)
    target_frame = card_events.reset_index(drop=True).copy()
    metrics: dict[int, _WindowArrays] = {
        days: _WindowArrays(
            count=np.zeros(n_target, dtype=np.int64),
            amount_mavg=np.zeros(n_target, dtype=np.float64),
            amount_mstd=np.zeros(n_target, dtype=np.float64),
            loc_delta_mavg=np.zeros(n_target, dtype=np.float64),
        )
        for days in window_days
    }
    if n_target == 0:
        return target_frame, metrics

    target_frame["_target_pos"] = np.arange(n_target, dtype=np.int64)
    if history_events is not None and not history_events.empty:
        hist_frame = history_events.reset_index(drop=True).copy()
        hist_frame["_target_pos"] = np.full(len(hist_frame), -1, dtype=np.int64)
        combined = pd.concat([hist_frame, target_frame], ignore_index=True)
    else:
        combined = target_frame

    ts_ns_series = pd.to_datetime(combined["event_timestamp"], utc=True).dt.as_unit("ns")
    combined["_ts_ns"] = ts_ns_series.astype(np.int64)

    for _, group in combined.groupby("cc_num", sort=False):
        ordered = group.sort_values(["_ts_ns", "_target_pos"], kind="mergesort")
        ts = ordered["_ts_ns"].to_numpy(dtype=np.int64)
        amounts = ordered["amount"].to_numpy(dtype=np.float64)
        lats = ordered["latitude"].to_numpy(dtype=np.float64)
        lons = ordered["longitude"].to_numpy(dtype=np.float64)
        positions = ordered["_target_pos"].to_numpy(dtype=np.int64)

        n_group = len(ts)
        loc_deltas = np.zeros(n_group, dtype=np.float64)
        for idx in range(n_group):
            hi = int(np.searchsorted(ts, ts[idx], side="left"))
            if hi > 0:
                prev_idx = hi - 1
                loc_deltas[idx] = haversine_km(
                    float(lats[prev_idx]),
                    float(lons[prev_idx]),
                    float(lats[idx]),
                    float(lons[idx]),
                )

        for idx in range(n_group):
            pos = int(positions[idx])
            if pos < 0:
                continue

            t_val = int(ts[idx])
            hi = int(np.searchsorted(ts, t_val, side="left"))
            for days in window_days:
                lo = int(np.searchsorted(ts, t_val - days * _ONE_DAY_NS, side="left"))
                n_window = hi - lo
                arrays = metrics[days]
                arrays.count[pos] = n_window
                if n_window > 0:
                    window_amounts = amounts[lo:hi]
                    window_loc_deltas = loc_deltas[lo:hi]
                    arrays.amount_mavg[pos] = float(np.mean(window_amounts))
                    arrays.amount_mstd[pos] = (
                        float(np.std(window_amounts, ddof=0)) if n_window >= 2 else 0.0
                    )
                    arrays.loc_delta_mavg[pos] = float(np.mean(window_loc_deltas))

    return target_frame, metrics


def compute_card_window_aggs(
    card_events: pd.DataFrame,
    *,
    history_events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal (t - 1) rolling 24h and 7d card-window aggregations.

    For every target event at timestamp `t`, only events with strictly earlier timestamps
    (`< t`) contribute to counts, amount averages/standard deviations, and location deltas.
    Input row order of `card_events` is preserved in the returned DataFrame.
    """
    if len(card_events) == 0:
        return CARD_WINDOW_AGGS_CONTRACT.empty_frame()

    target_frame, metrics = _compute_causal_window_metrics(
        card_events,
        window_days=(1, 7),
        history_events=history_events,
    )
    w_1d = metrics[1]
    w_7d = metrics[7]
    result = pd.DataFrame(
        {
            "cc_num": target_frame["cc_num"].astype(str),
            "customer_id": target_frame["customer_id"].astype(str),
            "event_timestamp": pd.to_datetime(target_frame["event_timestamp"], utc=True).dt.as_unit(
                "ns"
            ),
            "tx_amount_mavg_7d": w_7d.amount_mavg,
            "tx_amount_mstd_7d": w_7d.amount_mstd,
            "tx_count_24h": w_1d.count,
            "tx_count_7d": w_7d.count,
            "loc_delta_mavg_7d": w_7d.loc_delta_mavg,
        }
    )
    return result.loc[:, list(CARD_WINDOW_AGGS_CONTRACT.all_columns())]


def compute_rolling_window_aggs(
    card_events: pd.DataFrame,
    *,
    window_days: Sequence[int] = (1, 7, 30),
    history_events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal (t - 1) rolling aggregations across configurable day windows."""
    resolved_windows = tuple(int(days) for days in window_days)
    if not resolved_windows:
        raise ValueError("window_days must be non-empty.")
    if any(days <= 0 for days in resolved_windows):
        raise ValueError("All window_days entries must be positive integers.")
    if len(set(resolved_windows)) != len(resolved_windows):
        raise ValueError("window_days entries must be unique.")

    target_frame, metrics = _compute_causal_window_metrics(
        card_events,
        window_days=resolved_windows,
        history_events=history_events,
    )
    if len(card_events) == 0:
        columns: dict[str, pd.Series[Any]] = {
            "cc_num": pd.Series([], dtype=str),
            "customer_id": pd.Series([], dtype=str),
            "event_timestamp": pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns")),
        }
        for days in resolved_windows:
            columns[f"tx_count_{days}d"] = pd.Series([], dtype=np.int64)
            columns[f"tx_amount_mavg_{days}d"] = pd.Series([], dtype=np.float64)
            columns[f"tx_amount_mstd_{days}d"] = pd.Series([], dtype=np.float64)
            columns[f"loc_delta_mavg_{days}d"] = pd.Series([], dtype=np.float64)
        return pd.DataFrame(columns)

    data: dict[str, object] = {
        "cc_num": target_frame["cc_num"].astype(str),
        "customer_id": target_frame["customer_id"].astype(str),
        "event_timestamp": pd.to_datetime(target_frame["event_timestamp"], utc=True).dt.as_unit(
            "ns"
        ),
    }
    for days in resolved_windows:
        arrays = metrics[days]
        data[f"tx_count_{days}d"] = arrays.count
        data[f"tx_amount_mavg_{days}d"] = arrays.amount_mavg
        data[f"tx_amount_mstd_{days}d"] = arrays.amount_mstd
        data[f"loc_delta_mavg_{days}d"] = arrays.loc_delta_mavg
    return pd.DataFrame(data)
