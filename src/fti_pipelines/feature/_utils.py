"""Shared deterministic seed and UTC timestamp helpers for the Feature Pipeline."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import pandas as pd


def derive_seed(base_seed: int, *labels: object) -> int:
    """Derive a deterministic 64-bit unsigned integer seed from `base_seed` and `labels`."""
    digest = hashlib.sha256(
        "|".join([str(base_seed), *(str(label) for label in labels)]).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def to_utc_ns_series(timestamps: Sequence[datetime]) -> pd.Series[Any]:
    """Convert a sequence of datetimes into a UTC `datetime64[ns, UTC]` pandas Series."""
    if not timestamps:
        return pd.Series(pd.DatetimeIndex([], tz="UTC").as_unit("ns"))
    return pd.Series(pd.to_datetime(list(timestamps), utc=True).as_unit("ns"))
