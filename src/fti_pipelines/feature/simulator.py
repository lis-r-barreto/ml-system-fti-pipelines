"""Deterministic Banking Event Simulator for living financial ML data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import MappingProxyType

import numpy as np
import pandas as pd

from fti_pipelines.feature._utils import derive_seed, to_utc_ns_series
from fti_pipelines.shared.core.contracts import (
    CREDIT_APPLICATIONS_CONTRACT,
    CUSTOMER_PROFILES_CONTRACT,
    HOME_OWNERSHIP_VALUES,
    RAW_CARD_EVENTS_COLUMNS,
    RawBankingBatch,
)

_HOME_OWNERSHIP_PROBS = (0.35, 0.35, 0.20, 0.10)
_LOAN_TERMS_MONTHS = (12, 24, 36, 48, 60)
_DEFAULT_END_TIME = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)


@dataclass(frozen=True)
class CustomerIdentity:
    """Immutable synthetic customer node inside the banking customer <-> card graph."""

    customer_id: str
    cc_nums: tuple[str, ...]
    age_years: int
    income_annual: float
    employment_years: float
    home_ownership: str
    tenure_months: int
    home_lat: float
    home_lon: float
    base_spend: float


@dataclass(frozen=True)
class SimulatorConfig:
    """Configuration for deterministic banking event generation and drift injection."""

    num_customers: int = 120
    backfill_days: int = 90
    avg_card_events_per_day: float = 0.6
    avg_applications_per_day: float = 16.0
    seed: int = 42
    drift_dti_shift: float = 0.28
    drift_utilization_shift: float = 0.20


def _ensure_utc(dt: datetime, *, param_name: str) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{param_name} must be timezone-aware UTC datetime, got naive {dt!r}.")
    return dt.astimezone(UTC)


class BankingEventSimulator:
    """Deterministic simulator generating linked customer profiles, card events, and credit apps."""

    def __init__(self, config: SimulatorConfig | None = None) -> None:
        self._config = config or SimulatorConfig()
        if self._config.num_customers < 1:
            raise ValueError("num_customers must be >= 1.")
        if self._config.backfill_days < 1:
            raise ValueError("backfill_days must be >= 1.")

        self._identities = self._build_identity_graph()
        customer_map: dict[str, tuple[str, ...]] = {}
        card_map: dict[str, str] = {}
        for identity in self._identities:
            customer_map[identity.customer_id] = identity.cc_nums
            for cc_num in identity.cc_nums:
                card_map[cc_num] = identity.customer_id
        self._customer_card_map: Mapping[str, tuple[str, ...]] = MappingProxyType(customer_map)
        self._card_to_customer: Mapping[str, str] = MappingProxyType(card_map)

    @property
    def config(self) -> SimulatorConfig:
        """Return simulator configuration."""
        return self._config

    @property
    def customer_card_map(self) -> Mapping[str, tuple[str, ...]]:
        """Read-only mapping from customer_id to owned cc_num tuple."""
        return self._customer_card_map

    @property
    def card_to_customer(self) -> Mapping[str, str]:
        """Read-only mapping from cc_num to owning customer_id."""
        return self._card_to_customer

    def _build_identity_graph(self) -> tuple[CustomerIdentity, ...]:
        rng = np.random.default_rng(derive_seed(self._config.seed, "identity_graph"))
        identities: list[CustomerIdentity] = []
        card_counter = 0

        for idx in range(self._config.num_customers):
            customer_id = f"CUST-{idx:05d}"
            num_cards = int(rng.choice((1, 2, 3), p=(0.45, 0.40, 0.15)))
            cc_nums = tuple(f"40000000{card_counter + offset:08d}" for offset in range(num_cards))
            card_counter += num_cards

            age_years = int(rng.integers(21, 72))
            max_emp = max(1.0, float(age_years - 18))
            employment_years = float(
                np.round(np.clip(rng.gamma(shape=2.2, scale=3.2), 0.0, min(45.0, max_emp)), 2)
            )
            income_annual = float(np.round(np.exp(rng.normal(11.15, 0.48)), 2))
            home_ownership = str(rng.choice(HOME_OWNERSHIP_VALUES, p=_HOME_OWNERSHIP_PROBS))
            tenure_months = int(rng.integers(3, 180))
            home_lat = float(np.round(rng.uniform(25.0, 48.0), 5))
            home_lon = float(np.round(rng.uniform(-123.0, -71.0), 5))
            base_spend = float(np.round(np.clip(income_annual / 1200.0, 25.0, 450.0), 2))

            identities.append(
                CustomerIdentity(
                    customer_id=customer_id,
                    cc_nums=cc_nums,
                    age_years=age_years,
                    income_annual=income_annual,
                    employment_years=employment_years,
                    home_ownership=home_ownership,
                    tenure_months=tenure_months,
                    home_lat=home_lat,
                    home_lon=home_lon,
                    base_spend=base_spend,
                )
            )

        return tuple(identities)

    def _build_customer_profiles_df(self, snapshot_time: datetime) -> pd.DataFrame:
        ts_list = [snapshot_time] * len(self._identities)
        df = pd.DataFrame(
            {
                "customer_id": [c.customer_id for c in self._identities],
                "event_timestamp": to_utc_ns_series(ts_list),
                "age_years": np.array([c.age_years for c in self._identities], dtype=np.int64),
                "income_annual": np.array(
                    [c.income_annual for c in self._identities], dtype=np.float64
                ),
                "employment_years": np.array(
                    [c.employment_years for c in self._identities], dtype=np.float64
                ),
                "home_ownership": [c.home_ownership for c in self._identities],
                "tenure_months": np.array(
                    [c.tenure_months for c in self._identities], dtype=np.int64
                ),
                "num_active_cards": np.array(
                    [len(c.cc_nums) for c in self._identities], dtype=np.int64
                ),
            }
        )
        return df.loc[:, list(CUSTOMER_PROFILES_CONTRACT.all_columns())]

    def _generate_card_events_df(
        self,
        rng: np.random.Generator,
        *,
        window_start: datetime,
        total_seconds: int,
        min_offset: int,
        batch_id: str,
    ) -> pd.DataFrame:
        days = total_seconds / 86400.0
        n_card_events = max(
            1,
            int(
                rng.poisson(
                    self._config.num_customers * self._config.avg_card_events_per_day * days
                )
            ),
        )
        event_offsets = np.sort(rng.integers(min_offset, total_seconds + 1, size=n_card_events))
        event_ids: list[str] = []
        cc_nums: list[str] = []
        customer_ids: list[str] = []
        timestamps: list[datetime] = []
        amounts: list[float] = []
        latitudes: list[float] = []
        longitudes: list[float] = []

        for seq, offset_sec in enumerate(event_offsets):
            identity = self._identities[int(rng.integers(0, len(self._identities)))]
            cc_num = identity.cc_nums[int(rng.integers(0, len(identity.cc_nums)))]
            event_ts = window_start + timedelta(seconds=int(offset_sec))
            amount = float(
                np.round(np.clip(rng.lognormal(np.log(identity.base_spend), 0.65), 1.5, 9500.0), 2)
            )
            is_travel = bool(rng.random() < 0.08)
            lat_jitter = float(rng.normal(0.0, 2.5 if is_travel else 0.05))
            lon_jitter = float(rng.normal(0.0, 3.0 if is_travel else 0.05))

            event_ids.append(f"{batch_id}-EVT-{seq:06d}")
            cc_nums.append(cc_num)
            customer_ids.append(identity.customer_id)
            timestamps.append(event_ts)
            amounts.append(amount)
            latitudes.append(
                float(np.round(np.clip(identity.home_lat + lat_jitter, -89.9, 89.9), 5))
            )
            longitudes.append(
                float(np.round(np.clip(identity.home_lon + lon_jitter, -179.9, 179.9), 5))
            )

        card_events_df = pd.DataFrame(
            {
                "event_id": event_ids,
                "cc_num": cc_nums,
                "customer_id": customer_ids,
                "event_timestamp": to_utc_ns_series(timestamps),
                "amount": np.array(amounts, dtype=np.float64),
                "latitude": np.array(latitudes, dtype=np.float64),
                "longitude": np.array(longitudes, dtype=np.float64),
            }
        )
        return card_events_df.loc[:, list(RAW_CARD_EVENTS_COLUMNS)]

    def _generate_credit_applications_df(
        self,
        rng: np.random.Generator,
        *,
        window_start: datetime,
        total_seconds: int,
        min_offset: int,
        batch_id: str,
        simulate_drift: bool,
    ) -> pd.DataFrame:
        days = total_seconds / 86400.0
        n_apps = max(1, int(rng.poisson(self._config.avg_applications_per_day * days)))
        app_offsets = np.sort(rng.integers(min_offset, total_seconds + 1, size=n_apps))
        dti_shift = self._config.drift_dti_shift if simulate_drift else 0.0
        util_shift = self._config.drift_utilization_shift if simulate_drift else 0.0
        loan_scale = 1.20 if simulate_drift else 1.0

        app_ids: list[str] = []
        customer_ids: list[str] = []
        timestamps: list[datetime] = []
        loan_amounts: list[float] = []
        loan_terms: list[int] = []
        dti_ratios: list[float] = []
        delinquencies: list[int] = []
        utilization_ratios: list[float] = []
        pub_rec_flags: list[int] = []
        default_labels: list[int] = []

        for seq, offset_sec in enumerate(app_offsets):
            identity = self._identities[int(rng.integers(0, len(self._identities)))]
            event_ts = window_start + timedelta(seconds=int(offset_sec))

            base_dti = float(np.clip(rng.beta(2.2, 5.2) * 0.65, 0.02, 0.95))
            dti_ratio = float(np.round(np.clip(base_dti + dti_shift, 0.02, 1.50), 4))
            base_util = float(np.clip(rng.beta(2.0, 3.8), 0.01, 1.0))
            utilization_ratio = float(np.round(np.clip(base_util + util_shift, 0.01, 1.50), 4))
            existing_delinquencies = int(rng.poisson(0.35 + (0.25 if simulate_drift else 0.0)))
            pub_rec_flag = int(rng.random() < 0.08)
            loan_term_months = int(rng.choice(_LOAN_TERMS_MONTHS))
            loan_amount = float(
                np.round(
                    np.clip(
                        identity.income_annual * rng.uniform(0.10, 0.45) * loan_scale,
                        1000.0,
                        120000.0,
                    ),
                    2,
                )
            )

            income_norm = (identity.income_annual - 65000.0) / 35000.0
            logit = 4.2 * (
                -1.45
                + 3.1 * dti_ratio
                + 1.6 * utilization_ratio
                + 0.75 * existing_delinquencies
                + 0.90 * pub_rec_flag
                - 0.08 * income_norm
            )
            default_prob = 1.0 / (1.0 + float(np.exp(-logit)))
            default_label = int(rng.random() < default_prob)

            app_ids.append(f"{batch_id}-APP-{seq:06d}")
            customer_ids.append(identity.customer_id)
            timestamps.append(event_ts)
            loan_amounts.append(loan_amount)
            loan_terms.append(loan_term_months)
            dti_ratios.append(dti_ratio)
            delinquencies.append(existing_delinquencies)
            utilization_ratios.append(utilization_ratio)
            pub_rec_flags.append(pub_rec_flag)
            default_labels.append(default_label)

        apps_df = pd.DataFrame(
            {
                "application_id": app_ids,
                "customer_id": customer_ids,
                "event_timestamp": to_utc_ns_series(timestamps),
                "loan_amount": np.array(loan_amounts, dtype=np.float64),
                "loan_term_months": np.array(loan_terms, dtype=np.int64),
                "dti_ratio": np.array(dti_ratios, dtype=np.float64),
                "existing_delinquencies": np.array(delinquencies, dtype=np.int64),
                "utilization_ratio": np.array(utilization_ratios, dtype=np.float64),
                "pub_rec_flag": np.array(pub_rec_flags, dtype=np.int64),
                "default_label": np.array(default_labels, dtype=np.int64),
            }
        )
        return apps_df.loc[:, list(CREDIT_APPLICATIONS_CONTRACT.all_columns())]

    def _generate_window(
        self,
        *,
        window_start: datetime,
        window_end: datetime,
        inclusive_start: bool,
        simulate_drift: bool,
        batch_id: str,
        seed_tag: str,
    ) -> RawBankingBatch:
        rng = np.random.default_rng(
            derive_seed(self._config.seed, seed_tag, window_start.isoformat())
        )
        total_seconds = int((window_end - window_start).total_seconds())
        if total_seconds < 1:
            raise ValueError("Simulation window duration must be at least 1 second.")
        min_offset = 0 if inclusive_start else 1

        card_events_df = self._generate_card_events_df(
            rng,
            window_start=window_start,
            total_seconds=total_seconds,
            min_offset=min_offset,
            batch_id=batch_id,
        )
        apps_df = self._generate_credit_applications_df(
            rng,
            window_start=window_start,
            total_seconds=total_seconds,
            min_offset=min_offset,
            batch_id=batch_id,
            simulate_drift=simulate_drift,
        )
        profiles_ts = window_start if inclusive_start else window_end
        profiles_df = self._build_customer_profiles_df(profiles_ts)

        return RawBankingBatch(
            customer_profiles=profiles_df,
            card_events=card_events_df,
            credit_applications=apps_df,
            batch_id=batch_id,
            simulate_drift=simulate_drift,
        )

    def generate_backfill(self, *, end_time: datetime | None = None) -> RawBankingBatch:
        """Generate a deterministic 90-day (configurable) backfill batch ending at `end_time`."""
        resolved_end = (
            _DEFAULT_END_TIME if end_time is None else _ensure_utc(end_time, param_name="end_time")
        )
        window_start = resolved_end - timedelta(days=self._config.backfill_days)
        return self._generate_window(
            window_start=window_start,
            window_end=resolved_end,
            inclusive_start=True,
            simulate_drift=False,
            batch_id=f"backfill-{self._config.backfill_days}d",
            seed_tag="backfill",
        )

    def generate_incremental_batch(
        self,
        *,
        start_time: datetime,
        window_hours: int = 24,
        simulate_drift: bool = False,
        batch_seq: int = 1,
    ) -> RawBankingBatch:
        """Generate an incremental batch in (start_time, start_time + window_hours]."""
        if window_hours < 1:
            raise ValueError("window_hours must be >= 1.")
        if batch_seq < 1:
            raise ValueError("batch_seq must be >= 1.")

        resolved_start = _ensure_utc(start_time, param_name="start_time")
        window_end = resolved_start + timedelta(hours=window_hours)
        drift_tag = "drift" if simulate_drift else "nominal"
        return self._generate_window(
            window_start=resolved_start,
            window_end=window_end,
            inclusive_start=False,
            simulate_drift=simulate_drift,
            batch_id=f"inc-{batch_seq:04d}-{drift_tag}",
            seed_tag=f"inc-{batch_seq}",
        )
