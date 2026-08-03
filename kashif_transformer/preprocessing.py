"""
preprocessing.py
=================
Turns raw Alibaba serverless invocation records into clean, normalized,
per-function multivariate time series ready for windowing in dataset.py.

Pipeline stages:
    1. Load raw event-level (or pre-aggregated) trace records.
    2. Resample each function's events into a fixed-frequency grid
       (request_count per bucket).
    3. Derive engineered features: arrival_rate, cold_start_label,
       cyclical time-of-day / day-of-week encodings.
    4. Fit per-feature normalization statistics on the TRAIN split only
       (to avoid leakage) and apply them to val/test.
    5. Chronologically split into train/val/test.

This module has zero knowledge of PyTorch, the model, or the scheduler --
its only job is producing clean pandas DataFrames / numpy arrays, which
keeps it independently testable and reusable outside the training loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import DataConfig


@dataclass
class FeatureScaler:
    """
    Per-column standardization (z-score) statistics.

    We store mean/std explicitly (rather than pickling sklearn's
    StandardScaler) so this class has no external dependency beyond numpy
    and can be trivially serialized alongside model checkpoints.
    """

    mean: np.ndarray  # shape (num_features,)
    std: np.ndarray  # shape (num_features,)
    columns: List[str]

    def transform(self, arr: np.ndarray) -> np.ndarray:
        return (arr - self.mean) / self.std

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        return arr * self.std + self.mean

    def inverse_transform_column(self, arr: np.ndarray, column: str) -> np.ndarray:
        """Inverse-transform a single-column array (e.g. a model output)."""
        idx = self.columns.index(column)
        return arr * self.std[idx] + self.mean[idx]

    def scale_of(self, column: str) -> float:
        """Return the std-dev scale for a column, used to rescale sigma."""
        idx = self.columns.index(column)
        return float(self.std[idx])


class AlibabaTracePreprocessor:
    """
    Loads and transforms raw Alibaba-style traces into model-ready,
    per-function time series with a fitted normalization scaler.
    """

    def __init__(self, config: DataConfig):
        self.config = config
        self.scaler: FeatureScaler | None = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load_raw_trace(self, path: str | None = None) -> pd.DataFrame:
        """
        Load raw invocation events. Expected minimal schema:
            function_id: str
            timestamp:   int (unix seconds) or ISO8601 string
            invocations: int, optional (defaults to 1, i.e. one row = one call)

        This is intentionally permissive about the exact Alibaba trace
        format (the public Alibaba FaaS traces ship as CSV with columns
        that vary slightly across releases) -- we only require the two
        core columns and synthesize the rest.
        """
        path = path or self.config.raw_trace_path
        df = pd.read_csv(path)

        if "function_id" not in df.columns:
            raise ValueError("Trace file must contain a 'function_id' column.")
        if "timestamp" not in df.columns:
            raise ValueError("Trace file must contain a 'timestamp' column.")

        # Accept either unix-seconds ints or ISO8601 strings.
        if np.issubdtype(df["timestamp"].dtype, np.number):
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
        else:
            df["timestamp"] = pd.to_datetime(df["timestamp"])

        if "invocations" not in df.columns:
            df["invocations"] = 1

        if "cold_start_flag" not in df.columns:
            df["cold_start_flag"] = np.nan  # signals "unknown, use gap heuristic"

        return df[["function_id", "timestamp", "invocations", "cold_start_flag"]]

    def load_huawei_trace(
        self,
        path: str | None = None,
        combine_cluster_and_func: bool | None = None,
        epoch_start: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """
        Load a Huawei serverless trace file (e.g. `day_00.csv`) with the
        schema:
            day, time, clusterName, funcName, userID, requestID,
            totalCost_cold_start, podAllocationCost, deployCodeCost,
            deployDependencyCost, schedulingCost, podID

        Each row is a single completed request (unlike a pre-aggregated
        count series), so `invocations` is simply 1 per row.

        function_id construction: `funcName` alone is not guaranteed
        globally unique -- the same numeric funcName can plausibly recur
        across different clusters in this trace format. We therefore
        default to `f"{clusterName}_{funcName}"` to keep functions from
        distinct clusters from being silently merged into one series.
        Set `combine_cluster_and_func=False` if you know funcName is
        already globally unique in your export.

        timestamp construction: the trace only gives `day` (integer day
        index) and `time` (seconds elapsed since that day's start). We
        map this onto an arbitrary absolute epoch (`epoch_start`) purely
        so pandas' `.resample()` machinery can operate on it -- only
        relative ordering/spacing matters for forecasting, not the actual
        calendar date.

        cold_start_flag construction: empirically, in this trace format
        `totalCost_cold_start == podAllocationCost + deployCodeCost +
        deployDependencyCost + schedulingCost` (verified against sample
        rows). `schedulingCost` is paid on every request regardless of
        warm/cold state, while `podAllocationCost` + `deployCodeCost` +
        `deployDependencyCost` are the costs of provisioning a fresh
        runtime -- they should be ~0 for a warm invocation that reuses an
        existing pod and clearly positive for a cold one. We use
        `(podAllocationCost + deployCodeCost + deployDependencyCost) >
        cold_start_cost_threshold` as a real, data-derived cold-start
        indicator per request, instead of the gap-based heuristic used
        for generic traces that lack cost breakdowns.
        """
        path = path or self.config.raw_trace_path
        combine = (
            combine_cluster_and_func
            if combine_cluster_and_func is not None
            else self.config.combine_cluster_and_func
        )
        epoch_start = epoch_start or pd.Timestamp("2024-01-01")

        df = pd.read_csv(path)

        required = {
            "day",
            "time",
            "clusterName",
            "funcName",
            "podAllocationCost",
            "deployCodeCost",
            "deployDependencyCost",
            "schedulingCost",
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Huawei trace file is missing expected columns: {missing}")

        out = pd.DataFrame()
        if combine:
            out["function_id"] = (
                df["clusterName"].astype(str) + "_" + df["funcName"].astype(str)
            )
        else:
            out["function_id"] = df["funcName"].astype(str)

        # day/time -> absolute (but arbitrary-epoch) timestamp, sortable and
        # resample()-able like any other pandas datetime index.
        elapsed_seconds = df["day"].astype(float) * 86400.0 + df["time"].astype(float)
        out["timestamp"] = epoch_start + pd.to_timedelta(elapsed_seconds, unit="s")

        out["invocations"] = 1

        cold_start_cost = (
            df["podAllocationCost"].fillna(0.0)
            + df["deployCodeCost"].fillna(0.0)
            + df["deployDependencyCost"].fillna(0.0)
        )
        out["cold_start_flag"] = (
            cold_start_cost > self.config.cold_start_cost_threshold
        ).astype(float)

        return out.sort_values("timestamp").reset_index(drop=True)

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------
    def _resample_function(self, group: pd.DataFrame) -> pd.DataFrame:
        """
        Resample a single function's raw events onto a fixed-frequency
        grid, computing request_count, arrival_rate, and cold_start_label.
        """
        indexed = group.set_index("timestamp")
        series = indexed["invocations"].resample(self.config.resample_freq).sum().fillna(0.0)
        out = series.to_frame("request_count")

        # Bucket width in seconds, used to convert counts -> a rate.
        bucket_seconds = pd.Timedelta(self.config.resample_freq).total_seconds()
        out["arrival_rate"] = out["request_count"] / bucket_seconds

        has_real_cold_start_data = (
            "cold_start_flag" in indexed.columns and indexed["cold_start_flag"].notna().any()
        )

        if has_real_cold_start_data:
            # Real per-request cold-start labels are available (e.g. from
            # load_huawei_trace's cost-based derivation). Aggregate to the
            # FRACTION of requests in each bucket that were cold starts --
            # a soft target in [0, 1] that is a strictly more informative
            # training signal for the cold_start_probability head than a
            # bucket-level binary flag would be, and BCE handles soft
            # targets natively.
            cold_start_events = (
                indexed["cold_start_flag"].fillna(0.0) * indexed["invocations"]
            )
            cold_start_sum = (
                cold_start_events.resample(self.config.resample_freq).sum().fillna(0.0)
            )
            safe_denominator = out["request_count"].replace(0.0, np.nan)
            out["cold_start_label"] = (cold_start_sum / safe_denominator).fillna(0.0)
        else:
            # Fallback for traces without a real cold-start signal: a
            # bucket is treated as a cold-start bucket if there was at
            # least one invocation AND the time since the previous
            # non-empty bucket exceeds the configured idle threshold. This
            # approximates "the runtime had to be re-provisioned" without
            # requiring per-request cost/lifecycle data.
            has_traffic = out["request_count"] > 0
            last_active_time = out.index.to_series().where(has_traffic).ffill()
            gap_seconds = (out.index.to_series() - last_active_time).dt.total_seconds()
            cold_start = (
                has_traffic & (gap_seconds > self.config.cold_start_gap_seconds)
            ).astype(float)
            first_active_idx = has_traffic.idxmax() if has_traffic.any() else None
            if first_active_idx is not None:
                cold_start.loc[first_active_idx] = 1.0
            out["cold_start_label"] = cold_start

        # Cyclical time encodings let the transformer exploit daily/weekly
        # seasonality without treating "hour 23" and "hour 0" as far apart.
        hours = out.index.hour + out.index.minute / 60.0
        dow = out.index.dayofweek
        out["hour_sin"] = np.sin(2 * math.pi * hours / 24.0)
        out["hour_cos"] = np.cos(2 * math.pi * hours / 24.0)
        out["dow_sin"] = np.sin(2 * math.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2 * math.pi * dow / 7.0)

        return out

    def build_function_series(self, raw_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Return {function_id: engineered_feature_dataframe}."""
        series_by_function: Dict[str, pd.DataFrame] = {}
        for function_id, group in raw_df.groupby("function_id"):
            series_by_function[str(function_id)] = self._resample_function(group)
        return series_by_function

    # ------------------------------------------------------------------
    # Splitting + normalization
    # ------------------------------------------------------------------
    def chronological_split(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split a single function's time series into train/val/test by time."""
        n = len(df)
        train_end = int(n * self.config.train_ratio)
        val_end = train_end + int(n * self.config.val_ratio)
        return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]

    def fit_scaler(self, train_frames: List[pd.DataFrame]) -> FeatureScaler:
        """
        Fit a global (shared-across-functions) scaler on the concatenated
        TRAIN portion of every function's series. A shared scaler is used
        rather than per-function scalers because (a) it lets the model
        generalize to functions with sparse training history, and (b) it
        keeps `forecast_table.py` / `inference.py` simple: one scaler object
        handles the whole deployment's functions.
        """
        columns = self.config.input_feature_columns
        stacked = pd.concat(train_frames, axis=0)[columns].to_numpy(dtype=np.float32)
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0)
        # Avoid div-by-zero for constant columns (e.g. an all-zero cold-start
        # column in a tiny synthetic dataset).
        std[std < 1e-6] = 1.0

        # cold_start_label is a binary indicator consumed downstream via a
        # sigmoid head + BCE loss, which expects values in [0, 1]. Every
        # other column is a genuine continuous feature that benefits from
        # z-score normalization. We therefore force this column's transform
        # to be a no-op (mean=0, std=1) rather than z-scoring it, so it
        # stays a clean 0/1 label all the way through the pipeline.
        if "cold_start_label" in columns:
            idx = columns.index("cold_start_label")
            mean[idx] = 0.0
            std[idx] = 1.0

        self.scaler = FeatureScaler(mean=mean, std=std, columns=columns)
        return self.scaler

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.scaler is None:
            raise RuntimeError("Scaler must be fit via fit_scaler() before normalize().")
        columns = self.config.input_feature_columns
        normalized = df.copy()
        normalized[columns] = self.scaler.transform(df[columns].to_numpy(dtype=np.float32))
        return normalized

    # ------------------------------------------------------------------
    # End-to-end convenience entrypoint
    # ------------------------------------------------------------------
    def prepare(
        self, raw_df: pd.DataFrame
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], FeatureScaler]:
        """
        Full pipeline: raw events -> per-function engineered series ->
        chronological split -> fitted+applied normalization.

        Returns (train_by_function, val_by_function, test_by_function, scaler),
        each dict keyed by function_id, values normalized feature frames.
        """
        series_by_function = self.build_function_series(raw_df)

        train_raw, val_raw, test_raw = {}, {}, {}
        for function_id, df in series_by_function.items():
            tr, va, te = self.chronological_split(df)
            # Skip functions without enough history to form even one window;
            # they simply won't contribute training examples.
            train_raw[function_id] = tr
            val_raw[function_id] = va
            test_raw[function_id] = te

        scaler = self.fit_scaler(
            [df for df in train_raw.values() if len(df) > 0]
        )

        train_norm = {fid: self.normalize(df) for fid, df in train_raw.items() if len(df) > 0}
        val_norm = {fid: self.normalize(df) for fid, df in val_raw.items() if len(df) > 0}
        test_norm = {fid: self.normalize(df) for fid, df in test_raw.items() if len(df) > 0}

        return train_norm, val_norm, test_norm, scaler


def generate_synthetic_trace(
    num_functions: int = 5,
    days: int = 3,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Generate a synthetic Alibaba-like invocation trace for local testing
    and demos when a real trace file isn't available. Each function gets
    a distinct diurnal Poisson arrival pattern plus noise, so the model
    has real seasonal structure to learn during smoke tests.

    This is NOT a placeholder for the real pipeline -- `load_raw_trace`
    remains the production entrypoint for actual Alibaba CSV files. This
    function exists purely so the rest of the codebase is runnable
    end-to-end without requiring the (large, external) real dataset.
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-01-01")
    n_seconds = days * 24 * 3600
    rows = []

    for f_idx in range(num_functions):
        function_id = f"func_{f_idx:03d}"
        base_rate = rng.uniform(0.05, 0.5)  # base calls/sec
        phase = rng.uniform(0, 2 * math.pi)
        t = np.arange(0, n_seconds, 5)  # event-check grid every 5s
        diurnal = 1.0 + 0.8 * np.sin(2 * math.pi * t / 86400.0 + phase)
        lam = np.clip(base_rate * diurnal, 0.001, None)
        events = rng.poisson(lam * 5)  # expected events per 5s tick
        for offset, count in zip(t, events):
            if count > 0:
                ts = start + pd.Timedelta(seconds=int(offset))
                rows.append((function_id, ts, int(count)))

    df = pd.DataFrame(rows, columns=["function_id", "timestamp", "invocations"])
    return df.sort_values("timestamp").reset_index(drop=True)