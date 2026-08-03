"""
Serverless Workload Forecaster using AutoTransformer (GluonTS/Chronos)
======================================================================
Pipeline:
  1. Load & aggregate R5 Excel parts into per-function minute-level request counts
  2. Train/fine-tune an AutoTransformer (or Chronos-T5 as drop-in) on the time series
  3. Forecast next N minutes: predicted requests + sigma (uncertainty)
  4. Compute Cold Start Risk: P(predicted_load > warm_capacity_per_node)

Usage:
    python pipeline.py --data_dir ./data/R5 --output_dir ./output
"""

import argparse
import logging
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 1. DATA LOADING & AGGREGATION
# ─────────────────────────────────────────────

def load_r5_parts(data_dir: str, max_files: int = None) -> pd.DataFrame:
    """Load all Excel parts from R5 directory and concatenate."""
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("*.xlsx")) + sorted(data_dir.glob("*.xls"))
    if not files:
        # Also try CSV (some datasets ship as CSV despite being called Excel)
        files = sorted(data_dir.glob("*.csv"))
    
    if not files:
        raise FileNotFoundError(f"No Excel/CSV files found in {data_dir}")
    
    if max_files:
        files = files[:max_files]
    
    log.info(f"Loading {len(files)} files from {data_dir}...")
    
    dfs = []
    for i, f in enumerate(files):
        try:
            if f.suffix in (".xlsx", ".xls"):
                df = pd.read_excel(f)
            else:
                df = pd.read_csv(f)  # TSV common in trace datasets
            dfs.append(df)
            if (i + 1) % 20 == 0:
                log.info(f"  Loaded {i+1}/{len(files)} files...")
        except Exception as e:
            log.warning(f"  Skipping {f.name}: {e}")
    
    if not dfs:
        raise ValueError("No files could be loaded.")
    
    combined = pd.concat(dfs, ignore_index=True)
    log.info(f"Total rows loaded: {len(combined):,}")
    return combined


def aggregate_to_timeseries(
    df: pd.DataFrame,
    time_col: str = "time_worker",
    func_col: str = "funcName",
    freq_seconds: int = 60,
    top_n_funcs: int = 20,
) -> pd.DataFrame:
    """
    Aggregate raw request rows into per-function per-minute request counts.
    
    Returns a wide DataFrame: index=time_bucket, columns=funcName
    """
    log.info("Aggregating to time series...")
    
    # Create time buckets
    df = df.copy()
    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df = df.dropna(subset=[time_col])
    
    df["time_bucket"] = (df[time_col] // freq_seconds).astype(int)
    
    # Focus on top-N most active functions to keep it tractable
    top_funcs = df[func_col].value_counts().head(top_n_funcs).index.tolist()
    df = df[df[func_col].isin(top_funcs)]
    
    # Count requests per (time_bucket, func)
    counts = (
        df.groupby(["time_bucket", func_col])
        .size()
        .reset_index(name="requests")
    )
    
    # Pivot to wide format
    wide = counts.pivot(index="time_bucket", columns=func_col, values="requests").fillna(0)
    wide.index = pd.to_datetime(wide.index, unit="s", origin="unix")
    wide = wide.sort_index()
    wide.index.name = "timestamp"
    
    log.info(f"Time series shape: {wide.shape} ({wide.shape[0]} minutes × {wide.shape[1]} functions)")
    return wide


# ─────────────────────────────────────────────
# 2. MODEL TRAINING (AutoTransformer / Chronos)
# ─────────────────────────────────────────────

def build_gluonts_datasets(ts_wide: pd.DataFrame, train_frac: float = 0.8):
    """Convert wide DataFrame to GluonTS ListDataset."""
    try:
        from gluonts.dataset.common import ListDataset
    except ImportError:
        raise ImportError("pip install gluonts")
    
    n = len(ts_wide)
    train_len = int(n * train_frac)
    
    train_entries, test_entries = [], []
    
    for col in ts_wide.columns:
        series = ts_wide[col].values.astype(float)
        start = ts_wide.index[0]
        
        train_entries.append({
            "target": series[:train_len],
            "start": start,
            "item_id": str(col),
        })
        test_entries.append({
            "target": series,
            "start": start,
            "item_id": str(col),
        })
    
    freq = pd.infer_freq(ts_wide.index) or "T"
    
    train_ds = ListDataset(train_entries, freq=freq)
    test_ds  = ListDataset(test_entries,  freq=freq)
    return train_ds, test_ds, freq


def train_autotransformer(
    train_ds,
    freq: str,
    prediction_length: int = 30,
    epochs: int = 20,
    num_cells: int = 64,
    num_heads: int = 4,
    dropout: float = 0.1,
) -> object:
    """
    Train AutoTransformer from GluonTS (pts / autogluon-timeseries).
    Falls back to Transformer if AutoTransformer unavailable.
    """
    try:
        # Try AutoGluon TimeSeriesPredictor (wraps Transformer + AutoML)
        from autogluon.timeseries import TimeSeriesPredictor, TimeSeriesDataFrame
        log.info("Using AutoGluon TimeSeriesPredictor (AutoTransformer)...")
        
        # We'll pass a TimeSeriesDataFrame
        frames = []
        for item in train_ds:
            item_id = item["item_id"]
            start = item["start"]
            target = item["target"]
            idx = pd.date_range(start=start.to_timestamp(), periods=len(target), freq=freq)
            tmp = pd.DataFrame({"timestamp": idx, "target": target, "item_id": item_id})
            frames.append(tmp)
        
        tsdf = TimeSeriesDataFrame.from_data_frame(
            pd.concat(frames, ignore_index=True),
            id_column="item_id",
            timestamp_column="timestamp",
        )
        
        predictor = TimeSeriesPredictor(
            prediction_length=prediction_length,
            freq=freq,
            target="target",
            eval_metric="MASE",
        )
        predictor.fit(
            tsdf,
            presets="medium_quality",
            time_limit=600,  # 10 min cap
        )
        return ("autogluon", predictor, freq)
    
    except ImportError:
        pass
    
    try:
        # Fall back to GluonTS Transformer
        from gluonts.model.transformer import TransformerEstimator
        from gluonts.mx import Trainer
        
        log.info("Using GluonTS TransformerEstimator (MXNet backend)...")
        
        estimator = TransformerEstimator(
            freq=freq,
            prediction_length=prediction_length,
            d_model=num_cells,
            num_heads=num_heads,
            dropout_rate=dropout,
            trainer=Trainer(epochs=epochs, learning_rate=1e-3),
        )
        predictor = estimator.train(train_ds)
        return ("gluonts_transformer", predictor, freq)
    
    except ImportError:
        pass
    
    # Final fallback: Chronos-T5 (zero-shot, no training needed)
    try:
        import torch
        from chronos import ChronosPipeline
        
        log.info("Using Chronos-T5 (zero-shot pretrained)...")
        pipeline = ChronosPipeline.from_pretrained(
            "amazon/chronos-t5-small",
            device_map="cpu",
            torch_dtype=torch.float32,
        )
        return ("chronos", pipeline, freq)
    
    except ImportError:
        raise ImportError(
            "No supported model backend found. Install one of:\n"
            "  pip install autogluon.timeseries\n"
            "  pip install gluonts mxnet\n"
            "  pip install chronos-forecasting"
        )


def generate_forecasts(
    model_info: tuple,
    ts_wide: pd.DataFrame,
    prediction_length: int = 30,
    num_samples: int = 200,
) -> dict:
    """
    Generate probabilistic forecasts.
    Returns dict: {func_name: {"mean": array, "std": array, "quantiles": dict}}
    """
    backend, model, freq = model_info
    results = {}
    
    if backend == "chronos":
        import torch
        log.info(f"Generating Chronos forecasts for {len(ts_wide.columns)} functions...")
        
        for col in ts_wide.columns:
            context = torch.tensor(ts_wide[col].values[-512:], dtype=torch.float32).unsqueeze(0)
            forecast = model.predict(
                context,
                prediction_length=prediction_length,
                num_samples=num_samples,
            )
            samples = forecast[0].numpy()  # shape: (num_samples, prediction_length)
            results[str(col)] = {
                "mean": samples.mean(axis=0),
                "std":  samples.std(axis=0),
                "quantiles": {
                    "q10": np.percentile(samples, 10, axis=0),
                    "q50": np.percentile(samples, 50, axis=0),
                    "q90": np.percentile(samples, 90, axis=0),
                },
                "samples": samples,
            }
    
    elif backend == "gluonts_transformer":
        from gluonts.dataset.common import ListDataset
        from gluonts.evaluation.backtest import make_evaluation_predictions
        import itertools
        
        log.info("Generating GluonTS forecasts...")
        
        entries = []
        for col in ts_wide.columns:
            entries.append({
                "target": ts_wide[col].values.astype(float),
                "start": ts_wide.index[0],
                "item_id": str(col),
            })
        test_ds = ListDataset(entries, freq=freq)
        
        forecast_it, _ = make_evaluation_predictions(
            dataset=test_ds,
            predictor=model,
            num_samples=num_samples,
        )
        
        for col, fc in zip(ts_wide.columns, forecast_it):
            samples = fc.samples  # (num_samples, prediction_length)
            results[str(col)] = {
                "mean": samples.mean(axis=0),
                "std":  samples.std(axis=0),
                "quantiles": {
                    "q10": np.percentile(samples, 10, axis=0),
                    "q50": np.percentile(samples, 50, axis=0),
                    "q90": np.percentile(samples, 90, axis=0),
                },
                "samples": samples,
            }
    
    elif backend == "autogluon":
        from autogluon.timeseries import TimeSeriesDataFrame
        
        log.info("Generating AutoGluon forecasts...")
        
        frames = []
        for col in ts_wide.columns:
            idx = ts_wide.index
            tmp = pd.DataFrame({
                "timestamp": idx,
                "target": ts_wide[col].values,
                "item_id": str(col),
            })
            frames.append(tmp)
        
        tsdf = TimeSeriesDataFrame.from_data_frame(
            pd.concat(frames, ignore_index=True),
            id_column="item_id",
            timestamp_column="timestamp",
        )
        preds = model.predict(tsdf)
        
        for col in ts_wide.columns:
            fc = preds.loc[str(col)]
            results[str(col)] = {
                "mean": fc["mean"].values,
                "std":  (fc["0.9"] - fc["0.1"]).values / (2 * 1.28),  # approx sigma
                "quantiles": {
                    "q10": fc["0.1"].values,
                    "q50": fc["0.5"].values,
                    "q90": fc["0.9"].values,
                },
                "samples": None,
            }
    
    return results


# ─────────────────────────────────────────────
# 3. COLD START RISK
# ─────────────────────────────────────────────

def compute_cold_start_risk(
    forecasts: dict,
    ts_wide: pd.DataFrame,
    warm_capacity_per_node: float = None,
    cold_start_threshold_pct: float = 0.9,
) -> pd.DataFrame:
    """
    Estimate P(predicted_requests > warm_capacity_per_node) for each function × time step.
    
    warm_capacity_per_node: If None, estimated as the 90th percentile of recent observed load
                            per active pod (a reasonable proxy for "what the current warm pool
                            can serve before triggering a cold start").
    
    Returns a DataFrame with columns:
        func, t_step, mean_requests, sigma, warm_capacity, cold_start_risk_pct
    """
    from scipy.stats import norm
    
    records = []
    
    for func_name, fc in forecasts.items():
        mean = fc["mean"]
        std  = np.maximum(fc["std"], 1e-6)  # avoid zero sigma
        
        # Estimate warm capacity: use recent history tail
        if warm_capacity_per_node is None:
            recent = ts_wide[int(func_name)].values[-60:] if int(func_name) in ts_wide.columns else ts_wide.iloc[-60:, 0].values
            capacity = np.percentile(recent[recent > 0], cold_start_threshold_pct * 100) if recent.max() > 0 else 10.0
        else:
            capacity = warm_capacity_per_node
        
        # P(X > capacity) where X ~ N(mean, std)
        risk = 1.0 - norm.cdf(capacity, loc=mean, scale=std)
        
        for t, (m, s, r) in enumerate(zip(mean, std, risk)):
            records.append({
                "func": func_name,
                "t_step": t + 1,
                "mean_requests": max(0.0, m),
                "sigma": s,
                "warm_capacity": capacity,
                "cold_start_risk_pct": float(np.clip(r * 100, 0, 100)),
            })
    
    return pd.DataFrame(records)


# ─────────────────────────────────────────────
# 4. OUTPUT & SUMMARY
# ─────────────────────────────────────────────

def save_outputs(
    risk_df: pd.DataFrame,
    forecasts: dict,
    ts_wide: pd.DataFrame,
    output_dir: str,
    prediction_length: int,
    freq: str,
):
    """Save forecast + risk tables and a summary CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Full risk table
    risk_path = output_dir / "cold_start_risk.csv"
    risk_df.to_csv(risk_path, index=False)
    log.info(f"Saved cold start risk table → {risk_path}")
    
    # Per-function forecast summary (mean ± sigma for each step)
    summary_rows = []
    for func_name, fc in forecasts.items():
        last_ts = ts_wide.index[-1]
        future_idx = pd.date_range(start=last_ts, periods=prediction_length + 1, freq=freq)[1:]
        for t, (ts, m, s) in enumerate(zip(future_idx, fc["mean"], fc["std"])):
            summary_rows.append({
                "func": func_name,
                "forecast_time": ts,
                "expected_requests": max(0.0, float(m)),
                "sigma": float(s),
                "ci_lower_95": max(0.0, float(m - 1.96 * s)),
                "ci_upper_95": max(0.0, float(m + 1.96 * s)),
            })
    
    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_dir / "forecast_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    log.info(f"Saved forecast summary → {summary_path}")
    
    # High-risk alerts (risk > 50%)
    high_risk = risk_df[risk_df["cold_start_risk_pct"] > 50].sort_values("cold_start_risk_pct", ascending=False)
    alerts_path = output_dir / "cold_start_alerts.csv"
    high_risk.to_csv(alerts_path, index=False)
    log.info(f"Saved {len(high_risk)} high-risk alerts → {alerts_path}")
    
    return summary_df, high_risk


def print_report(summary_df: pd.DataFrame, risk_df: pd.DataFrame):
    """Print a human-readable summary to stdout."""
    print("\n" + "=" * 70)
    print("  SERVERLESS WORKLOAD FORECAST REPORT")
    print("=" * 70)
    
    print(f"\n📊 Functions forecasted : {risk_df['func'].nunique()}")
    print(f"   Forecast horizon    : {risk_df['t_step'].max()} minutes")
    
    # Per-function first-step forecast
    first_step = risk_df[risk_df["t_step"] == 1].sort_values("cold_start_risk_pct", ascending=False)
    
    print("\n┌─────────────┬──────────────────┬──────────┬───────────────────┬────────────────────┐")
    print("│ Function    │ Expected Requests│  Sigma   │ Warm Capacity     │ Cold Start Risk %  │")
    print("├─────────────┼──────────────────┼──────────┼───────────────────┼────────────────────┤")
    for _, row in first_step.iterrows():
        risk_bar = "🔴" if row.cold_start_risk_pct > 75 else ("🟡" if row.cold_start_risk_pct > 40 else "🟢")
        print(
            f"│ {str(row['func']):11s} │ "
            f"{row.mean_requests:>16.1f} │ "
            f"{row.sigma:>8.2f} │ "
            f"{row.warm_capacity:>17.1f} │ "
            f"{risk_bar} {row.cold_start_risk_pct:>15.1f}% │"
        )
    print("└─────────────┴──────────────────┴──────────┴───────────────────┴────────────────────┘")
    
    high = first_step[first_step.cold_start_risk_pct > 50]
    if len(high):
        print(f"\n⚠️  {len(high)} function(s) have >50% cold start risk in the next minute!")
        print("   Consider pre-warming pods for:", ", ".join(high["func"].astype(str).tolist()))
    else:
        print("\n✅  No functions are at high cold start risk in the next time window.")
    
    print("\n" + "=" * 70 + "\n")


# ─────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Serverless Workload Forecaster")
    parser.add_argument("--data_dir",           default="./data/R5",  help="Directory with R5 Excel parts")
    parser.add_argument("--output_dir",         default="./output",   help="Directory for output files")
    parser.add_argument("--max_files",          type=int, default=None, help="Cap number of files (for quick test)")
    parser.add_argument("--top_n_funcs",        type=int, default=20,  help="Top N functions to model")
    parser.add_argument("--freq_seconds",       type=int, default=60,  help="Aggregation bucket size in seconds")
    parser.add_argument("--prediction_length",  type=int, default=30,  help="Minutes to forecast ahead")
    parser.add_argument("--epochs",             type=int, default=20,  help="Training epochs (GluonTS)")
    parser.add_argument("--num_samples",        type=int, default=200, help="MC samples for uncertainty")
    parser.add_argument("--warm_capacity",      type=float, default=None,
                        help="Override warm capacity per node (requests/min). Default: auto-estimated.")
    args = parser.parse_args()
    
    # Step 1: Load data
    raw = load_r5_parts(args.data_dir, max_files=args.max_files)
    
    # Step 2: Aggregate
    ts_wide = aggregate_to_timeseries(
        raw,
        freq_seconds=args.freq_seconds,
        top_n_funcs=args.top_n_funcs,
    )
    ts_wide.to_csv(Path(args.output_dir) / "timeseries_agg.csv" if Path(args.output_dir).exists()
                   else "timeseries_agg.csv")
    
    # Step 3: Build datasets + train
    train_ds, test_ds, freq = build_gluonts_datasets(ts_wide)
    model_info = train_autotransformer(
        train_ds,
        freq=freq,
        prediction_length=args.prediction_length,
        epochs=args.epochs,
    )
    
    # Step 4: Generate forecasts
    forecasts = generate_forecasts(
        model_info,
        ts_wide,
        prediction_length=args.prediction_length,
        num_samples=args.num_samples,
    )
    
    # Step 5: Cold start risk
    risk_df = compute_cold_start_risk(
        forecasts,
        ts_wide,
        warm_capacity_per_node=args.warm_capacity,
    )
    
    # Step 6: Save & report
    summary_df, alerts = save_outputs(
        risk_df, forecasts, ts_wide, args.output_dir, args.prediction_length, freq
    )
    print_report(summary_df, risk_df)


if __name__ == "__main__":
    main()