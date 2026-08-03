"""
inference.py
=============
Loads a trained WorkloadTransformer checkpoint and turns the most recent
`lookback_window` observations for a set of functions into a ForecastTable
-- the sole artifact consumed by the RL scheduler.

Two forecasting entrypoints are provided:
  * `forecast()`            : one-shot rolling forecast over the full
                               configured horizon, autoregressive.
  * `rolling_forecast_step()`: advances the forecast by exactly one bucket
                               using newly arrived real data, for online/
                               streaming deployment where the scheduler
                               calls this repeatedly as time progresses.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from config import Config, ModelConfig
from forecast_table import FunctionForecast, ForecastTable
from preprocessing import FeatureScaler
from transformer_model import ForecastOutput, WorkloadTransformer


class WorkloadForecaster:
    """
    Production-facing wrapper around a trained model + fitted scaler.
    This is the class other services (or the RL scheduler process) import
    when they need forecasts -- it never exposes raw tensors.
    """

    def __init__(self, checkpoint_path: str, scaler_path: str, config: Config):
        self.config = config
        self.device = torch.device(config.train.device)

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model_config = ModelConfig(**checkpoint["model_config"])
        self.model = WorkloadTransformer(model_config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        scaler_blob = torch.load(scaler_path, map_location="cpu", weights_only=False)
        self.scaler = FeatureScaler(
            mean=np.asarray(scaler_blob["mean"]),
            std=np.asarray(scaler_blob["std"]),
            columns=list(scaler_blob["columns"]),
        )

        self.input_columns = config.data.input_feature_columns
        self.lookback = config.data.lookback_window

    # ------------------------------------------------------------------
    def _prepare_encoder_batch(
        self, history_by_function: Dict[str, pd.DataFrame]
    ) -> tuple[torch.Tensor, List[str]]:
        """
        history_by_function: {function_id: RAW (un-normalized) engineered
        feature DataFrame}, each with at least `lookback` most recent rows
        (typically the output of AlibabaTracePreprocessor.build_function_series).

        Returns a (batch, lookback, num_input_features) tensor plus the
        parallel list of function_ids, normalized with the SAME scaler
        statistics fit during training (critical: using fresh statistics
        here would make the model's learned scale meaningless).
        """
        function_ids: List[str] = []
        windows: List[np.ndarray] = []

        for function_id, df in history_by_function.items():
            if len(df) < self.lookback:
                # Not enough history yet for this function -- skip it
                # rather than padding with fabricated values, which could
                # mislead the scheduler with a false-confidence forecast.
                continue
            recent = df.iloc[-self.lookback :]
            raw = recent[self.input_columns].to_numpy(dtype=np.float32)
            normalized = self.scaler.transform(raw)
            windows.append(normalized)
            function_ids.append(function_id)

        if not windows:
            return torch.empty(0, self.lookback, len(self.input_columns)), []

        batch = torch.from_numpy(np.stack(windows, axis=0)).to(self.device)
        return batch, function_ids

    def _denormalize_output(self, output: ForecastOutput) -> Dict[str, np.ndarray]:
        """
        Model outputs are in normalized space for expected_requests and
        arrival_rate (regression heads trained against z-scored targets).
        sigma is a predicted standard deviation IN THAT SAME NORMALIZED
        SPACE, so to report it in real units we must rescale it by the
        original feature's std-dev (NOT re-center it -- sigma is a scale,
        not a location, so only multiplication by std applies, no mean
        subtraction). cold_start_probability is already a bona fide
        probability in [0, 1] and needs no inverse transform.
        """
        expected_requests = self.scaler.inverse_transform_column(
            output.expected_requests.cpu().numpy(), "request_count"
        )
        arrival_rate = self.scaler.inverse_transform_column(
            output.arrival_rate.cpu().numpy(), "arrival_rate"
        )
        sigma_scale = self.scaler.scale_of("request_count")
        sigma = output.sigma.cpu().numpy() * sigma_scale
        cold_start_probability = output.cold_start_probability.cpu().numpy()

        # Physical validity clamps: request counts and rates cannot be
        # negative even if normalization/rounding pushes a value slightly
        # below zero.
        expected_requests = np.clip(expected_requests, 0.0, None)
        arrival_rate = np.clip(arrival_rate, 0.0, None)
        sigma = np.clip(sigma, 1e-6, None)
        cold_start_probability = np.clip(cold_start_probability, 0.0, 1.0)

        return {
            "expected_requests": expected_requests,
            "arrival_rate": arrival_rate,
            "sigma": sigma,
            "cold_start_probability": cold_start_probability,
        }

    # ------------------------------------------------------------------
    @torch.no_grad()
    def forecast(
        self,
        history_by_function: Dict[str, pd.DataFrame],
        horizon: int | None = None,
    ) -> ForecastTable:
        """
        Produce a full ForecastTable for every function with sufficient
        history, over `horizon` future buckets (defaults to the
        configured forecast_horizon). This is the rolling forecast: the
        model generates all `horizon` steps autoregressively, each
        conditioned on its own prior predicted steps
        (see WorkloadTransformer.rolling_forecast).
        """
        horizon = horizon or self.config.data.forecast_horizon
        encoder_batch, function_ids = self._prepare_encoder_batch(history_by_function)

        table = ForecastTable()
        if not function_ids:
            return table

        output = self.model.rolling_forecast(encoder_batch, horizon=horizon)
        denorm = self._denormalize_output(output)

        for i, function_id in enumerate(function_ids):
            table.add(
                FunctionForecast(
                    function_id=function_id,
                    expected_requests=denorm["expected_requests"][i].tolist(),
                    arrival_rate=denorm["arrival_rate"][i].tolist(),
                    sigma=denorm["sigma"][i].tolist(),
                    cold_start_probability=denorm["cold_start_probability"][i].tolist(),
                )
            )
        return table

    def rolling_forecast_step(
        self, history_by_function: Dict[str, pd.DataFrame]
    ) -> ForecastTable:
        """
        Convenience alias for streaming deployments: callers are expected
        to append newly observed buckets to each function's history
        DataFrame as they arrive and re-invoke this method, which always
        re-forecasts the full configured horizon from the freshest
        `lookback_window` of real data. This "re-forecast from real data
        each tick" pattern avoids compounding autoregressive error across
        ticks, which pure step-by-step autoregression would accumulate.
        """
        return self.forecast(history_by_function)


if __name__ == "__main__":
    # Minimal smoke test: requires train_transformer.py to have been run
    # first so checkpoints/best.pt and checkpoints/scaler.pt exist.
    import os
    from preprocessing import AlibabaTracePreprocessor, generate_synthetic_trace

    config = Config()
    ckpt_dir = config.train.checkpoint_dir
    best_ckpt = os.path.join(ckpt_dir, "best.pt")
    scaler_ckpt = os.path.join(ckpt_dir, "scaler.pt")

    if not (os.path.exists(best_ckpt) and os.path.exists(scaler_ckpt)):
        raise FileNotFoundError(
            "No checkpoint found. Run train_transformer.py first to produce "
            f"{best_ckpt} and {scaler_ckpt}."
        )

    forecaster = WorkloadForecaster(best_ckpt, scaler_ckpt, config)

    preprocessor = AlibabaTracePreprocessor(config.data)
    raw_df = generate_synthetic_trace(num_functions=8, days=4, seed=config.train.seed)
    series_by_function = preprocessor.build_function_series(raw_df)

    forecast_table = forecaster.forecast(series_by_function)
    print(f"Forecasted {len(forecast_table)} functions.")
    for function_id in forecast_table.function_ids()[:3]:
        print(function_id, forecast_table[function_id].next_step())
