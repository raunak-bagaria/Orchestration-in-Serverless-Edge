"""
evaluate.py
===========
Standard point-forecast accuracy metrics (MAE, RMSE, MAPE), plus an
Evaluator that runs teacher-forced inference over a held-out test
DataLoader, inverse-transforms predictions back into real units (request
counts / rates), and reports per-target metrics.

Metrics are computed in REAL (denormalized) units rather than normalized
z-score space -- MAE/RMSE in z-score units are not interpretable to a
systems engineer reading a report, whereas "MAE = 2.3 requests/bucket" is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import Config
from preprocessing import FeatureScaler
from transformer_model import WorkloadTransformer


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mean_absolute_percentage_error(
    y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1.0
) -> float:
    """
    Standard MAPE, with an epsilon floor added to the denominator.
    Serverless request counts are frequently exactly 0 in a given bucket
    (idle functions), which makes textbook MAPE (dividing by y_true)
    blow up to infinity/undefined. Adding a small epsilon (default 1.0
    request) keeps the metric finite and interpretable while barely
    affecting buckets where y_true is already large.
    """
    denom = np.abs(y_true) + epsilon
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


@dataclass
class MetricSet:
    mae: float
    rmse: float
    mape: float

    def as_dict(self) -> Dict[str, float]:
        return {"mae": self.mae, "rmse": self.rmse, "mape": self.mape}


class Evaluator:
    """Runs a trained model over a DataLoader and reports MAE/RMSE/MAPE."""

    def __init__(self, model: WorkloadTransformer, scaler: FeatureScaler, config: Config):
        self.model = model
        self.scaler = scaler
        self.config = config
        self.device = torch.device(config.train.device)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, MetricSet]:
        """
        Evaluates with teacher forcing (i.e. using ground-truth decoder
        inputs, matching how the model was trained) so the reported
        metrics reflect the model's per-step predictive accuracy rather
        than confounding it with autoregressive error compounding. Use
        `inference.py`'s rolling_forecast for end-to-end deployment-style
        error measurement instead.
        """
        all_true_requests, all_pred_requests = [], []
        all_true_rate, all_pred_rate = [], []
        all_true_cold_start, all_pred_cold_start = [], []

        for encoder_input, decoder_input, decoder_target, _function_ids in dataloader:
            encoder_input = encoder_input.to(self.device)
            decoder_input = decoder_input.to(self.device)
            decoder_target = decoder_target.to(self.device)

            prediction = self.model(encoder_input, decoder_input)

            all_true_requests.append(decoder_target[..., 0].cpu().numpy())
            all_pred_requests.append(prediction.expected_requests.cpu().numpy())

            all_true_rate.append(decoder_target[..., 1].cpu().numpy())
            all_pred_rate.append(prediction.arrival_rate.cpu().numpy())

            all_true_cold_start.append(decoder_target[..., 2].cpu().numpy())
            all_pred_cold_start.append(prediction.cold_start_probability.cpu().numpy())

        true_requests = np.concatenate(all_true_requests, axis=0)
        pred_requests = np.concatenate(all_pred_requests, axis=0)
        true_rate = np.concatenate(all_true_rate, axis=0)
        pred_rate = np.concatenate(all_pred_rate, axis=0)
        true_cold_start = np.concatenate(all_true_cold_start, axis=0)
        pred_cold_start = np.concatenate(all_pred_cold_start, axis=0)

        # Inverse-transform request_count and arrival_rate back to real
        # units before computing metrics; cold_start_label was never
        # z-scored (see preprocessing.fit_scaler), so it's used as-is.
        true_requests_real = self.scaler.inverse_transform_column(true_requests, "request_count")
        pred_requests_real = self.scaler.inverse_transform_column(pred_requests, "request_count")
        true_rate_real = self.scaler.inverse_transform_column(true_rate, "arrival_rate")
        pred_rate_real = self.scaler.inverse_transform_column(pred_rate, "arrival_rate")

        results: Dict[str, MetricSet] = {
            "expected_requests": MetricSet(
                mae=mean_absolute_error(true_requests_real, pred_requests_real),
                rmse=root_mean_squared_error(true_requests_real, pred_requests_real),
                mape=mean_absolute_percentage_error(true_requests_real, pred_requests_real),
            ),
            "arrival_rate": MetricSet(
                mae=mean_absolute_error(true_rate_real, pred_rate_real),
                rmse=root_mean_squared_error(true_rate_real, pred_rate_real),
                mape=mean_absolute_percentage_error(true_rate_real, pred_rate_real),
            ),
            # Cold-start is a probability output; MAE/RMSE against the
            # binary label is still meaningful (a calibrated Brier-style
            # error), MAPE is omitted for the label itself since a binary
            # 0/1 target makes percentage error ill-defined even with an
            # epsilon floor. We report a classification-style error via
            # MAE/RMSE only.
            "cold_start_probability": MetricSet(
                mae=mean_absolute_error(true_cold_start, pred_cold_start),
                rmse=root_mean_squared_error(true_cold_start, pred_cold_start),
                mape=float("nan"),
            ),
        }
        return results

    @staticmethod
    def report(results: Dict[str, MetricSet]) -> str:
        lines = ["Evaluation results:"]
        for target_name, metrics in results.items():
            lines.append(
                f"  {target_name:28s} MAE={metrics.mae:.4f}  RMSE={metrics.rmse:.4f}  "
                f"MAPE={metrics.mape:.2f}%"
            )
        return "\n".join(lines)


if __name__ == "__main__":
    # Smoke test mirroring inference.py's demo: requires a checkpoint to
    # already exist (run train_transformer.py first).
    import os
    from dataset import build_dataloader
    from preprocessing import AlibabaTracePreprocessor, generate_synthetic_trace

    config = Config()
    ckpt_path = os.path.join(config.train.checkpoint_dir, "best.pt")
    scaler_path = os.path.join(config.train.checkpoint_dir, "scaler.pt")

    if not (os.path.exists(ckpt_path) and os.path.exists(scaler_path)):
        raise FileNotFoundError("Run train_transformer.py first to produce a checkpoint.")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    from config import ModelConfig

    model = WorkloadTransformer(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])

    scaler_blob = torch.load(scaler_path, map_location="cpu", weights_only=False)
    scaler = FeatureScaler(
        mean=np.asarray(scaler_blob["mean"]),
        std=np.asarray(scaler_blob["std"]),
        columns=list(scaler_blob["columns"]),
    )

    preprocessor = AlibabaTracePreprocessor(config.data)
    raw_df = generate_synthetic_trace(num_functions=8, days=4, seed=config.train.seed)
    _, _, test_series, _ = preprocessor.prepare(raw_df)
    test_loader = build_dataloader(test_series, config.data, shuffle=False)

    evaluator = Evaluator(model, scaler, config)
    results = evaluator.evaluate(test_loader)
    print(evaluator.report(results))
