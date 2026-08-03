"""
train_transformer.py
=====================
Trains WorkloadTransformer using teacher forcing.

Loss composition:
  * expected_requests + sigma -> Gaussian negative log-likelihood against
    the ground-truth request_count. This is the mechanism by which sigma
    becomes a *calibrated* uncertainty estimate rather than an arbitrary
    number: the model is penalized for being both wrong AND overconfident
    (small sigma with a large residual is heavily punished), and rewarded
    for widening sigma honestly when its point estimate is uncertain.
  * arrival_rate -> plain MSE against ground truth (a well-specified,
    homoscedastic regression target -- no separate uncertainty head was
    requested for it).
  * cold_start_probability -> binary cross-entropy against the binary
    cold_start_label target.

Teacher forcing: `decoder_input` (built in dataset.py) already contains
the ground-truth-shifted sequence, so a single forward pass with a causal
mask implements teacher forcing for the whole horizon at once -- no
Python-level loop over timesteps is needed during training (that pattern
is reserved for autoregressive inference in transformer_model.py).
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from dataset import build_dataloader
from preprocessing import AlibabaTracePreprocessor, generate_synthetic_trace
from transformer_model import ForecastOutput, WorkloadTransformer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def gaussian_nll_loss(
    target: torch.Tensor, mean: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """
    Negative log-likelihood of `target` under N(mean, sigma^2), averaged
    over all elements. Implemented explicitly (rather than solely relying
    on torch.nn.GaussianNLLLoss) so the exact formula is visible and the
    epsilon-floored `sigma` from the model's softplus head is used as-is.
    """
    variance = sigma ** 2
    nll = 0.5 * torch.log(2 * torch.pi * variance) + 0.5 * ((target - mean) ** 2) / variance
    return nll.mean()


class ForecasterTrainer:
    """Encapsulates model, optimizer, and the train/validate loop."""

    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.train.device)

        self.model = WorkloadTransformer(config.model).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.train.learning_rate,
            weight_decay=config.train.weight_decay,
        )
        self.bce_loss = nn.BCELoss()

        os.makedirs(config.train.checkpoint_dir, exist_ok=True)

    # ------------------------------------------------------------------
    def _compute_loss(
        self, prediction: ForecastOutput, target: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        target: (batch, horizon, num_target_features), column order matches
        DataConfig.target_feature_columns = [request_count, arrival_rate,
        cold_start_label].
        """
        target_requests = target[..., 0]
        target_rate = target[..., 1]
        target_cold_start = target[..., 2].clamp(0.0, 1.0)  # guard fp noise

        nll = gaussian_nll_loss(target_requests, prediction.expected_requests, prediction.sigma)
        rate_mse = torch.nn.functional.mse_loss(prediction.arrival_rate, target_rate)
        cold_start_bce = self.bce_loss(
            prediction.cold_start_probability.clamp(1e-6, 1 - 1e-6), target_cold_start
        )

        weights = self.config.train
        total = (
            weights.loss_weight_request_nll * nll
            + weights.loss_weight_arrival_rate * rate_mse
            + weights.loss_weight_cold_start * cold_start_bce
        )

        breakdown = {
            "loss_total": float(total.item()),
            "loss_request_nll": float(nll.item()),
            "loss_arrival_rate_mse": float(rate_mse.item()),
            "loss_cold_start_bce": float(cold_start_bce.item()),
        }
        return total, breakdown

    # ------------------------------------------------------------------
    def train_epoch(self, dataloader: DataLoader, epoch_idx: int) -> float:
        self.model.train()
        running_loss = 0.0
        num_batches = 0

        for step, (encoder_input, decoder_input, decoder_target, _function_ids) in enumerate(
            dataloader
        ):
            encoder_input = encoder_input.to(self.device)
            decoder_input = decoder_input.to(self.device)
            decoder_target = decoder_target.to(self.device)

            self.optimizer.zero_grad()
            # Pure teacher forcing (teacher_forcing_ratio == 1.0 by default):
            # decoder_input already IS the ground-truth-shifted sequence
            # constructed in dataset.py, so this single forward call trains
            # the whole horizon under teacher forcing in one shot.
            prediction = self.model(encoder_input, decoder_input)
            loss, breakdown = self._compute_loss(prediction, decoder_target)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.train.grad_clip_norm
            )
            self.optimizer.step()

            running_loss += breakdown["loss_total"]
            num_batches += 1

            if step % 100 == 0:
                logger.info(
                    "Epoch %d/%d | Step %d/%d | total=%.4f nll=%.4f rate_mse=%.4f cold_bce=%.4f",
                    epoch_idx,
                    self.config.train.epochs,
                    step,
                    len(dataloader),
                    breakdown["loss_total"],
                    breakdown["loss_request_nll"],
                    breakdown["loss_arrival_rate_mse"],
                    breakdown["loss_cold_start_bce"],
                )

        return running_loss / max(num_batches, 1)

    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> float:
        self.model.eval()
        running_loss = 0.0
        num_batches = 0
        for encoder_input, decoder_input, decoder_target, _function_ids in dataloader:
            encoder_input = encoder_input.to(self.device)
            decoder_input = decoder_input.to(self.device)
            decoder_target = decoder_target.to(self.device)

            prediction = self.model(encoder_input, decoder_input)
            _, breakdown = self._compute_loss(prediction, decoder_target)
            running_loss += breakdown["loss_total"]
            num_batches += 1
        return running_loss / max(num_batches, 1)

    # ------------------------------------------------------------------
    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> None:
        best_val_loss = float("inf")
        for epoch in range(1, self.config.train.epochs + 1):
            train_loss = self.train_epoch(train_loader, epoch)
            val_loss = self.validate(val_loader)
            logger.info(
                "epoch %d complete | train_loss=%.4f val_loss=%.4f", epoch, train_loss, val_loss
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint("best.pt")
            self.save_checkpoint("last.pt")

    def save_checkpoint(self, filename: str) -> None:
        path = os.path.join(self.config.train.checkpoint_dir, filename)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "model_config": asdict(self.config.model),
                "data_config": asdict(self.config.data),
            },
            path,
        )
        logger.info("saved checkpoint -> %s", path)


def main() -> None:
    """
    End-to-end runnable entrypoint. If `config.data.raw_trace_path` does
    not exist, falls back to a synthetic Alibaba-like trace so the full
    pipeline (preprocess -> window -> train -> checkpoint) is exercisable
    without requiring the real dataset to be present locally.
    """
    config = Config()
    torch.manual_seed(config.train.seed)

    preprocessor = AlibabaTracePreprocessor(config.data)

    if os.path.exists(config.data.raw_trace_path):
        if config.data.dataset_format == "huawei":
            raw_df = preprocessor.load_huawei_trace()
        else:
            raw_df = preprocessor.load_raw_trace()
        logger.info(
            "loaded real trace (%s format) from %s | %d rows, %d distinct functions",
            config.data.dataset_format,
            config.data.raw_trace_path,
            len(raw_df),
            raw_df["function_id"].nunique(),
        )
    else:
        logger.warning(
            "raw trace not found at %s; generating synthetic trace for a runnable demo",
            config.data.raw_trace_path,
        )
        raw_df = generate_synthetic_trace(num_functions=8, days=4, seed=config.train.seed)

    train_series, val_series, test_series, scaler = preprocessor.prepare(raw_df)

    # Persist the scaler alongside checkpoints -- inference.py needs the
    # exact same normalization statistics to interpret model outputs.
    os.makedirs(config.train.checkpoint_dir, exist_ok=True)
    torch.save(
        {"mean": scaler.mean, "std": scaler.std, "columns": scaler.columns},
        os.path.join(config.train.checkpoint_dir, "scaler.pt"),
    )

    train_loader = build_dataloader(train_series, config.data, shuffle=True)
    val_loader = build_dataloader(val_series, config.data, shuffle=False)

    logger.info(
        "dataset sizes | train_windows=%d val_windows=%d",
        len(train_loader.dataset),
        len(val_loader.dataset),
    )

    trainer = ForecasterTrainer(config)
    trainer.fit(train_loader, val_loader)


if __name__ == "__main__":
    main()