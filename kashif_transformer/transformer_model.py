"""
transformer_model.py
=====================
The forecasting model itself: a standard Transformer encoder-decoder
(à la "Attention Is All You Need", adapted for continuous multivariate
time series rather than discrete tokens) plus four small output heads.

Design decisions:
  * Encoder-decoder (not encoder-only) because we need autoregressive,
    variable-length rolling forecasts at inference time, and teacher
    forcing at training time -- both map naturally onto a decoder with
    causal self-attention plus cross-attention into the encoded history.
  * Continuous inputs are projected into d_model via a Linear layer
    ("token embedding" for real-valued vectors instead of a lookup table).
  * Four output heads share the decoder's final hidden representation:
      - expected_requests : softplus  -> non-negative count
      - arrival_rate      : softplus  -> non-negative rate
      - sigma             : softplus + eps -> strictly positive std-dev,
                             consumed by the Gaussian NLL loss during
                             training so the model learns calibrated
                             uncertainty rather than sigma being a
                             hand-tuned constant.
      - cold_start_prob   : sigmoid   -> probability in (0, 1)
    Splitting into separate small Linear heads (rather than one big
    output layer sliced post-hoc) makes each head's activation function
    explicit and keeps the loss function in train_transformer.py simple.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from config import ModelConfig


@dataclass
class ForecastOutput:
    """Container for one forward pass's four prediction heads."""

    expected_requests: torch.Tensor  # (batch, horizon)
    arrival_rate: torch.Tensor  # (batch, horizon)
    sigma: torch.Tensor  # (batch, horizon)
    cold_start_probability: torch.Tensor  # (batch, horizon)


class PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding. Time series have a strong
    notion of relative order (unlike a bag of tokens), and the sinusoidal
    scheme generalizes to sequence lengths not seen during training
    (useful since rolling inference may use different horizon lengths
    than training windows), unlike a learned positional embedding table.
    """

    def __init__(self, d_model: int, max_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Registered as a buffer (not a parameter) so it moves with
        # .to(device) but is excluded from gradient updates / checkpoints'
        # optimizer state.
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class WorkloadTransformer(nn.Module):
    """
    Encoder-decoder transformer forecasting per-function serverless
    workload. Purposefully architecture-agnostic about *what* the
    functions represent -- it has no awareness of node topology or
    scheduling, per the component boundary described in the project spec.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # --- Input projections (continuous features -> d_model) ---
        self.encoder_input_proj = nn.Linear(config.num_input_features, config.d_model)
        self.decoder_input_proj = nn.Linear(config.num_target_features, config.d_model)

        self.positional_encoding = PositionalEncoding(
            d_model=config.d_model, max_len=config.max_seq_len, dropout=config.dropout
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.num_encoder_layers
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=config.num_decoder_layers
        )

        # --- Output heads ---
        self.head_expected_requests = nn.Linear(config.d_model, 1)
        self.head_arrival_rate = nn.Linear(config.d_model, 1)
        self.head_sigma = nn.Linear(config.d_model, 1)
        self.head_cold_start = nn.Linear(config.d_model, 1)

        self._sigma_eps = 1e-3  # floor so sigma can never collapse to exactly 0

    # ------------------------------------------------------------------
    @staticmethod
    def generate_causal_mask(size: int, device: torch.device) -> torch.Tensor:
        """
        Upper-triangular mask preventing the decoder from attending to
        future timesteps -- required for both teacher-forced training
        (so the model can't "cheat" by looking ahead within the target
        window) and autoregressive inference.
        """
        mask = torch.triu(torch.ones(size, size, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float("-inf"))

    def encode(self, encoder_input: torch.Tensor) -> torch.Tensor:
        """encoder_input: (batch, lookback, num_input_features)"""
        x = self.encoder_input_proj(encoder_input)
        x = self.positional_encoding(x)
        return self.encoder(x)  # (batch, lookback, d_model)

    def decode(
        self,
        decoder_input: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        decoder_input: (batch, horizon, num_target_features)
        memory: encoder output, (batch, lookback, d_model)
        Returns decoder hidden states (batch, horizon, d_model).
        """
        x = self.decoder_input_proj(decoder_input)
        x = self.positional_encoding(x)
        return self.decoder(tgt=x, memory=memory, tgt_mask=tgt_mask)

    def heads(self, decoder_hidden: torch.Tensor) -> ForecastOutput:
        """Apply the four output heads to decoder hidden states."""
        expected_requests = torch.nn.functional.softplus(
            self.head_expected_requests(decoder_hidden)
        ).squeeze(-1)
        arrival_rate = torch.nn.functional.softplus(
            self.head_arrival_rate(decoder_hidden)
        ).squeeze(-1)
        sigma = (
            torch.nn.functional.softplus(self.head_sigma(decoder_hidden)) + self._sigma_eps
        ).squeeze(-1)
        cold_start_probability = torch.sigmoid(self.head_cold_start(decoder_hidden)).squeeze(-1)

        return ForecastOutput(
            expected_requests=expected_requests,
            arrival_rate=arrival_rate,
            sigma=sigma,
            cold_start_probability=cold_start_probability,
        )

    def forward(
        self, encoder_input: torch.Tensor, decoder_input: torch.Tensor
    ) -> ForecastOutput:
        """
        Full teacher-forced forward pass used during training: the entire
        decoder_input sequence (ground-truth-shifted, see dataset.py) is
        fed at once under a causal mask, so every horizon step's loss can
        be computed in a single forward/backward pass instead of an
        explicit Python loop over timesteps.
        """
        memory = self.encode(encoder_input)
        horizon = decoder_input.size(1)
        tgt_mask = self.generate_causal_mask(horizon, decoder_input.device)
        decoder_hidden = self.decode(decoder_input, memory, tgt_mask=tgt_mask)
        return self.heads(decoder_hidden)

    @torch.no_grad()
    def rolling_forecast(
        self, encoder_input: torch.Tensor, horizon: int
    ) -> ForecastOutput:
        """
        Autoregressive inference: no ground truth is available for future
        steps, so at each step we feed the model's OWN previous prediction
        (expected_requests, arrival_rate, cold_start_probability) back in
        as the next decoder input. This is what "rolling forecast" means
        operationally -- the forecast horizon is generated one step at a
        time, each step conditioned on all prior predicted steps.

        encoder_input: (batch, lookback, num_input_features)
        Returns a ForecastOutput with each tensor shaped (batch, horizon).
        """
        self.eval()
        device = encoder_input.device
        batch_size = encoder_input.size(0)
        memory = self.encode(encoder_input)

        # Start token: for pure inference (no ground truth), we use zeros
        # as a neutral "no prior target" anchor. In practice `inference.py`
        # overrides this by calling `decode`/`heads` directly with the last
        # real observed values when they're available (see inference.py).
        current_input = torch.zeros(
            batch_size, 1, self.config.num_target_features, device=device
        )

        all_requests, all_rates, all_sigmas, all_cold_starts = [], [], [], []
        generated_targets = current_input  # will grow to (batch, t, F_tgt)

        for _ in range(horizon):
            tgt_mask = self.generate_causal_mask(generated_targets.size(1), device)
            decoder_hidden = self.decode(generated_targets, memory, tgt_mask=tgt_mask)
            step_output = self.heads(decoder_hidden[:, -1:, :])  # only need last step

            all_requests.append(step_output.expected_requests)
            all_rates.append(step_output.arrival_rate)
            all_sigmas.append(step_output.sigma)
            all_cold_starts.append(step_output.cold_start_probability)

            # Build the next decoder input token from this step's
            # predictions, in the same feature order as target_feature_columns
            # (request_count, arrival_rate, cold_start_label).
            next_token = torch.stack(
                [
                    step_output.expected_requests[:, -1],
                    step_output.arrival_rate[:, -1],
                    step_output.cold_start_probability[:, -1],
                ],
                dim=-1,
            ).unsqueeze(1)  # (batch, 1, F_tgt)
            generated_targets = torch.cat([generated_targets, next_token], dim=1)

        return ForecastOutput(
            expected_requests=torch.cat(all_requests, dim=1),
            arrival_rate=torch.cat(all_rates, dim=1),
            sigma=torch.cat(all_sigmas, dim=1),
            cold_start_probability=torch.cat(all_cold_starts, dim=1),
        )
