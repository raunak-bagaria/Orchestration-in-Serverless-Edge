"""
dataset.py
==========
Converts per-function normalized time-series DataFrames (from
preprocessing.py) into sliding-window (encoder_input, decoder_input,
decoder_target) tensor triples for supervised training with teacher
forcing.

Windowing scheme, per function series of length T:
    for start in range(0, T - lookback - horizon):
        encoder_input  = features[start : start+lookback]                (lookback, F_in)
        target_window  = targets [start+lookback : start+lookback+horizon] (horizon, F_tgt)
        decoder_input  = [start_token] + target_window[:-1]               (horizon, F_tgt)

`decoder_input` is the teacher-forcing sequence: at training time step k
the decoder is fed the GROUND-TRUTH target at step k-1 (not its own
previous prediction), which is the defining property of teacher forcing.
The `start_token` is the last observed value from the encoder window
(i.e. target features at t = lookback-1), a standard choice that gives
the decoder a sensible "current state" anchor instead of an arbitrary
learned embedding.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from config import DataConfig


class WorkloadWindowDataset(Dataset):
    """
    A flat, shuffle-safe dataset of sliding windows drawn from potentially
    many functions. Because each window is self-contained (no cross-window
    recurrent state), we can freely shuffle at the DataLoader level even
    though the underlying data is time series -- shuffling windows (not
    the underlying timestamps within a window) does not leak future
    information into the past for any individual training example.
    """

    def __init__(
        self,
        series_by_function: Dict[str, pd.DataFrame],
        config: DataConfig,
    ):
        self.config = config
        self.input_columns = config.input_feature_columns
        self.target_columns = config.target_feature_columns
        self.lookback = config.lookback_window
        self.horizon = config.forecast_horizon

        # Pre-materialize every window's numpy slices at construction time.
        # This trades memory for simplicity/speed (avoids re-slicing
        # DataFrames on every __getitem__ call during training).
        self._encoder_inputs: List[np.ndarray] = []
        self._decoder_inputs: List[np.ndarray] = []
        self._decoder_targets: List[np.ndarray] = []
        self._function_ids: List[str] = []

        for function_id, df in series_by_function.items():
            self._build_windows_for_function(function_id, df)

    def _build_windows_for_function(self, function_id: str, df: pd.DataFrame) -> None:
        feats = df[self.input_columns].to_numpy(dtype=np.float32)
        targets = df[self.target_columns].to_numpy(dtype=np.float32)
        total_len = len(df)
        span = self.lookback + self.horizon

        for start in range(0, total_len - span + 1):
            enc_end = start + self.lookback
            tgt_end = enc_end + self.horizon

            encoder_input = feats[start:enc_end]  # (lookback, F_in)
            target_window = targets[enc_end:tgt_end]  # (horizon, F_tgt)

            # Start token = last known ground-truth target values at the
            # final encoder timestep, giving the decoder a real "current
            # state" rather than a zero vector.
            start_token = targets[enc_end - 1 : enc_end]  # (1, F_tgt)
            decoder_input = np.concatenate(
                [start_token, target_window[:-1]], axis=0
            )  # (horizon, F_tgt), teacher-forced shift-by-one

            self._encoder_inputs.append(encoder_input)
            self._decoder_inputs.append(decoder_input)
            self._decoder_targets.append(target_window)
            self._function_ids.append(function_id)

    def __len__(self) -> int:
        return len(self._encoder_inputs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        return (
            torch.from_numpy(self._encoder_inputs[idx]),
            torch.from_numpy(self._decoder_inputs[idx]),
            torch.from_numpy(self._decoder_targets[idx]),
            self._function_ids[idx],
        )


def collate_windows(
    batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """
    All windows share fixed lookback/horizon length by construction, so
    collation is a plain stack -- no padding logic is needed. Keeping this
    as an explicit collate_fn (rather than relying on the default) makes
    the batch contract (including the parallel list of function_ids)
    explicit for readers of the training loop.
    """
    encoder_inputs, decoder_inputs, decoder_targets, function_ids = zip(*batch)
    return (
        torch.stack(encoder_inputs, dim=0),
        torch.stack(decoder_inputs, dim=0),
        torch.stack(decoder_targets, dim=0),
        list(function_ids),
    )


def build_dataloader(
    series_by_function: Dict[str, pd.DataFrame],
    config: DataConfig,
    shuffle: bool,
) -> DataLoader:
    """Convenience factory used identically by train/val/test splits."""
    dataset = WorkloadWindowDataset(series_by_function, config)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        collate_fn=collate_windows,
        drop_last=False,
    )
