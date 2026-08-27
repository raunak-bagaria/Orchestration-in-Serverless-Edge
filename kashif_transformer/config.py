"""
config.py
=========
Centralized configuration for the workload forecaster.

Design decision: we use dataclasses (rather than a raw dict or argparse
namespace) so that every downstream module gets static typing, IDE
autocomplete, and a single source of truth for shapes/dimensions that
must stay consistent between preprocessing, the dataset, and the model
(e.g. `num_input_features` must match the tensor width produced by
`preprocessing.py` and consumed by `transformer_model.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import torch


@dataclass
class DataConfig:
    """Controls how raw Alibaba trace rows become model-ready tensors."""

    # Path to the raw trace CSV. Defaults to the Huawei serverless trace
    # (day_00.csv: day, time, clusterName, funcName, userID, requestID,
    # totalCost_cold_start, podAllocationCost, deployCodeCost,
    # deployDependencyCost, schedulingCost, podID). Point this at a
    # different file (and set `dataset_format` accordingly) to switch
    # datasets without touching any other module.
    raw_trace_path: str = r"D:\VAMOS_CAPSTONE_SEM_7\Orchestration-in-Serverless-Edge\data\huawei-data\day_00.csv"

    # Which loader in preprocessing.py to use: "huawei" calls
    # `load_huawei_trace`, "generic" calls `load_raw_trace` (expects a
    # pre-shaped function_id/timestamp/invocations CSV).
    dataset_format: str = "huawei"

    # Huawei-trace-specific: whether to build function_id as
    # f"{clusterName}_{funcName}" (True, default -- safer, avoids merging
    # same-numbered functions across different clusters) or funcName alone.
    combine_cluster_and_func: bool = True

    # Huawei-trace-specific: a request is labeled a cold start if
    # (podAllocationCost + deployCodeCost + deployDependencyCost) exceeds
    # this threshold. These three cost components are ~0 for a warm
    # invocation reusing an existing pod and clearly positive when a new
    # pod/runtime had to be provisioned. See load_huawei_trace's docstring
    # for the empirical justification.
    cold_start_cost_threshold: float = 1e-6

    # Frequency at which we bucket raw invocation events into a regular time
    # series (pandas offset alias). Alibaba's public traces are typically
    # sampled at minute granularity, so we default to that.
    resample_freq: str = "1min"

    # Number of historical timesteps fed into the encoder.
    lookback_window: int = 60

    # Number of future timesteps the decoder must predict.
    forecast_horizon: int = 15

    # A function is labeled "cold start" for a bucket if the gap since its
    # previous invocation exceeds this many seconds. This mirrors the
    # common serverless definition of a cold start (container had to be
    # re-provisioned because it was idle past the keep-alive window).
    cold_start_gap_seconds: float = 300.0

    # Chronological split ratios (train comes first in time, then val, then
    # test) -- time series must NEVER be shuffled across the split boundary
    # or we leak future information into training.
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    # test_ratio is implicit: 1 - train_ratio - val_ratio

    # Names of raw/engineered feature columns fed to the ENCODER (multivariate
    # input). Order matters: this defines tensor column order everywhere.
    input_feature_columns: List[str] = field(
        default_factory=lambda: [
            "request_count",
            "arrival_rate",
            "cold_start_label",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
        ]
    )

    # Names of columns the DECODER must predict. Sigma is intentionally
    # excluded here: it is not an observed label, it is learned implicitly
    # via the Gaussian negative-log-likelihood loss on `request_count`.
    target_feature_columns: List[str] = field(
        default_factory=lambda: [
            "request_count",
            "arrival_rate",
            "cold_start_label",
        ]
    )

    batch_size: int = 64
    num_workers: int = 2

    @property
    def num_input_features(self) -> int:
        return len(self.input_feature_columns)

    @property
    def num_target_features(self) -> int:
        return len(self.target_feature_columns)


@dataclass
class ModelConfig:
    """Transformer architecture hyperparameters."""

    d_model: int = 64
    nhead: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.1

    # Upper bound on sequence length for positional encoding; must be >=
    # lookback_window and >= forecast_horizon + 1 (the +1 accounts for the
    # start token prepended to the teacher-forced decoder input).
    max_seq_len: int = 512

    # These are filled in at model-build time from DataConfig so that the
    # model and data pipeline can never silently disagree on tensor width.
    num_input_features: int = 7
    num_target_features: int = 3


@dataclass
class TrainConfig:
    """Optimization / training-loop hyperparameters."""

    epochs: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0

    # Loss term weights. Gaussian NLL already captures scale for
    # request_count+sigma, so it gets weight 1.0; the auxiliary heads are
    # weighted down slightly so they don't dominate early training.
    loss_weight_request_nll: float = 1.0
    loss_weight_arrival_rate: float = 0.5
    loss_weight_cold_start: float = 0.5

    # Probability of feeding the model's own previous prediction instead of
    # the ground-truth token during training (scheduled sampling). 0.0 means
    # pure teacher forcing, as required by the spec; kept configurable for
    # future curriculum experiments without touching the training loop.
    teacher_forcing_ratio: float = 1.0

    checkpoint_dir: str = "checkpoints"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    log_every_n_steps: int = 50
    seed: int = 42


@dataclass
class Config:
    """Top-level container bundling the three sub-configs."""

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        # Keep ModelConfig's feature dimensions in sync with DataConfig so
        # a mismatched manual edit can't silently corrupt shapes.
        self.model.num_input_features = self.data.num_input_features
        self.model.num_target_features = self.data.num_target_features
        self.model.max_seq_len = max(
            self.model.max_seq_len,
            self.data.lookback_window + self.data.forecast_horizon + 1,
        )