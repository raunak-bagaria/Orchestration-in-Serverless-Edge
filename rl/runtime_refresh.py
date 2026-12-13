"""Runtime forecast-provider interface reserved for live Transformer serving."""

from __future__ import annotations

from typing import Callable

import numpy as np


class ForecastProvider:
    """Minimal protocol-style base class for adapter forecast providers."""

    def refresh(self, sim_time, trace, trace_idx) -> None:
        raise NotImplementedError

    def forecast(self, fn_name: str, sim_time: float) -> np.ndarray:
        raise NotImplementedError
