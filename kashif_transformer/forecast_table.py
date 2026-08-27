"""
forecast_table.py
==================
Defines the single contract this component exposes to the outside world:
the RL scheduler (Component 3) never touches the Transformer, the
preprocessing pipeline, or PyTorch tensors directly -- it only ever does

    forecast_table[function_id]

and gets back a plain, serializable `FunctionForecast`. Keeping this
boundary explicit and dependency-light (no torch import in this file) is
what lets Component 3 be built independently: it only needs to agree on
this schema.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterator, List


@dataclass
class FunctionForecast:
    """
    Forecast for a single function over the configured horizon.

    Each field is a list of length `horizon` (one value per future
    timestep) so the scheduler can consume either the immediate next-step
    prediction (`.expected_requests[0]`) or the full rolling trajectory,
    depending on whether it schedules greedily or plans ahead.
    """

    function_id: str
    expected_requests: List[float]  # predicted request count per future bucket
    arrival_rate: List[float]  # predicted requests/sec per future bucket
    sigma: List[float]  # predicted std-dev of expected_requests, same units
    cold_start_probability: List[float]  # in [0, 1] per future bucket

    def horizon_len(self) -> int:
        return len(self.expected_requests)

    def next_step(self) -> Dict[str, float]:
        """Convenience accessor for schedulers that only need t+1."""
        return {
            "expected_requests": self.expected_requests[0],
            "arrival_rate": self.arrival_rate[0],
            "sigma": self.sigma[0],
            "cold_start_probability": self.cold_start_probability[0],
        }

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ForecastTable:
    """
    Dict-like container mapping function_id -> FunctionForecast, matching
    the exact shape described in the project spec:

        {
          function_id: {
              expected_requests,
              arrival_rate,
              sigma,
              cold_start_probability
          }
        }

    Implemented as a thin wrapper (rather than a raw dict) so we can
    attach convenience methods (JSON export, validation) without the
    scheduler needing to know about them -- `forecast_table[function_id]`
    keeps working exactly as specified via `__getitem__`.
    """

    _entries: Dict[str, FunctionForecast] = field(default_factory=dict)

    def add(self, forecast: FunctionForecast) -> None:
        self._entries[forecast.function_id] = forecast

    def __getitem__(self, function_id: str) -> FunctionForecast:
        return self._entries[function_id]

    def __contains__(self, function_id: str) -> bool:
        return function_id in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def function_ids(self) -> List[str]:
        return list(self._entries.keys())

    def to_json(self, indent: int = 2) -> str:
        """Serialize the whole table, e.g. for logging or cross-process
        handoff to Component 3 if it doesn't run in the same process."""
        return json.dumps(
            {fid: forecast.to_dict() for fid, forecast in self._entries.items()},
            indent=indent,
        )

    @classmethod
    def from_json(cls, payload: str) -> "ForecastTable":
        raw = json.loads(payload)
        table = cls()
        for function_id, values in raw.items():
            table.add(
                FunctionForecast(
                    function_id=function_id,
                    expected_requests=values["expected_requests"],
                    arrival_rate=values["arrival_rate"],
                    sigma=values["sigma"],
                    cold_start_probability=values["cold_start_probability"],
                )
            )
        return table
