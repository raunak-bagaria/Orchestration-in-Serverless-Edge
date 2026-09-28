"""
environment.py
===============
Defines the RL scheduling environment and its contract with the
underlying cluster simulator.

`ClusterSimulatorInterface` is the integration seam: in a real deployment
this is implemented by a thin adapter around faas-sim (translating
faas-sim's node/cluster state into the fields this interface returns, and
translating `step()` calls into faas-sim placement calls). We do not ship
a faas-sim adapter here (faas-sim is an external dependency this
component doesn't own), but we DO ship `LightweightClusterSimulator`, a
self-contained, fully-implemented simulator satisfying the exact same
interface, so this entire RL component -- environment, PPO, training,
evaluation -- is runnable end-to-end without requiring faas-sim to be
installed. Swapping in a real faas-sim adapter later requires touching
nothing outside a new class implementing `ClusterSimulatorInterface`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from config import EnvConfig, RewardConfig
from reward import RewardCalculator, StepInfo


@dataclass
class Observation:
    """
    One scheduling decision's worth of state, exactly matching the spec's
    `Forecast + Current node metrics + Static node embedding`.

    `node_metrics` has shape (num_nodes, live_metric_dim) where the columns are:
      [cpu_util, mem_util, queue_length, active_containers, warm_containers,
       running_functions, idle_containers, warm_for_current_fn]

    The last column (`warm_for_current_fn`) is 1.0 if the *specific function
    being scheduled* has a warm container on that node, 0.0 otherwise.  This
    is the per-function warm/cold signal: without it the orchestrator only
    knows a node has *some* warm containers but not whether *this* function
    is among them.
    """

    forecast: np.ndarray  # (forecast_feature_dim,) -- for the pending request
    node_metrics: np.ndarray  # (num_nodes, live_metric_dim)
    node_embeddings: np.ndarray  # (num_nodes, node_embedding_dim) -- static, cached
    action_mask: np.ndarray  # (num_nodes,) bool, True = valid placement target


class ClusterSimulatorInterface(ABC):
    """Contract every cluster simulator backend (faas-sim adapter or the
    lightweight fallback below) must implement."""

    @abstractmethod
    def reset(self, seed: int | None = None) -> Observation:
        ...

    @abstractmethod
    def step(self, node_id: int, prewarm: int) -> Tuple[Observation, StepInfo, bool]:
        """Apply the agent's action, advance the simulator by one
        scheduling decision, and return (next_observation, step_info, done)."""
        ...


class LightweightClusterSimulator(ClusterSimulatorInterface):
    """
    Self-contained cluster + workload simulator implementing enough of a
    serverless platform's dynamics (utilization, queues, warm/cold
    containers, latency) to produce a non-trivial, learnable RL problem
    without any external dependency. This is NOT a stand-in for faas-sim's
    fidelity -- it exists so the RL pipeline (state -> action -> reward ->
    PPO update) is fully exercisable and testable in isolation.
    """

    def __init__(self, env_config: EnvConfig, node_embeddings: np.ndarray, rng_seed: int | None = None):
        self.config = env_config
        self.num_nodes = env_config.num_nodes
        assert node_embeddings.shape == (self.num_nodes, env_config.node_embedding_dim), (
            f"node_embeddings shape {node_embeddings.shape} does not match "
            f"(num_nodes={self.num_nodes}, node_embedding_dim={env_config.node_embedding_dim})"
        )
        self.node_embeddings = node_embeddings
        self.rng = np.random.default_rng(rng_seed if rng_seed is not None else env_config.seed)

        # Per-node dynamic state, reset() initializes these.
        self.cpu_util = np.zeros(self.num_nodes, dtype=np.float32)
        self.mem_util = np.zeros(self.num_nodes, dtype=np.float32)
        self.queue_length = np.zeros(self.num_nodes, dtype=np.float32)
        self.warm_containers = np.zeros(self.num_nodes, dtype=np.int32)
        self.active_containers = np.zeros(self.num_nodes, dtype=np.int32)
        self.running_functions = np.zeros(self.num_nodes, dtype=np.int32)
        # A small fraction of nodes are randomly taken offline each
        # episode to exercise the action-masking path (the only allowed
        # "constraint" per the spec: invalid actions are masked, e.g.
        # offline node or insufficient memory).
        self.online_mask = np.ones(self.num_nodes, dtype=bool)

        # Per-function warm container set: keys are (node_id, fn_name).
        # This is the ground truth the orchestrator needs — the aggregate
        # warm_containers count per node is insufficient because it does NOT
        # tell you whether THIS specific function is warm on a given node.
        self._fn_warm_set: set[tuple[int, str]] = set()
        self._current_fn: str = "fn-0"  # updated each step alongside forecast

        self.step_count = 0
        self._current_forecast: np.ndarray | None = None

    # ------------------------------------------------------------------
    def _sample_forecast(self) -> np.ndarray:
        """
        Synthesize a plausible forecast vector for the next pending
        request. In production this vector comes directly from Component
        1's ForecastTable -- this sampling exists purely so the simulator
        can generate a full episode's worth of scheduling decisions
        standalone. arrival_rate and expected_requests are drawn together
        (a busier function also tends to have a higher cold-start risk if
        it's bursty), cold_start_probability is Beta-distributed to skew
        toward low values (most requests hit a warm path) with an
        occasional high-risk burst, and sigma scales with expected load.
        """
        expected_requests = float(self.rng.gamma(shape=2.0, scale=3.0))
        arrival_rate = expected_requests / 60.0
        cold_start_probability = float(self.rng.beta(a=1.5, b=4.0))
        sigma = float(0.1 * expected_requests + self.rng.uniform(0.0, 0.5))
        return np.array(
            [expected_requests, arrival_rate, cold_start_probability, sigma], dtype=np.float32
        )

    def _node_metrics(self) -> np.ndarray:
        idle_containers = np.maximum(self.warm_containers - self.running_functions, 0)
        # Build per-node indicator: 1.0 if the current function has a warm
        # container on that node, 0.0 otherwise.
        warm_for_fn = np.array(
            [(i, self._current_fn) in self._fn_warm_set for i in range(self.num_nodes)],
            dtype=np.float32,
        )
        return np.stack(
            [
                self.cpu_util,
                self.mem_util,
                self.queue_length,
                self.active_containers.astype(np.float32),
                self.warm_containers.astype(np.float32),
                self.running_functions.astype(np.float32),
                idle_containers.astype(np.float32),
                warm_for_fn,
            ],
            axis=1,
        ).astype(np.float32)

    def _action_mask(self) -> np.ndarray:
        # A node is a valid placement target if it's online AND placing
        # one more request wouldn't immediately blow past hard capacity.
        projected_cpu = self.cpu_util + self.config.cpu_demand_per_request
        projected_mem = self.mem_util + self.config.memory_demand_per_request
        has_capacity = (projected_cpu <= self.config.hard_capacity_threshold) & (
            projected_mem <= self.config.hard_capacity_threshold
        )
        return self.online_mask & has_capacity

    def _make_observation(self) -> Observation:
        return Observation(
            forecast=self._current_forecast,
            node_metrics=self._node_metrics(),
            node_embeddings=self.node_embeddings,
            action_mask=self._action_mask(),
        )

    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.cpu_util[:] = self.rng.uniform(0.05, 0.3, size=self.num_nodes)
        self.mem_util[:] = self.rng.uniform(0.05, 0.3, size=self.num_nodes)
        self.queue_length[:] = 0.0
        self.warm_containers[:] = self.rng.integers(0, 3, size=self.num_nodes)
        self.active_containers[:] = 0
        self.running_functions[:] = 0

        # ~5% of nodes offline this episode, at least keep the majority
        # online so a learnable problem remains.
        offline_prob = 0.05
        self.online_mask = self.rng.random(self.num_nodes) > offline_prob

        # Clear per-function warm state so it doesn't bleed across episodes.
        self._fn_warm_set = set()
        self._current_fn = "fn-0"

        self.step_count = 0
        self._current_forecast = self._sample_forecast()
        return self._make_observation()

    def step(self, node_id: int, prewarm: int) -> Tuple[Observation, StepInfo, bool]:
        mask = self._action_mask()
        forecast = self._current_forecast
        fn_name = self._current_fn

        if not mask[node_id]:
            # The policy should never sample a masked-out action (the
            # categorical distribution is constructed with masked logits
            # set to -inf), but the simulator still handles it safely:
            # treat as a dropped request rather than crashing, so a bug
            # upstream degrades gracefully into a heavily-penalized but
            # well-defined transition instead of an exception.
            info = StepInfo(
                success=False,
                latency_ms=self.config.sla_latency_ms * 5.0,
                cold_start=True,
                sla_violated=True,
                node_cpu_util_after=float(self.cpu_util[node_id]),
                node_mem_util_after=float(self.mem_util[node_id]),
                queue_length_delta=0.0,
                prewarm_action=prewarm,
                prewarm_justified=forecast[2] > 0.5,
                idle_warm_containers=int(
                    max(self.warm_containers[node_id] - self.running_functions[node_id], 0)
                ),
                failure=True,
                migration=False,
            )
        else:
            had_warm_container = self.warm_containers[node_id] > 0
            # Cold/warm check is now per-function: a warm container on this
            # node for a *different* function does not satisfy this request.
            container_key = (node_id, fn_name)
            had_warm_container = container_key in self._fn_warm_set
            cold_start = not had_warm_container

            if had_warm_container:
                self.warm_containers[node_id] -= 1
                # Consume the warm container for this function.
                self._fn_warm_set.discard(container_key)
                self.warm_containers[node_id] = max(0, self.warm_containers[node_id] - 1)
            else:
                self.active_containers[node_id] += 1

            self.running_functions[node_id] += 1

            # After execution the function container stays warm on this node.
            self._fn_warm_set.add(container_key)
            self.warm_containers[node_id] += 1

            # Prewarm action provisions one warm container ahead of
            # future requests -- it costs a little memory (a resident but
            # idle container) which is reflected in the utilization
            # update below, and is exactly what `w_idle_warm` /
            # `w_excessive_prewarm` in reward.py discourage doing
            # needlessly.
            if prewarm == 1:
                # We don't know the next function name in the lightweight
                # simulator, so we mark it warm generically under a
                # "prewarm-slot" key so the count stays consistent.
                prewarm_key = (node_id, f"__prewarm_{fn_name}")
                self._fn_warm_set.add(prewarm_key)
                self.warm_containers[node_id] += 1

            prev_queue = self.queue_length[node_id]
            self.queue_length[node_id] = max(0.0, prev_queue - 1.0) + self.rng.poisson(0.3)
            queue_length_delta = float(self.queue_length[node_id] - prev_queue)

            latency_ms = (
                self.config.base_processing_latency_ms
                + (self.config.cold_start_latency_ms if cold_start else self.config.warm_latency_ms)
                + self.config.queue_latency_ms_per_item * self.queue_length[node_id]
            )
            sla_violated = latency_ms > self.config.sla_latency_ms

            # Utilization update: demand from this request, plus the
            # small persistent cost of any warm container held on the
            # node (idle containers still reserve some memory), then
            # decay to model requests finishing / containers recycling.
            cpu_demand = self.config.cpu_demand_per_request
            mem_demand = self.config.memory_demand_per_request + 0.01 * prewarm
            self.cpu_util[node_id] = min(
                1.0, self.cpu_util[node_id] * self.config.utilization_decay + cpu_demand
            )
            self.mem_util[node_id] = min(
                1.0, self.mem_util[node_id] * self.config.utilization_decay + mem_demand
            )
            self.running_functions[node_id] = max(0, self.running_functions[node_id] - 1)

            idle_warm = int(
                max(self.warm_containers[node_id] - self.running_functions[node_id], 0)
            )

            info = StepInfo(
                success=True,
                latency_ms=float(latency_ms),
                cold_start=bool(cold_start),
                sla_violated=bool(sla_violated),
                node_cpu_util_after=float(self.cpu_util[node_id]),
                node_mem_util_after=float(self.mem_util[node_id]),
                queue_length_delta=queue_length_delta,
                prewarm_action=int(prewarm),
                prewarm_justified=bool(forecast[2] > 0.5),
                idle_warm_containers=idle_warm,
                failure=False,
                # This lightweight simulator only ever places NEW work;
                # it never has to relocate already-running work, so
                # migrations are always False here by construction (not a
                # stubbed-out feature -- a faas-sim adapter that DOES
                # model rebalancing/eviction would set this from real
                # simulator events).
                migration=False,
            )

        # Passive drift on every OTHER node: utilization decays even for
        # nodes not touched this step, and queues drain slowly, so the
        # policy experiences a genuinely time-varying cluster rather than
        # only the single node it just acted on changing.
        untouched = np.ones(self.num_nodes, dtype=bool)
        untouched[node_id] = False
        self.cpu_util[untouched] *= self.config.utilization_decay
        self.mem_util[untouched] *= self.config.utilization_decay
        self.queue_length[untouched] = np.maximum(0.0, self.queue_length[untouched] - 1.0)

        self.step_count += 1
        done = self.step_count >= self.config.episode_length

        # Advance to the next synthetic function name and sample a new forecast.
        # _current_fn drives the warm_for_current_fn column in the NEXT observation.
        self._current_fn = f"fn-{self.step_count}"
        self._current_forecast = self._sample_forecast()

        return self._make_observation(), info, done


class ServerlessSchedulingEnv:
    """
    Thin Gym-style wrapper around a `ClusterSimulatorInterface`, producing
    reward via `RewardCalculator`. Deliberately does not depend on the
    `gym`/`gymnasium` package -- the API surface (`reset`, `step`) is
    Gym-shaped so it's trivial to wrap further if desired, but this
    component has no hard dependency on an RL framework beyond PyTorch.
    """

    def __init__(self, simulator: ClusterSimulatorInterface, reward_config: RewardConfig):
        self.simulator = simulator
        self.reward_calculator = RewardCalculator(reward_config)

    def reset(self, seed: int | None = None) -> Observation:
        return self.simulator.reset(seed=seed)

    def step(self, node_id: int, prewarm: int) -> Tuple[Observation, float, bool, dict]:
        observation, step_info, done = self.simulator.step(node_id, prewarm)
        reward, reward_breakdown = self.reward_calculator.compute(step_info)
        info = {"step_info": step_info, "reward_breakdown": reward_breakdown}
        return observation, reward, done, info


class VecEnv:
    """
    Synchronous vectorized environment: steps `num_envs` independent
    `ServerlessSchedulingEnv` instances in lockstep so PPO can collect a
    batch of parallel rollouts per update. Kept single-process
    (synchronous) for simplicity and reproducibility -- swapping in a
    multiprocessing SubprocVecEnv for wall-clock throughput at scale is a
    drop-in replacement behind the same `reset`/`step` API.
    """

    def __init__(self, envs: List[ServerlessSchedulingEnv]):
        self.envs = envs
        self.num_envs = len(envs)

    def reset(self, seed: int | None = None) -> List[Observation]:
        return [
            env.reset(seed=None if seed is None else seed + i) for i, env in enumerate(self.envs)
        ]

    def step(
        self, node_ids: np.ndarray, prewarms: np.ndarray
    ) -> Tuple[List[Observation], np.ndarray, np.ndarray, List[dict]]:
        observations, rewards, dones, infos = [], [], [], []
        for i, env in enumerate(self.envs):
            obs, reward, done, info = env.step(int(node_ids[i]), int(prewarms[i]))
            if done:
                # Auto-reset on episode boundary, standard vec-env
                # behavior, so the training loop never has to special-case
                # episode termination mid-rollout.
                obs = env.reset()
            observations.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        return observations, np.array(rewards, dtype=np.float32), np.array(dones, dtype=bool), infos
