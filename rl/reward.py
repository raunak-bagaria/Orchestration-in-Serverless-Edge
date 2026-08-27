"""
reward.py
=========
Dense reward for a single scheduling decision (one function request routed
to one node, plus a prewarm bit). The agent receives this reward
immediately after `environment.py`'s simulator resolves the consequences
of its action, which is what makes the signal dense rather than sparse
(episode-end-only) -- critical for PPO to get useful gradient signal from
short rollouts on a large, discrete (thousands-of-nodes) action space.

Every term below is deliberately SEPARABLE and independently weighted
(`RewardConfig`) so it can be retuned without touching this file, and so
each term's contribution can be logged and inspected independently
(`compute` returns a breakdown dict for exactly this reason).
"""

from __future__ import annotations

from dataclasses import dataclass

from config import RewardConfig


@dataclass
class StepInfo:
    """
    Everything the simulator knows about the consequences of one
    (node, prewarm) action, and everything reward.py needs to score it.
    Kept as a flat dataclass (rather than a dict) so field typos are
    caught at construction time instead of silently producing a KeyError
    or a zero-valued reward term.
    """

    success: bool  # request was served (not dropped) at all
    latency_ms: float  # end-to-end latency of the request
    cold_start: bool  # request incurred a cold start
    sla_violated: bool  # latency_ms > EnvConfig.sla_latency_ms
    node_cpu_util_after: float  # target node's CPU utilization post-placement
    node_mem_util_after: float  # target node's memory utilization post-placement
    queue_length_delta: float  # change in the target node's queue length
    prewarm_action: int  # 0 or 1, the agent's own action
    prewarm_justified: bool  # True if the forecast's cold-start prob was high
    idle_warm_containers: int  # warm containers on the target node not used this step
    failure: bool  # request was dropped (hard resource exhaustion / invalid)
    migration: bool  # this action required migrating already-placed work
    fn_name: str = ""  # function name e.g. 'huawei-fn-11'
    rtt_ms: float = 0.0  # network RTT in ms


class RewardCalculator:
    """Stateless dense reward function; one instance is reused every step."""

    def __init__(self, config: RewardConfig):
        self.config = config

    def compute(self, info: StepInfo) -> tuple[float, dict[str, float]]:
        c = self.config
        terms: dict[str, float] = {}

        # +-- Successful request completion -------------------------------
        # The core throughput signal: every request the system actually
        # serves is worth a fixed positive reward, independent of how
        # "well" it was served (latency/SLA are scored separately below)
        # so the agent never learns to avoid scheduling requests at all.
        terms["success"] = c.w_success * (1.0 if info.success else 0.0)

        # +-- Low latency --------------------------------------------------
        # Continuous penalty proportional to latency, normalized so the
        # scale is comparable to the other terms regardless of the raw
        # millisecond magnitude. Continuous (not just a step-function on
        # SLA) so the agent is pushed to minimize latency even inside the
        # SLA envelope, not just barely satisfy it.
        terms["latency"] = -c.w_latency * (info.latency_ms / c.latency_norm_ms)

        # +/- Cold starts ----------------------------------------------------
        # Direct penalty for every cold start, on top of the latency
        # penalty a cold start already causes indirectly (cold starts are
        # ~15x the warm latency in our latency model) -- this makes cold
        # starts unambiguously costly even under reward normalization/
        # clipping where the latency term alone might get squashed.
        terms["cold_start"] = -c.w_cold_start * (1.0 if info.cold_start else 0.0)

        # +/- Resource utilization ------------------------------------------
        # Shaped to reward operating inside a healthy utilization BAND
        # (avoids both wasteful underutilization and risky near-capacity
        # operation) rather than just "more utilization is better", which
        # would otherwise push the policy to overload nodes for a higher
        # score. Distance-based penalty outside the band gives a smooth
        # gradient back toward the target range instead of a cliff.
        avg_util = 0.5 * (info.node_cpu_util_after + info.node_mem_util_after)
        if c.target_util_low <= avg_util <= c.target_util_high:
            terms["utilization"] = c.w_utilization
        else:
            if avg_util < c.target_util_low:
                distance = c.target_util_low - avg_util
            else:
                distance = avg_util - c.target_util_high
            terms["utilization"] = -c.w_utilization * distance

        # +/- SLA satisfaction ------------------------------------------------
        # A dedicated bonus/penalty distinct from the raw latency term:
        # this rewards the BINARY outcome the business actually cares
        # about (did we meet the contractual SLA) on top of the
        # continuous latency-minimization pressure above.
        terms["sla"] = c.w_sla * (1.0 if not info.sla_violated else -1.0)

        # - Routing to overloaded nodes ------------------------------------
        # Penalizes pushing a node's utilization past a soft "danger
        # zone" threshold even if it didn't hit hard failure this step --
        # this discourages the policy from routing traffic that leaves a
        # node one request away from dropping requests.
        cpu_overload = max(0.0, info.node_cpu_util_after - c.overload_threshold)
        mem_overload = max(0.0, info.node_mem_util_after - c.overload_threshold)
        terms["overload"] = -c.w_overload * (cpu_overload + mem_overload)

        # - Queue growth -----------------------------------------------------
        # Penalizes routing decisions that make a node's queue longer,
        # which is a leading indicator of latency/SLA degradation for
        # FUTURE requests, not just this one -- gives the policy an early
        # signal before queue growth actually manifests as an SLA miss.
        terms["queue_growth"] = -c.w_queue_growth * max(0.0, info.queue_length_delta)

        # - Excessive prewarming -----------------------------------------
        # Penalizes choosing prewarm=1 when the forecast didn't actually
        # justify it (low cold-start probability): prewarming has a real
        # resource cost (a container held warm and idle), so spending it
        # on requests unlikely to cold-start anyway is waste the policy
        # must learn to avoid, not just "prewarm whenever unsure".
        excessive_prewarm = info.prewarm_action == 1 and not info.prewarm_justified
        terms["excessive_prewarm"] = -c.w_excessive_prewarm * (1.0 if excessive_prewarm else 0.0)

        # - Idle warm containers ---------------------------------------------
        # Direct resource-waste penalty proportional to how many warm
        # (pre-provisioned) containers are sitting unused on the target
        # node -- complements the excessive-prewarm penalty above by also
        # discouraging warm pools that accumulate over many steps, not
        # just the single prewarm decision that created them.
        terms["idle_warm"] = -c.w_idle_warm * float(info.idle_warm_containers)

        # - Request failures ---------------------------------------------
        # The heaviest single penalty: a dropped request is the worst
        # outcome the scheduler can cause, so it must dominate every other
        # term to guarantee the policy prioritizes avoiding failures over
        # any secondary objective (utilization, prewarm cost, etc.).
        terms["failure"] = -c.w_failure * (1.0 if info.failure else 0.0)

        # - Unnecessary migrations ------------------------------------------
        # Penalizes actions that require moving already-running work,
        # which has its own latency/resource cost not otherwise captured
        # by the terms above (e.g. state transfer, connection draining).
        terms["migration"] = -c.w_migration * (1.0 if info.migration else 0.0)

        total = sum(terms.values())
        return total, terms
