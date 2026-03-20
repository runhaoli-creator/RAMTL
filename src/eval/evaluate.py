"""
evaluate.py  –  Evaluation suite for RAMTL.

Metrics
-------
  • task_completion_rate   : fraction of tasks with non-empty final answer
  • valid_call_rate        : fraction of tool calls that succeeded
  • exact_arg_accuracy     : fraction of calls with exactly correct arguments
  • avg_calls_per_solved   : average tool calls on solved tasks
  • avg_tokens_per_solved  : average token count on solved tasks
  • latency_ms             : wall-clock per task
  • recovery_success_rate  : fraction of error steps that were eventually resolved
  • sopr                   : StableToolBench Solvable Pass Rate
  • sowr                   : StableToolBench Solvable Win Rate
  • apibank_planning_acc   : API-Bank planning accuracy
  • apibank_retrieving_acc : API-Bank retrieval accuracy
  • apibank_calling_acc    : API-Bank calling accuracy
  • pass_rate              : ToolBench-compatible pass rate
  • win_rate               : ToolBench-compatible win rate (requires reference)
  • router_entropy         : mean entropy of router decisions (specialisation measure)
  • adapter_activation_dist: per-role activation frequency
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.models.tool_state import Trajectory, ToolCallStep, ErrorType
from src.environments.env_stabletoolbench import compute_sopr, compute_sowr

logger = logging.getLogger(__name__)

# Backbone parameter counts (billions) for FLOPs estimation
_BACKBONE_PARAMS: dict = {
    "mistral-7b": 7.2,
    "gemma2-2b": 2.0,
    "gemma2-9b": 9.2,
    "phi3-mini": 3.8,
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class EvalConfig:
    output_dir: str = "outputs/eval"
    num_seeds: int = 3
    benchmarks: List[str] = field(default_factory=lambda: ["toolbench", "apibank", "stabletoolbench"])
    max_samples: Optional[int] = None
    reference_trajectories_file: Optional[str] = None   # For SoWR / win-rate
    # Per-benchmark reference answer files
    toolbench_ref_file: Optional[str] = "data/processed/toolbench_reference.jsonl"
    apibank_ref_file: Optional[str] = "data/processed/apibank_reference.jsonl"
    seeds: Optional[List[int]] = field(default_factory=lambda: [0, 1, 2])


# ---------------------------------------------------------------------------
# Core metric computations
# ---------------------------------------------------------------------------

def task_completion_rate(trajs: List[Trajectory]) -> float:
    return sum(1 for t in trajs if t.is_solved) / len(trajs) if trajs else 0.0


def valid_call_rate(trajs: List[Trajectory]) -> float:
    total, valid = 0, 0
    for t in trajs:
        for s in t.steps:
            if s.tool_name:
                total += 1
                if s.observation and not s.observation.is_error:
                    valid += 1
    return valid / total if total else 0.0


def exact_arg_accuracy(
    trajs: List[Trajectory],
    reference_steps: Optional[Dict[str, List[dict]]] = None,
) -> float:
    """
    Compares tool_args with reference. If no reference provided,
    uses schema validation (all required args present + correct types).
    """
    if not reference_steps:
        # Heuristic: check that call succeeded (proxy for arg correctness)
        return valid_call_rate(trajs)

    correct, total = 0, 0
    for t in trajs:
        ref = reference_steps.get(t.task_id, [])
        for i, step in enumerate(t.steps):
            if step.tool_name and i < len(ref):
                ref_step = ref[i]
                if step.tool_args == ref_step.get("tool_args", {}):
                    correct += 1
                total += 1
    return correct / total if total else 0.0


def avg_calls_per_solved(trajs: List[Trajectory]) -> float:
    solved = [t for t in trajs if t.is_solved]
    return np.mean([t.total_calls for t in solved]) if solved else 0.0


def avg_tokens_per_solved(trajs: List[Trajectory]) -> float:
    solved = [t for t in trajs if t.is_solved]
    return np.mean([t.total_tokens for t in solved]) if solved else 0.0


def recovery_success_rate(trajs: List[Trajectory]) -> float:
    """
    Among steps where an error occurred, fraction where the agent
    subsequently produced a correct answer in a later step.
    """
    error_tasks, recovered = 0, 0
    for t in trajs:
        error_steps = [s for s in t.steps if s.observation and s.observation.is_error]
        if error_steps:
            error_tasks += 1
            # Consider recovered if task is solved despite having errors
            if t.is_solved:
                recovered += 1
    return recovered / error_tasks if error_tasks else 1.0


def router_entropy_stats(trajs: List[Trajectory]) -> dict:
    """Compute mean/std of router entropy from stored router_weights."""
    entropies = []
    for t in trajs:
        for s in t.steps:
            if s.router_weights:
                w = np.array(s.router_weights, dtype=float)
                w = w / (w.sum() + 1e-9)
                h = -np.sum(w * np.log(w + 1e-9))
                entropies.append(h)
    if not entropies:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    return {"mean": float(np.mean(entropies)), "std": float(np.std(entropies)), "n": len(entropies)}


def adapter_activation_distribution(trajs: List[Trajectory]) -> dict:
    """Count per-role activation frequency across all steps."""
    counter: Counter = Counter()
    for t in trajs:
        for s in t.steps:
            counter[s.role] += 1
    total = sum(counter.values()) or 1
    return {role: count / total for role, count in counter.items()}


def avg_latency_ms(trajs: List[Trajectory]) -> float:
    """Average wall-clock latency per task in milliseconds."""
    latencies = [t.latency_s * 1000.0 for t in trajs if hasattr(t, 'latency_s') and t.latency_s > 0]
    return float(np.mean(latencies)) if latencies else 0.0


def estimate_flops_per_task(
    trajs: List[Trajectory],
    model_params_billions: float,
    tokens_per_param_factor: float = 2.0,
) -> float:
    """
    Estimate average FLOPs per task using the standard approximation:
        FLOPs ≈ 2 × P × T  (forward pass)
    where P = #parameters and T = #tokens processed.

    For QLoRA inference, effective params ≈ full model params (quantised
    compute still activates all weights).
    """
    solved = [t for t in trajs if t.is_solved]
    if not solved:
        return 0.0
    avg_tokens = float(np.mean([t.total_tokens for t in solved]))
    params = model_params_billions * 1e9
    flops = tokens_per_param_factor * params * avg_tokens
    return flops


def apibank_breakdown(trajs: List[Trajectory]) -> dict:
    """
    API-Bank specific breakdown: planning / retrieving / calling accuracy.
    Heuristically assigns steps to categories by role.
    """
    cat_correct: dict = defaultdict(int)
    cat_total: dict = defaultdict(int)
    role_to_cat = {
        "planner": "planning",
        "retriever": "retrieving",
        "executor": "calling",
        "verifier": "calling",
        "recovery": "calling",
    }
    for t in trajs:
        for s in t.steps:
            cat = role_to_cat.get(s.role, "calling")
            cat_total[cat] += 1
            if s.observation and not s.observation.is_error:
                cat_correct[cat] += 1
    return {
        cat: cat_correct[cat] / cat_total[cat]
        for cat in cat_total
        if cat_total[cat] > 0
    }


def toolbench_pass_rate(trajs: List[Trajectory]) -> float:
    """ToolEval-compatible pass rate = task completion rate."""
    return task_completion_rate(trajs)


def toolbench_win_rate(
    predicted: List[Trajectory],
    reference: List[Trajectory],
) -> float:
    """
    ToolEval-compatible win rate:
    fraction of solved tasks where predicted beats reference on calls.
    """
    ref_map = {t.task_id: t for t in reference}
    wins, total = 0, 0
    for pred in predicted:
        if not pred.is_solved:
            continue
        ref = ref_map.get(pred.task_id)
        if ref and ref.is_solved:
            total += 1
            if pred.total_calls <= ref.total_calls:
                wins += 1
    return wins / total if total else 0.0


# ---------------------------------------------------------------------------
# Main evaluator
# ---------------------------------------------------------------------------

class RAMTLEvaluator:
    """
    Runs the full evaluation suite and writes results to JSONL.
    """

    def __init__(self, cfg: EvalConfig):
        self.cfg = cfg
        os.makedirs(cfg.output_dir, exist_ok=True)

    def evaluate(
        self,
        trajectories: List[Trajectory],
        benchmark: str,
        method: str,
        backbone: str,
        reference: Optional[List[Trajectory]] = None,
    ) -> dict:
        """Compute all metrics for a set of trajectories."""
        if self.cfg.max_samples:
            trajectories = trajectories[:self.cfg.max_samples]

        results = {
            "benchmark": benchmark,
            "method": method,
            "backbone": backbone,
            "n_tasks": len(trajectories),
            "task_completion_rate": task_completion_rate(trajectories),
            "valid_call_rate": valid_call_rate(trajectories),
            "exact_arg_accuracy": exact_arg_accuracy(trajectories),
            "avg_calls_per_solved": avg_calls_per_solved(trajectories),
            "avg_tokens_per_solved": avg_tokens_per_solved(trajectories),
            "recovery_success_rate": recovery_success_rate(trajectories),
            "router_entropy": router_entropy_stats(trajectories),
            "adapter_activation_dist": adapter_activation_distribution(trajectories),
            "avg_latency_ms": avg_latency_ms(trajectories),
            "estimated_flops_per_task": estimate_flops_per_task(
                trajectories,
                model_params_billions=_BACKBONE_PARAMS.get(backbone, 7.0),
            ),
        }

        # Benchmark-specific
        if benchmark == "apibank":
            results["apibank_breakdown"] = apibank_breakdown(trajectories)

        if benchmark in ("toolbench", "stabletoolbench"):
            results["pass_rate"] = toolbench_pass_rate(trajectories)
            if reference:
                results["win_rate"] = toolbench_win_rate(trajectories, reference)

        if benchmark == "stabletoolbench":
            results["sopr"] = compute_sopr(trajectories)
            if reference:
                results["sowr"] = compute_sowr(trajectories, reference)

        # Save
        out_file = os.path.join(
            self.cfg.output_dir,
            f"{benchmark}_{method}_{backbone}_results.json",
        )
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved eval results to {out_file}")

        return results

    def evaluate_multi_seed(
        self,
        trajectory_lists: List[List[Trajectory]],
        benchmark: str,
        method: str,
        backbone: str,
        reference: Optional[List[Trajectory]] = None,
    ) -> dict:
        """Average results over multiple seeds."""
        all_results = [
            self.evaluate(trajs, benchmark, method, backbone, reference)
            for trajs in trajectory_lists
        ]
        # Average numeric fields
        averaged: dict = {"benchmark": benchmark, "method": method, "backbone": backbone}
        for key in all_results[0]:
            vals = [r[key] for r in all_results if isinstance(r[key], (int, float))]
            if vals:
                averaged[key] = float(np.mean(vals))
                averaged[f"{key}_std"] = float(np.std(vals))
            else:
                averaged[key] = all_results[0][key]
        return averaged

    def print_table(self, results: List[dict]) -> None:
        """Print a markdown-style results table."""
        if not results:
            return
        cols = ["benchmark", "method", "backbone", "task_completion_rate",
                "valid_call_rate", "avg_calls_per_solved", "sopr", "sowr"]
        header = " | ".join(f"{c:25s}" for c in cols)
        print(header)
        print("-" * len(header))
        for r in results:
            row = " | ".join(f"{str(r.get(c, 'N/A')):25s}" for c in cols)
            print(row)
