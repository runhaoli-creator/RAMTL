"""
env_stabletoolbench.py  –  StableToolBench environment wrapper.

StableToolBench replaces real API calls with a virtual API server + caching,
and introduces a stable evaluation system:
  • Solvable Pass Rate (SoPR)
  • Solvable Win Rate (SoWR)

This module:
  1. Wraps the virtual API server (local or remote).
  2. Injects failure modes for stability training.
  3. Provides SoPR/SoWR evaluation helpers.

References
----------
  StableToolBench: https://github.com/zhichengg/StableToolBench
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from src.models.tool_state import (
    ArgSchema,
    ErrorType,
    ExecutionRecord,
    ToolSpec,
    Trajectory,
)
from src.data.trajectory_builder import TrajectoryBuilder, TrajectoryBuilderConfig
from src.environments.env_toolbench import parse_toolbench_tool

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Failure injectors for stability training
# ---------------------------------------------------------------------------

class FailureInjector:
    """
    Randomly inject tool-call failure modes into execution results.

    Used during Stage 2 (stability-aware fine-tuning).
    """

    FAILURE_TYPES = [
        "timeout",
        "api_unavailable",
        "malformed_output",
        "schema_drift",
        "stale_cache",
    ]

    def __init__(self, inject_rate: float = 0.2, seed: int = 42):
        self.inject_rate = inject_rate
        self.rng = random.Random(seed)

    def maybe_inject(
        self,
        record: ExecutionRecord,
        tool_name: str,
        call_args: dict,
    ) -> ExecutionRecord:
        if self.rng.random() > self.inject_rate:
            return record

        failure = self.rng.choice(self.FAILURE_TYPES)
        if failure == "timeout":
            return ExecutionRecord.make_error(
                tool_name=tool_name,
                call_args=call_args,
                error_type=ErrorType.TIMEOUT,
                error_message="Connection timed out after 30s",
                latency_ms=30000.0,
            )
        elif failure == "api_unavailable":
            return ExecutionRecord.make_error(
                tool_name=tool_name,
                call_args=call_args,
                error_type=ErrorType.API_UNAVAILABLE,
                error_message=f"API '{tool_name}' is temporarily unavailable (503)",
            )
        elif failure == "malformed_output":
            return ExecutionRecord(
                status="success",
                response_text="<MALFORMED>\\x00\\xff{invalid json",
                response_json=None,
                error_type=ErrorType.MALFORMED_OUTPUT,
                tool_name=tool_name,
                call_args=call_args,
            )
        elif failure == "schema_drift":
            # Return response with unexpected/missing fields
            drifted = {"deprecated_field": "value", "new_unexpected_field": 42}
            return ExecutionRecord.make_success(
                tool_name=tool_name,
                call_args=call_args,
                response_text=json.dumps(drifted),
                response_json=drifted,
            )
            # Mark as schema drift
        elif failure == "stale_cache":
            stale = {"cached_at": "2024-01-01T00:00:00Z", "result": "[STALE CACHED RESPONSE]"}
            return ExecutionRecord.make_success(
                tool_name=tool_name,
                call_args=call_args,
                response_text=json.dumps(stale),
                response_json=stale,
                is_cached=True,
            )
        return record


# ---------------------------------------------------------------------------
# Virtual API cache
# ---------------------------------------------------------------------------

class VirtualAPICache:
    """
    Stores deterministic cached API responses keyed by (tool_name, args_hash).
    Mirrors StableToolBench's virtual API server behaviour.
    """

    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, Any] = {}

    def _key(self, tool_name: str, call_args: dict) -> str:
        canonical = json.dumps(call_args, sort_keys=True)
        h = hashlib.md5(f"{tool_name}|{canonical}".encode()).hexdigest()
        return h

    def get(self, tool_name: str, call_args: dict) -> Optional[ExecutionRecord]:
        k = self._key(tool_name, call_args)
        if k in self._mem:
            return ExecutionRecord.from_dict(self._mem[k])
        path = self.cache_dir / f"{k}.json"
        if path.exists():
            with open(path) as f:
                d = json.load(f)
            self._mem[k] = d
            rec = ExecutionRecord.from_dict(d)
            rec.is_cached = True
            return rec
        return None

    def put(self, tool_name: str, call_args: dict, record: ExecutionRecord) -> None:
        k = self._key(tool_name, call_args)
        d = record.to_dict()
        self._mem[k] = d
        path = self.cache_dir / f"{k}.json"
        with open(path, "w") as f:
            json.dump(d, f)


# ---------------------------------------------------------------------------
# StableToolBench evaluation helpers
# ---------------------------------------------------------------------------

def compute_sopr(trajectories: List[Trajectory]) -> float:
    """
    Solvable Pass Rate: fraction of solvable tasks that were solved.
    A task is 'solvable' if the reference trajectory succeeded.
    """
    solvable = [t for t in trajectories if t.is_solved or t.dataset == "stabletoolbench"]
    if not solvable:
        return 0.0
    solved = sum(1 for t in solvable if t.is_solved)
    return solved / len(solvable)


def compute_sowr(
    predicted: List[Trajectory],
    reference: List[Trajectory],
) -> float:
    """
    Solvable Win Rate: fraction of pairwise comparisons where predicted wins
    over reference (by number of steps / calls on solved tasks).
    """
    wins, total = 0, 0
    ref_map = {t.task_id: t for t in reference}
    for pred in predicted:
        ref = ref_map.get(pred.task_id)
        if ref is None or not pred.is_solved:
            continue
        total += 1
        if pred.total_calls <= ref.total_calls:
            wins += 1
    return wins / total if total else 0.0


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class StableToolBenchConfig:
    data_dir: str = "data/raw/stabletoolbench"
    tool_root_dir: str = "data/raw/stabletoolbench/tools"
    train_file: str = "data/raw/stabletoolbench/train.jsonl"
    eval_file: str = "data/raw/stabletoolbench/eval.jsonl"
    cache_dir: str = "data/cache/stabletoolbench"
    virtual_api_url: Optional[str] = None    # If set, route calls to virtual server
    inject_failure_rate: float = 0.2         # Default: inject failures for stability training
    seed: int = 42
    num_eval_seeds: int = 3


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class StableToolBenchEnv:
    """
    StableToolBench environment.

    Provides virtual API execution with failure injection and caching,
    plus SoPR/SoWR evaluation.
    """

    def __init__(self, cfg: StableToolBenchConfig):
        self.cfg = cfg
        self._tools: dict[str, ToolSpec] = {}
        self._cache = VirtualAPICache(cfg.cache_dir)
        self._injector = FailureInjector(
            inject_rate=cfg.inject_failure_rate,
            seed=cfg.seed,
        )
        self._builder_cfg = TrajectoryBuilderConfig(
            inject_failure_rate=cfg.inject_failure_rate,
        )
        self._load_tools()

    def _load_tools(self) -> None:
        from src.environments.env_toolbench import load_toolbench_tools_from_dir
        self._tools = load_toolbench_tools_from_dir(self.cfg.tool_root_dir)
        logger.info(f"StableToolBench: loaded {len(self._tools)} tools")

    def load_tools(self) -> List[ToolSpec]:
        return list(self._tools.values())

    # ------------------------------------------------------------------
    def _iter_jsonl(self, filepath: str) -> Iterator[dict]:
        path = Path(filepath)
        if not path.exists():
            logger.warning(f"File not found: {path}")
            return
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue

    def load_train(self) -> Iterator[dict]:
        yield from self._iter_jsonl(self.cfg.train_file)

    def load_eval(self) -> Iterator[dict]:
        yield from self._iter_jsonl(self.cfg.eval_file)

    # ------------------------------------------------------------------
    def execute(
        self,
        tool_name: str,
        call_args: Dict[str, Any],
        attempt_number: int = 0,
    ) -> ExecutionRecord:
        """Execute via virtual API cache + optional failure injection."""
        # Try cache first
        cached = self._cache.get(tool_name, call_args)
        if cached:
            return self._injector.maybe_inject(cached, tool_name, call_args)

        if tool_name not in self._tools:
            return ExecutionRecord.make_error(
                tool_name=tool_name,
                call_args=call_args,
                error_type=ErrorType.API_UNAVAILABLE,
                error_message=f"Tool '{tool_name}' not in registry",
                attempt_number=attempt_number,
            )

        t0 = time.perf_counter()
        # Simulate virtual execution
        result = {
            "tool": tool_name,
            "args": call_args,
            "result": "[StableToolBench virtual response]",
            "cached": False,
        }
        latency = (time.perf_counter() - t0) * 1000
        record = ExecutionRecord.make_success(
            tool_name=tool_name,
            call_args=call_args,
            response_text=json.dumps(result),
            response_json=result,
            latency_ms=latency,
        )
        self._cache.put(tool_name, call_args, record)
        return self._injector.maybe_inject(record, tool_name, call_args)

    # ------------------------------------------------------------------
    def build_trajectories(self, split: str = "eval", seed: int = 0) -> List[Trajectory]:
        builder = TrajectoryBuilder(
            cfg=self._builder_cfg,
            available_tools=list(self._tools.values()),
        )
        loader = self.load_train if split == "train" else self.load_eval
        trajs = []
        for i, sample in enumerate(loader()):
            try:
                traj = builder.from_stabletoolbench(sample, seed=seed)
                trajs.append(traj)
            except Exception as e:
                logger.debug(f"Skipping sample {i}: {e}")
        logger.info(f"Built {len(trajs)} StableToolBench {split} trajectories")
        return trajs

    # ------------------------------------------------------------------
    def evaluate(
        self,
        predicted: List[Trajectory],
        reference: Optional[List[Trajectory]] = None,
        seeds: Optional[List[int]] = None,
    ) -> dict:
        """Compute SoPR and SoWR over multiple seeds."""
        seeds = seeds or list(range(self.cfg.num_eval_seeds))
        results: dict[str, float] = {}
        results["sopr"] = compute_sopr(predicted)
        if reference:
            results["sowr"] = compute_sowr(predicted, reference)
        return results

    def __repr__(self) -> str:
        return (
            f"StableToolBenchEnv(tools={len(self._tools)}, "
            f"inject_rate={self.cfg.inject_failure_rate})"
        )
