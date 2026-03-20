"""
env_toolbench.py  –  ToolBench environment wrapper.

Normalises ToolBench data to the common ToolSpec / ExecutionRecord abstraction.

References
----------
  ToolBench / ToolLLM: https://github.com/OpenBMB/ToolBench
  • Large-scale open platform for tool learning
  • Includes ToolEval (pass rate / win rate) and neural API retriever
  • DFSDT planning search
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.models.tool_state import (
    ArgSchema,
    ErrorType,
    ExecutionRecord,
    ToolSpec,
    Trajectory,
)
from src.data.trajectory_builder import TrajectoryBuilder, TrajectoryBuilderConfig

logger = logging.getLogger(__name__)


@dataclass
class ToolBenchConfig:
    data_dir: str = "data/raw/toolbench"
    tool_root_dir: str = "data/raw/toolbench/tools"   # ToolBench API JSON directory
    train_file: str = "data/raw/toolbench/train.jsonl"
    eval_file: str = "data/raw/toolbench/eval.jsonl"
    cache_dir: str = "data/cache/toolbench"
    # ToolBench categories
    subsets: List[str] = None  # None = all; or ["G1_instruction", "G2_category", "G3_instruction"]
    max_tools_per_call: int = 5
    inject_failure_rate: float = 0.0
    seed: int = 42

    def __post_init__(self):
        if self.subsets is None:
            self.subsets = ["G1_instruction", "G2_category", "G3_instruction"]


def _parse_toolbench_param(param: dict, default_required: bool = False) -> ArgSchema:
    return ArgSchema(
        name=param.get("name", ""),
        dtype=param.get("type", "string"),
        description=param.get("description", ""),
        required=param.get("required", default_required),
        default=param.get("default"),
    )


def parse_toolbench_tool(raw: dict) -> ToolSpec:
    """Convert a ToolBench tool/API JSON to ToolSpec."""
    # ToolBench API format: {api_name, api_description, required_parameters, optional_parameters}
    tool_name = raw.get("api_name", raw.get("name", "unknown"))
    description = raw.get("api_description", raw.get("description", ""))

    req_params = [_parse_toolbench_param(p, default_required=True) for p in raw.get("required_parameters", [])]
    opt_params = [
        ArgSchema(**{**vars(_parse_toolbench_param(p, default_required=False)), "required": False})
        for p in raw.get("optional_parameters", [])
    ]
    args = req_params + opt_params

    return ToolSpec(
        tool_name=tool_name,
        description=description,
        args_schema=args,
        auth={},
        examples=raw.get("template_response", []),
        endpoint=raw.get("url"),
        category=raw.get("category_name"),
    )


def load_toolbench_tools_from_dir(tools_root: str) -> Dict[str, ToolSpec]:
    """
    Recursively load all ToolBench tool JSON files from the tools directory.
    Directory structure: tools/<category>/<tool_name>.json
    """
    tools: dict[str, ToolSpec] = {}
    root = Path(tools_root)
    if not root.exists():
        logger.warning(f"ToolBench tools dir not found: {root}")
        return tools
    for json_file in root.rglob("*.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)
            # Handle different JSON structures:
            # 1) A list of tool dicts (e.g. all_tools.json)
            # 2) A dict with "api_list" key
            # 3) A single tool dict
            if isinstance(data, list):
                apis = data
            elif isinstance(data, dict):
                apis = data.get("api_list", [data])
            else:
                continue
            for api in apis:
                spec = parse_toolbench_tool(api)
                tools[spec.tool_name] = spec
        except Exception as e:
            logger.debug(f"Skip {json_file}: {e}")
    logger.info(f"Loaded {len(tools)} ToolBench tools from {tools_root}")
    return tools


class ToolBenchEnv:
    """
    ToolBench environment wrapper.

    Provides:
      • load_tools()       → List[ToolSpec]
      • load_train/eval()  → Iterator[dict]
      • execute()          → ExecutionRecord
      • build_trajectories() → List[Trajectory]
    """

    def __init__(self, cfg: ToolBenchConfig):
        self.cfg = cfg
        self._tools: dict[str, ToolSpec] = {}
        self._builder_cfg = TrajectoryBuilderConfig(
            inject_failure_rate=cfg.inject_failure_rate,
        )
        self._load_tools()

    def _load_tools(self) -> None:
        self._tools = load_toolbench_tools_from_dir(self.cfg.tool_root_dir)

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
        t0 = time.perf_counter()
        if tool_name not in self._tools:
            return ExecutionRecord.make_error(
                tool_name=tool_name,
                call_args=call_args,
                error_type=ErrorType.API_UNAVAILABLE,
                error_message=f"Tool '{tool_name}' not in ToolBench registry",
                attempt_number=attempt_number,
            )
        spec = self._tools[tool_name]
        missing = [a.name for a in spec.args_schema if a.required and a.name not in call_args]
        if missing:
            return ExecutionRecord.make_error(
                tool_name=tool_name,
                call_args=call_args,
                error_type=ErrorType.SCHEMA_MISMATCH,
                error_message=f"Missing: {missing}",
                attempt_number=attempt_number,
            )
        latency = (time.perf_counter() - t0) * 1000
        result = {"tool": tool_name, "args": call_args, "result": "[ToolBench simulated]"}
        return ExecutionRecord.make_success(
            tool_name=tool_name,
            call_args=call_args,
            response_text=json.dumps(result),
            response_json=result,
            latency_ms=latency,
        )

    # ------------------------------------------------------------------
    def build_trajectories(self, split: str = "train", seed: int = 0) -> List[Trajectory]:
        builder = TrajectoryBuilder(
            cfg=self._builder_cfg,
            available_tools=list(self._tools.values()),
        )
        loader = self.load_train if split == "train" else self.load_eval
        trajs = []
        for i, sample in enumerate(loader()):
            try:
                traj = builder.from_toolbench(sample, seed=seed)
                trajs.append(traj)
            except Exception as e:
                logger.debug(f"Skipping sample {i}: {e}")
        logger.info(f"Built {len(trajs)} ToolBench {split} trajectories")
        return trajs

    def __repr__(self) -> str:
        return f"ToolBenchEnv(tools={len(self._tools)}, dir={self.cfg.data_dir})"
