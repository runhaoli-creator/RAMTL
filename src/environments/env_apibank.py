"""
env_apibank.py  –  API-Bank environment wrapper.

Normalises API-Bank data to the common ToolSpec / ExecutionRecord abstraction.

References
----------
  API-Bank: https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/api-bank
  • 73 API tools
  • 314 annotated dialogues (eval)
  • 753 annotated API calls
  • Training set: 1,888 dialogues, 2,138 APIs, 1,000 domains
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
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


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ApiBankConfig:
    data_dir: str = "data/raw/apibank"
    tool_spec_file: str = "api_data.json"      # API-Bank tool definitions
    train_file: str = "train_dialogs.jsonl"
    eval_file: str = "eval_dialogs.jsonl"
    cache_dir: str = "data/cache/apibank"
    max_retries: int = 3
    timeout_s: float = 30.0
    inject_failure_rate: float = 0.0           # For stability training
    seed: int = 42


# ---------------------------------------------------------------------------
# Tool spec normalisation
# ---------------------------------------------------------------------------

def _parse_apibank_arg(arg_name: str, arg_info: Any) -> ArgSchema:
    if isinstance(arg_info, dict):
        return ArgSchema(
            name=arg_name,
            dtype=arg_info.get("type", "string"),
            description=arg_info.get("description", ""),
            required=arg_info.get("required", True),
            default=arg_info.get("default"),
            enum=arg_info.get("enum"),
        )
    return ArgSchema(name=arg_name, dtype="string", description=str(arg_info))


def parse_apibank_tool(raw: dict) -> ToolSpec:
    """Convert an API-Bank API dict to ToolSpec."""
    api_name = raw.get("api_name", raw.get("name", "unknown"))
    description = raw.get("api_description", raw.get("description", ""))
    params = raw.get("parameters", raw.get("required_parameters", {}))
    if isinstance(params, list):
        args = [_parse_apibank_arg(p["name"], p) for p in params]
    elif isinstance(params, dict):
        args = [_parse_apibank_arg(k, v) for k, v in params.items()]
    else:
        args = []

    examples = []
    if "examples" in raw:
        examples = raw["examples"]

    return ToolSpec(
        tool_name=api_name,
        description=description,
        args_schema=args,
        auth={},
        examples=examples,
        endpoint=raw.get("endpoint"),
        category=raw.get("domain", raw.get("category")),
    )


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class ApiBankEnv:
    """
    API-Bank environment.

    Provides:
      • load_tools()       → List[ToolSpec]
      • load_train()       → Iterator[dict]
      • load_eval()        → Iterator[dict]
      • execute(spec, args)→ ExecutionRecord
      • build_trajectories() → List[Trajectory]
    """

    def __init__(self, cfg: ApiBankConfig):
        self.cfg = cfg
        self._tools: dict[str, ToolSpec] = {}
        self._builder_cfg = TrajectoryBuilderConfig(
            inject_failure_rate=cfg.inject_failure_rate,
        )
        self._load_tools()

    # ------------------------------------------------------------------
    def _load_tools(self) -> None:
        spec_path = Path(self.cfg.data_dir) / self.cfg.tool_spec_file
        if not spec_path.exists():
            logger.warning(f"API-Bank tool spec not found at {spec_path}. Using empty tool set.")
            return
        with open(spec_path) as f:
            raw = json.load(f)
        apis = raw if isinstance(raw, list) else raw.get("apis", raw.get("tools", []))
        for a in apis:
            spec = parse_apibank_tool(a)
            self._tools[spec.tool_name] = spec
        logger.info(f"Loaded {len(self._tools)} API-Bank tools")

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
        yield from self._iter_jsonl(str(Path(self.cfg.data_dir) / self.cfg.train_file))

    def load_eval(self) -> Iterator[dict]:
        yield from self._iter_jsonl(str(Path(self.cfg.data_dir) / self.cfg.eval_file))

    # ------------------------------------------------------------------
    def execute(
        self,
        tool_name: str,
        call_args: Dict[str, Any],
        attempt_number: int = 0,
    ) -> ExecutionRecord:
        """
        Execute a tool call.  Returns ExecutionRecord.

        In the API-Bank setting calls are simulated against the local data;
        for real calls swap in an actual HTTP client here.
        """
        t0 = time.perf_counter()

        if tool_name not in self._tools:
            return ExecutionRecord.make_error(
                tool_name=tool_name,
                call_args=call_args,
                error_type=ErrorType.API_UNAVAILABLE,
                error_message=f"Tool '{tool_name}' not in registry",
                attempt_number=attempt_number,
            )

        spec = self._tools[tool_name]
        # Validate required args
        missing = [a.name for a in spec.args_schema if a.required and a.name not in call_args]
        if missing:
            return ExecutionRecord.make_error(
                tool_name=tool_name,
                call_args=call_args,
                error_type=ErrorType.SCHEMA_MISMATCH,
                error_message=f"Missing required args: {missing}",
                attempt_number=attempt_number,
            )

        # Simulate execution (returns a placeholder response for offline use)
        latency = (time.perf_counter() - t0) * 1000
        response = {
            "tool": tool_name,
            "args": call_args,
            "result": "[simulated API-Bank response]",
        }
        return ExecutionRecord.make_success(
            tool_name=tool_name,
            call_args=call_args,
            response_text=json.dumps(response),
            response_json=response,
            latency_ms=latency,
        )

    # ------------------------------------------------------------------
    def build_trajectories(self, split: str = "train", seed: int = 0) -> List[Trajectory]:
        """Load all samples and convert to Trajectory objects."""
        builder = TrajectoryBuilder(
            cfg=self._builder_cfg,
            available_tools=list(self._tools.values()),
        )
        loader = self.load_train if split == "train" else self.load_eval
        trajs = []
        for i, sample in enumerate(loader()):
            try:
                traj = builder.from_apibank(sample, seed=seed)
                trajs.append(traj)
            except Exception as e:
                logger.debug(f"Skipping sample {i}: {e}")
        logger.info(f"Built {len(trajs)} API-Bank {split} trajectories")
        return trajs

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return f"ApiBankEnv(tools={len(self._tools)}, dir={self.cfg.data_dir})"
