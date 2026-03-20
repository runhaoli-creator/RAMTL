"""
trajectory_builder.py  –  Converts raw dataset samples into RAMTL step sequences.

A trajectory is a sequence of steps:
  Thought → SchemaLookup → ToolCall JSON → Observation → (repeat) → FinalAnswer

Gold role labels are heuristically assigned:
  "plan"          → planner
  "retrieve"      → retriever
  "call_tool"     → executor
  "verify"        → verifier
  "recover"       → recovery
  "finalize"      → planner  (default)
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.models.tool_state import (
    ExecutionRecord,
    ToolCallStep,
    ToolSpec,
    Trajectory,
    ErrorType,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Action → role heuristic mapping
# ---------------------------------------------------------------------------

ACTION_TO_ROLE: dict[str, str] = {
    "plan": "planner",
    "decompose": "planner",
    "select_tools": "planner",
    "retrieve": "retriever",
    "search_api": "retriever",
    "compress_schema": "retriever",
    "call_tool": "executor",
    "execute": "executor",
    "format_call": "executor",
    "verify": "verifier",
    "validate": "verifier",
    "check_output": "verifier",
    "recover": "recovery",
    "retry": "recovery",
    "switch_api": "recovery",
    "backtrack": "recovery",
    "finalize": "planner",
    "answer": "planner",
}


def heuristic_role(action: str, observation: Optional[ExecutionRecord] = None) -> str:
    """Assign a gold role label from the action type and observation."""
    if observation and observation.is_error:
        return "recovery"
    return ACTION_TO_ROLE.get(action.lower(), "executor")


# ---------------------------------------------------------------------------
# Step text formatting
# ---------------------------------------------------------------------------

THOUGHT_RE = re.compile(r"Thought:\s*(.*?)(?=\nAction:|$)", re.DOTALL)
ACTION_RE = re.compile(r"Action:\s*(\w+)", re.DOTALL)
TOOL_RE = re.compile(r"Tool:\s*(\w+)", re.DOTALL)
ARGS_RE = re.compile(r"Args:\s*(\{.*?\})", re.DOTALL)
OBS_RE = re.compile(r"Observation:\s*(.*?)(?=\nThought:|$)", re.DOTALL)
FINAL_RE = re.compile(r"Final Answer:\s*(.*?)$", re.DOTALL)


def parse_react_text(text: str) -> List[Dict[str, Any]]:
    """
    Parse a ReAct-format text block into a list of step dicts.
    Handles both ToolBench-style and API-Bank-style formatting.
    """
    steps = []
    # Split on Thought: boundaries
    blocks = re.split(r"\n(?=Thought:)", text.strip())
    for block in blocks:
        step: dict = {}
        m = THOUGHT_RE.search(block)
        step["thought"] = m.group(1).strip() if m else ""

        m = ACTION_RE.search(block)
        step["action"] = m.group(1).strip() if m else "finalize"

        m = TOOL_RE.search(block)
        step["tool_name"] = m.group(1).strip() if m else None

        m = ARGS_RE.search(block)
        if m:
            try:
                step["tool_args"] = json.loads(m.group(1))
                step["tool_args_raw"] = m.group(1)
            except json.JSONDecodeError:
                step["tool_args"] = {}
                step["tool_args_raw"] = m.group(1)
        else:
            step["tool_args"] = {}
            step["tool_args_raw"] = ""

        m = OBS_RE.search(block)
        if m:
            obs_text = m.group(1).strip()
            try:
                obs_json = json.loads(obs_text)
                step["observation"] = ExecutionRecord.make_success(
                    tool_name=step.get("tool_name", ""),
                    call_args=step.get("tool_args", {}),
                    response_text=obs_text,
                    response_json=obs_json,
                )
            except json.JSONDecodeError:
                if any(e in obs_text.lower() for e in ["error", "timeout", "unavailable"]):
                    err_type = (
                        ErrorType.TIMEOUT if "timeout" in obs_text.lower()
                        else ErrorType.API_UNAVAILABLE if "unavailable" in obs_text.lower()
                        else ErrorType.UNKNOWN
                    )
                    step["observation"] = ExecutionRecord.make_error(
                        tool_name=step.get("tool_name", ""),
                        call_args=step.get("tool_args", {}),
                        error_type=err_type,
                        error_message=obs_text,
                    )
                else:
                    step["observation"] = ExecutionRecord.make_success(
                        tool_name=step.get("tool_name", ""),
                        call_args=step.get("tool_args", {}),
                        response_text=obs_text,
                    )
        else:
            step["observation"] = None

        step["gold_role"] = heuristic_role(step["action"], step.get("observation"))
        steps.append(step)

    return steps


# ---------------------------------------------------------------------------
# TrajectoryBuilder
# ---------------------------------------------------------------------------

@dataclass
class TrajectoryBuilderConfig:
    max_steps: int = 20
    max_schema_tokens: int = 512
    include_examples: bool = False
    inject_failure_rate: float = 0.0   # 0 = no injection; >0 for stability training
    failure_types: List[str] = None    # types to inject

    def __post_init__(self):
        if self.failure_types is None:
            self.failure_types = [
                "timeout", "api_unavailable", "schema_drift",
                "malformed_output", "stale_cache",
            ]


class TrajectoryBuilder:
    """Converts raw dataset dicts into normalised Trajectory objects."""

    def __init__(self, cfg: TrajectoryBuilderConfig, available_tools: List[ToolSpec]):
        self.cfg = cfg
        self.tools: dict[str, ToolSpec] = {t.tool_name: t for t in available_tools}

    # ------------------------------------------------------------------
    def from_toolbench(self, sample: dict, seed: int = 0) -> Trajectory:
        """
        Convert a ToolBench sample to a Trajectory.

        Expected keys: query, answer_texts, process_list (list of step dicts)
        Also supports: tools (list of per-sample tool dicts with 'name' key),
                       available_tools (list of tool name strings)
        """
        task_id = sample.get("query_id", sample.get("id", sample.get("task_id", "unknown")))
        query = sample.get("query", sample.get("user_request", ""))

        # Determine available tool names: prefer per-sample 'tools' or 'available_tools'
        # over extracting from process_list
        tool_names: list = []
        if sample.get("available_tools"):
            # Already a list of tool name strings (from our processed data)
            tool_names = list(sample["available_tools"])
        elif sample.get("tools"):
            # Rich tool spec dicts with 'name' key
            tool_names = [
                t.get("name", t.get("tool_name", ""))
                for t in sample["tools"]
                if isinstance(t, dict)
            ]
        else:
            # Fallback: extract from process_list steps
            tool_names = list(set(
                s.get("tool_name", "") for s in sample.get("process_list", []) if s.get("tool_name")
            ))

        traj = Trajectory(
            task_id=str(task_id),
            query=query,
            dataset="toolbench",
            available_tools=[t for t in tool_names if t],
            seed=seed,
        )

        for raw_step in sample.get("process_list", [])[:self.cfg.max_steps]:
            step = self._build_step_from_raw(raw_step)
            traj.append_step(step)

        traj.final_answer = sample.get("final_answer", "")
        traj.is_solved = bool(traj.final_answer)
        traj.total_tokens = sample.get("total_tokens", 0)
        return traj

    def from_apibank(self, sample: dict, seed: int = 0) -> Trajectory:
        """
        Convert an API-Bank sample to a Trajectory.

        Expected keys: id, query, api_list, conversation (list of turns)
        Also supports: available_tools (list of tool name strings from processed data)
        """
        task_id = str(sample.get("id", sample.get("task_id", "unknown")))
        query = sample.get("query", "")

        # Determine available tool names
        tool_names: list = []
        if sample.get("available_tools"):
            tool_names = list(sample["available_tools"])
        elif sample.get("api_list"):
            tool_names = list(sample["api_list"])

        traj = Trajectory(
            task_id=task_id,
            query=query,
            dataset="apibank",
            available_tools=[t for t in tool_names if t],
            seed=seed,
        )

        # API-Bank uses a conversation format; extract tool-call turns
        for turn in sample.get("conversation", [])[:self.cfg.max_steps]:
            if turn.get("role") == "assistant":
                raw_text = turn.get("content", "")
                parsed_steps = parse_react_text(raw_text)
                for raw_step in parsed_steps:
                    step = ToolCallStep(
                        role=raw_step.get("gold_role", "executor"),
                        thought=raw_step.get("thought", ""),
                        action=raw_step.get("action", "finalize"),
                        tool_name=raw_step.get("tool_name"),
                        tool_args=raw_step.get("tool_args", {}),
                        tool_args_raw=raw_step.get("tool_args_raw", ""),
                        observation=raw_step.get("observation"),
                        gold_role=raw_step.get("gold_role"),
                    )
                    traj.append_step(step)

        traj.final_answer = sample.get("final_answer", "")
        traj.is_solved = bool(traj.final_answer)
        return traj

    def from_stabletoolbench(self, sample: dict, seed: int = 0) -> Trajectory:
        """
        Convert a StableToolBench sample.

        Expected keys: query_id, query, answer, process (list of steps)
        May include virtual_api=True and cached_responses.
        Also supports: tools (list of per-sample tool dicts), available_tools (list of names)
        """
        task_id = str(sample.get("query_id", sample.get("task_id", "unknown")))
        query = sample.get("query", sample.get("user_request", ""))

        # Determine available tool names
        tool_names: list = []
        if sample.get("available_tools"):
            tool_names = list(sample["available_tools"])
        elif sample.get("tools"):
            tool_names = [
                t.get("name", t.get("tool_name", ""))
                for t in sample["tools"]
                if isinstance(t, dict)
            ]

        traj = Trajectory(
            task_id=task_id,
            query=query,
            dataset="stabletoolbench",
            available_tools=[t for t in tool_names if t],
            seed=seed,
        )

        for raw_step in sample.get("process", [])[:self.cfg.max_steps]:
            step = self._build_step_from_raw(raw_step, is_stable=True)
            traj.append_step(step)

        traj.final_answer = sample.get("answer", "")
        traj.is_solved = bool(traj.final_answer)
        return traj

    # ------------------------------------------------------------------
    def _build_step_from_raw(self, raw: dict, is_stable: bool = False) -> ToolCallStep:
        action = raw.get("action", raw.get("role", "call_tool"))
        tool_name = raw.get("tool_name") or raw.get("api_name")
        args = raw.get("tool_input", raw.get("args", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}

        obs_raw = raw.get("observation", raw.get("output", ""))
        if obs_raw:
            if isinstance(obs_raw, dict):
                obs = ExecutionRecord.make_success(
                    tool_name=tool_name or "",
                    call_args=args,
                    response_text=json.dumps(obs_raw),
                    response_json=obs_raw,
                    is_cached=is_stable and raw.get("cached", False),
                )
            elif isinstance(obs_raw, str):
                if any(e in obs_raw.lower() for e in ["error", "timeout", "unavailable"]):
                    et = ErrorType.TIMEOUT if "timeout" in obs_raw.lower() else ErrorType.UNKNOWN
                    obs = ExecutionRecord.make_error(
                        tool_name=tool_name or "",
                        call_args=args,
                        error_type=et,
                        error_message=obs_raw,
                    )
                else:
                    try:
                        obs_json = json.loads(obs_raw)
                    except Exception:
                        obs_json = None
                    obs = ExecutionRecord.make_success(
                        tool_name=tool_name or "",
                        call_args=args,
                        response_text=obs_raw,
                        response_json=obs_json,
                        is_cached=is_stable and raw.get("cached", False),
                    )
            else:
                obs = None
        else:
            obs = None

        gold_role = heuristic_role(action, obs)
        return ToolCallStep(
            role=gold_role,
            thought=raw.get("thought", raw.get("observation", "")),
            action=action,
            tool_name=tool_name,
            tool_args=args,
            tool_args_raw=json.dumps(args),
            observation=obs,
            gold_role=gold_role,
        )

    # ------------------------------------------------------------------
    def to_training_text(self, traj: Trajectory) -> str:
        """
        Render a trajectory as a training text string:
          [THOUGHT] ... [SCHEMA] ... [CALL] ... [OBS] ... [ANSWER]
        """
        parts = [f"Task: {traj.query}\n"]
        for step in traj.steps:
            if step.thought:
                parts.append(f"Thought: {step.thought}")
            if step.action not in ("finalize", "answer"):
                if step.tool_name:
                    schema_txt = ""
                    if step.tool_name in self.tools:
                        schema_txt = self.tools[step.tool_name].to_compact_text()
                    parts.append(f"Schema: {schema_txt}")
                args_str = json.dumps(step.tool_args, ensure_ascii=False)
                parts.append(f"Action: {step.action}")
                if step.tool_name:
                    parts.append(f"Tool: {step.tool_name}")
                    parts.append(f"Args: {args_str}")
                if step.observation:
                    obs = step.observation
                    if obs.is_error:
                        parts.append(f"Observation: ERROR({obs.error_type.value}): {obs.error_message}")
                    else:
                        parts.append(f"Observation: {obs.response_text[:512]}")
        parts.append(f"Final Answer: {traj.final_answer}")
        return "\n".join(parts)
