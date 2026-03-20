"""
tool_state.py  –  Normalised tool specification and execution record types.

All three environments (API-Bank, ToolBench, StableToolBench) convert their
native objects to these two dataclasses so that all baselines run on the same
abstraction layer.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union


# ---------------------------------------------------------------------------
# Normalised tool spec
# ---------------------------------------------------------------------------

@dataclass
class ArgSchema:
    name: str
    dtype: str                        # "string" | "integer" | "number" | "boolean" | "array" | "object"
    description: str
    required: bool = True
    default: Optional[Any] = None
    enum: Optional[List[Any]] = None  # allowed values

    def to_json_schema_property(self) -> dict:
        prop: dict = {"type": self.dtype, "description": self.description}
        if self.enum:
            prop["enum"] = self.enum
        if self.default is not None:
            prop["default"] = self.default
        return prop


@dataclass
class ToolSpec:
    """
    Normalised tool specification.

    Fields
    ------
    tool_name   : unique identifier used in tool calls
    description : human-readable description for schema retrieval
    args_schema : ordered list of argument specs
    auth        : authentication info (empty dict = no auth)
    examples    : few-shot usage examples
    endpoint    : optional URL / callable identifier
    category    : optional domain/category tag
    """

    tool_name: str
    description: str
    args_schema: List[ArgSchema] = field(default_factory=list)
    auth: Dict[str, str] = field(default_factory=dict)
    examples: List[Dict[str, Any]] = field(default_factory=list)
    endpoint: Optional[str] = None
    category: Optional[str] = None

    # ------------------------------------------------------------------
    def required_args(self) -> List[str]:
        return [a.name for a in self.args_schema if a.required]

    def to_openai_function(self) -> dict:
        """Convert to OpenAI / function-calling format for prompt injection."""
        props = {a.name: a.to_json_schema_property() for a in self.args_schema}
        required = self.required_args()
        return {
            "name": self.tool_name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required,
            },
        }

    def to_compact_text(self) -> str:
        """Short text summary for schema retrieval / context compression."""
        args_txt = ", ".join(
            f"{a.name}({a.dtype})" + ("?" if not a.required else "")
            for a in self.args_schema
        )
        return f"{self.tool_name}({args_txt}): {self.description}"

    @classmethod
    def from_dict(cls, d: dict) -> "ToolSpec":
        args = [ArgSchema(**a) for a in d.get("args_schema", [])]
        return cls(
            tool_name=d["tool_name"],
            description=d.get("description", ""),
            args_schema=args,
            auth=d.get("auth", {}),
            examples=d.get("examples", []),
            endpoint=d.get("endpoint"),
            category=d.get("category"),
        )

    def to_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "description": self.description,
            "args_schema": [vars(a) for a in self.args_schema],
            "auth": self.auth,
            "examples": self.examples,
            "endpoint": self.endpoint,
            "category": self.category,
        }


# ---------------------------------------------------------------------------
# Normalised execution record
# ---------------------------------------------------------------------------

class ErrorType(str, Enum):
    NONE = "none"
    TIMEOUT = "timeout"
    HTTP_ERROR = "http_error"
    SCHEMA_MISMATCH = "schema_mismatch"
    AUTH_FAILED = "auth_failed"
    RATE_LIMIT = "rate_limit"
    API_UNAVAILABLE = "api_unavailable"
    MALFORMED_OUTPUT = "malformed_output"
    SCHEMA_DRIFT = "schema_drift"
    STALE_CACHE = "stale_cache"
    UNKNOWN = "unknown"


@dataclass
class ExecutionRecord:
    """
    Normalised result from calling a single tool.

    Fields
    ------
    status          : "success" | "error"
    latency_ms      : wall-clock time in milliseconds
    response_text   : raw string response
    response_json   : parsed JSON if available (else None)
    error_type      : ErrorType enum value
    error_message   : human-readable error detail
    tool_name       : which tool was called
    call_args       : arguments that were passed
    attempt_number  : retry count (0-indexed)
    is_cached       : True if served from virtual cache (StableToolBench)
    """

    status: str                          # "success" | "error"
    latency_ms: float = 0.0
    response_text: str = ""
    response_json: Optional[Any] = None
    error_type: ErrorType = ErrorType.NONE
    error_message: str = ""
    tool_name: str = ""
    call_args: Dict[str, Any] = field(default_factory=dict)
    attempt_number: int = 0
    is_cached: bool = False
    timestamp: float = field(default_factory=time.time)

    @property
    def is_error(self) -> bool:
        return self.status == "error"

    @property
    def is_timeout(self) -> bool:
        return self.error_type == ErrorType.TIMEOUT

    @property
    def is_schema_drift(self) -> bool:
        return self.error_type == ErrorType.SCHEMA_DRIFT

    def failure_flags(self) -> List[int]:
        """Return [is_error, is_timeout, is_schema_drift, is_retry] as int list."""
        return [
            int(self.is_error),
            int(self.is_timeout),
            int(self.is_schema_drift),
            int(self.attempt_number > 0),
        ]

    def to_dict(self) -> dict:
        d = vars(self).copy()
        d["error_type"] = self.error_type.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ExecutionRecord":
        d = dict(d)
        d["error_type"] = ErrorType(d.get("error_type", "none"))
        # Only keep keys that are valid ExecutionRecord fields
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def make_success(
        cls,
        tool_name: str,
        call_args: dict,
        response_text: str,
        response_json: Any = None,
        latency_ms: float = 0.0,
        is_cached: bool = False,
    ) -> "ExecutionRecord":
        return cls(
            status="success",
            latency_ms=latency_ms,
            response_text=response_text,
            response_json=response_json,
            error_type=ErrorType.NONE,
            tool_name=tool_name,
            call_args=call_args,
            is_cached=is_cached,
        )

    @classmethod
    def make_error(
        cls,
        tool_name: str,
        call_args: dict,
        error_type: ErrorType,
        error_message: str,
        latency_ms: float = 0.0,
        attempt_number: int = 0,
    ) -> "ExecutionRecord":
        return cls(
            status="error",
            latency_ms=latency_ms,
            response_text=error_message,
            error_type=error_type,
            error_message=error_message,
            tool_name=tool_name,
            call_args=call_args,
            attempt_number=attempt_number,
        )


# ---------------------------------------------------------------------------
# Tool-call step (single agent step)
# ---------------------------------------------------------------------------

@dataclass
class ToolCallStep:
    """
    One step in a trajectory.

    Fields
    ------
    role            : role name that handled this step
    thought         : chain-of-thought text (Thought: ...)
    action          : action type  ("call_tool" | "retrieve_schema" | "finalize" | ...)
    tool_name       : tool invoked (None if action != "call_tool")
    tool_args       : raw arguments dict
    tool_args_raw   : original generated JSON string
    observation     : ExecutionRecord from execution
    step_idx        : position in trajectory
    router_weights  : router output weights  (num_roles,)
    router_indices  : selected role indices
    gold_role       : heuristically assigned gold role label
    """

    role: str
    thought: str
    action: str
    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = field(default_factory=dict)
    tool_args_raw: str = ""
    observation: Optional[ExecutionRecord] = None
    step_idx: int = 0
    router_weights: Optional[List[float]] = None
    router_indices: Optional[List[int]] = None
    gold_role: Optional[str] = None

    def to_dict(self) -> dict:
        d = vars(self).copy()
        if self.observation:
            d["observation"] = self.observation.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ToolCallStep":
        d = dict(d)
        if d.get("observation"):
            d["observation"] = ExecutionRecord.from_dict(d["observation"])
        # Only keep keys that are valid ToolCallStep fields
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# Full trajectory
# ---------------------------------------------------------------------------

@dataclass
class Trajectory:
    """Complete multi-step tool-use trajectory."""

    task_id: str
    query: str
    dataset: str                      # "toolbench" | "apibank" | "stabletoolbench"
    available_tools: List[str] = field(default_factory=list)
    steps: List[ToolCallStep] = field(default_factory=list)
    final_answer: str = ""
    is_solved: bool = False
    total_tokens: int = 0
    total_calls: int = 0
    latency_s: float = 0.0            # wall-clock seconds for full trajectory
    seed: int = 0
    backbone: str = ""
    method: str = ""

    def append_step(self, step: ToolCallStep) -> None:
        step.step_idx = len(self.steps)
        self.steps.append(step)
        if step.observation:
            self.total_calls += 1

    def to_jsonl_str(self) -> str:
        d = vars(self).copy()
        d["steps"] = [s.to_dict() for s in self.steps]
        return json.dumps(d)

    @classmethod
    def from_dict(cls, d: dict) -> "Trajectory":
        d = dict(d)
        raw_steps = d.pop("steps", [])
        # Only keep keys that are valid Trajectory fields
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        steps = []
        for s in raw_steps:
            try:
                steps.append(ToolCallStep.from_dict(s))
            except Exception:
                # Minimal fallback step
                steps.append(ToolCallStep(
                    role=s.get("role", "executor"),
                    thought=s.get("thought", str(s)),
                    action=s.get("action", "finalize"),
                    tool_name=s.get("tool_name"),
                    tool_args=s.get("tool_args", {}),
                ))
        obj = cls(**filtered)
        obj.steps = steps
        return obj
