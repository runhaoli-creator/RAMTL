"""
adaptive_inference.py  –  RAMTL adaptive decoding with role-routed adapters.

At each decoding step:
  1. Extract final-token hidden state from the backbone.
  2. Feed to router with tool schema summary + prev action + failure flags.
  3. Activate the winning LoRA adapter (or blend top-2 for soft routing).
  4. Continue generation.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Patch: transformers >=5.x removed DynamicCache.from_legacy_cache.
# Some model implementations (e.g. Phi-3) still call it during .generate().
# ---------------------------------------------------------------------------
try:
    from transformers import DynamicCache as _DC
    if not hasattr(_DC, "from_legacy_cache"):
        @classmethod  # type: ignore[misc]
        def _from_legacy_cache(cls, past_key_values=None, **kwargs):
            if past_key_values is None:
                return cls()
            cache = cls()
            for layer_kv in past_key_values:
                k, v = layer_kv
                cache.update(k, v, layer_idx=len(cache))
            return cache
        _DC.from_legacy_cache = _from_legacy_cache  # type: ignore[attr-defined]
        if not hasattr(_DC, "to_legacy_cache"):
            def _to_legacy_cache(self):
                return tuple(
                    (self.key_cache[i], self.value_cache[i])
                    for i in range(len(self))
                )
            _DC.to_legacy_cache = _to_legacy_cache  # type: ignore[attr-defined]
    # Patch get_usable_length (removed in transformers >=5.x, replaced by get_seq_length)
    if not hasattr(_DC, "get_usable_length"):
        def _get_usable_length(self, new_seq_len: int, layer_idx: int = 0) -> int:
            return self.get_seq_length(layer_idx)
        _DC.get_usable_length = _get_usable_length  # type: ignore[attr-defined]
except ImportError:
    pass

from src.models.tool_state import (
    ExecutionRecord,
    ToolCallStep,
    ToolSpec,
    Trajectory,
    ErrorType,
)
from src.models.role_adapters import ROLE_NAMES
from src.models.router import RoleRouter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class InferenceConfig:
    mode: str = "ramtl"          # "ramtl" | "react" | "prompt_role" | "toolbench" | "got"
    temperature: float = 0.6
    top_p: float = 0.95
    max_new_tokens: int = 512
    max_steps: int = 15
    routing_mode: str = "top2"   # "single" | "top2" | "soft"
    # Failure recovery
    max_retries: int = 3
    retry_delay_s: float = 1.0
    # Logging
    log_dir: str = "outputs/inference_logs"
    seed: int = 42


# ---------------------------------------------------------------------------
# Role prompts for prompt_role_baseline
# ---------------------------------------------------------------------------

ROLE_SYSTEM_PROMPTS: dict[str, str] = {
    "planner": (
        "You are a planning agent. Your job is to decompose the user's task into "
        "a sequence of tool calls and reason about which tools to use."
    ),
    "retriever": (
        "You are a retrieval agent. Your job is to search for relevant API schemas, "
        "compress tool descriptions, and identify the best-matching tool for each subtask."
    ),
    "executor": (
        "You are an execution agent. Your job is to format tool calls as valid JSON "
        "arguments and invoke the correct tool with precisely correct arguments."
    ),
    "verifier": (
        "You are a verification agent. Your job is to check tool outputs for correctness, "
        "detect hallucinations, and validate that the response satisfies the task."
    ),
    "recovery": (
        "You are a recovery agent. Your job is to handle API failures, timeouts, and "
        "schema mismatches by retrying, switching to alternative APIs, or backtracking."
    ),
}


# ---------------------------------------------------------------------------
# RAMTL adaptive inference
# ---------------------------------------------------------------------------

class RAMTLInference:
    """
    Core RAMTL adaptive inference loop.

    For each step:
      1. Build prompt context (task + schema subset + history).
      2. Forward pass to get hidden state.
      3. Router decides role → activate adapter.
      4. Generate next action tokens.
      5. Parse action, execute tool, record observation.
      6. Repeat until "finalize" or max_steps.
    """

    def __init__(
        self,
        adapter_bank,
        router: RoleRouter,
        tokenizer,
        tool_env,          # Any of the three envs
        cfg: InferenceConfig,
    ):
        self.adapter_bank = adapter_bank
        self.router = router
        self.tokenizer = tokenizer
        self.tool_env = tool_env
        self.cfg = cfg
        self.device = next(adapter_bank.model.parameters()).device

    # ------------------------------------------------------------------
    def _get_hidden_state(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run a forward pass and return the final-token hidden state."""
        with torch.no_grad():
            outputs = self.adapter_bank.model(
                input_ids=input_ids.to(self.device),
                output_hidden_states=True,
                use_cache=False,         # avoid legacy-cache issues on some models
            )
        return outputs.hidden_states[-1][:, -1, :].float()   # (B, H)

    def _get_schema_summary(self, tool_specs: List[ToolSpec]) -> torch.Tensor:
        """
        Build a schema summary tensor by mean-pooling tool schema text
        through the backbone's word embeddings.

        Falls back to zero vector if schema_encoder is not available.
        """
        H = self.router.cfg.hidden_size
        if not hasattr(self, '_schema_encoder') or self._schema_encoder is None:
            # Build schema encoder on first call
            try:
                embed_layer = self.adapter_bank.model.get_input_embeddings()
                from src.models.router import SchemaEncoder
                self._schema_encoder = SchemaEncoder(embed_layer, H).to(self.device)
                self._schema_encoder.eval()
            except Exception:
                self._schema_encoder = None
                return torch.zeros(1, H, device=self.device)

        # Encode tool schemas as text -> token ids -> mean-pooled embeddings
        schema_text = " | ".join(
            t.to_compact_text() if hasattr(t, 'to_compact_text') else str(t)
            for t in (tool_specs[:10] if tool_specs else [])
        )
        if not schema_text:
            return torch.zeros(1, H, device=self.device)

        enc = self.tokenizer(
            schema_text, return_tensors="pt", truncation=True,
            max_length=256, padding="max_length",
        )
        token_ids = enc["input_ids"].to(self.device)
        attn_mask = enc["attention_mask"].to(self.device)
        with torch.no_grad():
            summary = self._schema_encoder(token_ids, attn_mask)  # (1, H)
        return summary

    def _route(
        self,
        hidden: torch.Tensor,
        schema_summary: torch.Tensor,
        prev_action_id: int,
        failure_flags: List[int],
    ) -> Tuple[str, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run router and return (role_name, weights, indices)."""
        pa = torch.tensor([prev_action_id], dtype=torch.long, device=self.device)
        ff = torch.tensor([failure_flags], dtype=torch.float, device=self.device)
        with torch.no_grad():
            weights, indices, _ = self.router(hidden, schema_summary, pa, ff)
        if self.cfg.routing_mode == "single":
            role_idx = int(indices[0].item())
        else:
            # top-2: pick highest weight
            role_idx = int(indices[0][0].item())
        role = ROLE_NAMES[min(role_idx, len(ROLE_NAMES) - 1)]
        return role, weights.detach().cpu(), indices.detach().cpu()

    def _generate(self, prompt: str, active_role: str) -> str:
        """Generate next tokens with the active role adapter."""
        self.adapter_bank.set_active_role(active_role)
        enc = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=3900
        ).to(self.device)
        with torch.no_grad():
            out = self.adapter_bank.model.generate(
                **enc,
                max_new_tokens=self.cfg.max_new_tokens,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = out[0][enc["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def _parse_action(self, text: str) -> Tuple[str, Optional[str], dict]:
        """
        Parse generated text to extract (action, tool_name, tool_args).
        Returns ("continue", None, {}) if no structured action found,
        so the loop keeps running instead of prematurely finalizing.
        """
        import re
        action_m = re.search(r"Action:\s*([\w\-\.]+)", text)
        action = action_m.group(1) if action_m else "continue"

        # Check for finalize/answer signals in free-form text
        if not action_m and ("final answer" in text.lower() or text.strip().lower().startswith("answer:")):
            action = "finalize"

        tool_m = re.search(r"Tool:\s*([\w\-\.\/]+)", text)
        tool_name = tool_m.group(1) if tool_m else None
        # Also try "Action Input:" format used by DFSDT/ToolBench
        args_m = re.search(r"Args:\s*(\{.*?\})", text, re.DOTALL)
        if not args_m:
            args_m = re.search(r"Action Input:\s*(\{.*?\})", text, re.DOTALL)
        if args_m:
            try:
                args = json.loads(args_m.group(1))
            except Exception:
                args = {}
        else:
            args = {}
        return action, tool_name, args

    # ------------------------------------------------------------------
    def run(
        self,
        task_id: str,
        query: str,
        available_tools: List[ToolSpec],
        seed: int = 0,
    ) -> Trajectory:
        """Run the full RAMTL inference loop for one task."""
        traj = Trajectory(
            task_id=task_id,
            query=query,
            dataset=getattr(self.tool_env, "cfg", object).__class__.__name__.lower(),
            available_tools=[t.tool_name for t in available_tools],
            backbone=getattr(self.adapter_bank.cfg, "backbone_name", ""),
            method="ramtl",
            seed=seed,
        )

        # Build initial prompt
        schema_text = "\n".join(t.to_compact_text() for t in available_tools[:10])
        prompt = (
            f"You are a tool-use agent. Use the available tools to solve the task.\n"
            f"Available tools:\n{schema_text}\n\nTask: {query}\n\nThought:"
        )

        prev_action_id = 0
        failure_flags = [0, 0, 0, 0]
        schema_summary = self._get_schema_summary(available_tools)

        t_start = time.perf_counter()
        for step_i in range(self.cfg.max_steps):
            # Get hidden state
            enc = self.tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=3900
            )
            hidden = self._get_hidden_state(enc["input_ids"])

            # Route — now returns (role, weights, indices)
            role, r_weights, r_indices = self._route(
                hidden, schema_summary, prev_action_id, failure_flags
            )
            logger.debug(f"Step {step_i}: role={role}")

            # Generate
            generated = self._generate(prompt, role)

            # Parse
            action, tool_name, tool_args = self._parse_action(generated)

            # Execute tool whenever a tool_name was parsed, regardless of action
            obs: Optional[ExecutionRecord] = None
            if tool_name:
                for attempt in range(self.cfg.max_retries):
                    obs = self.tool_env.execute(tool_name, tool_args, attempt_number=attempt)
                    if not obs.is_error:
                        break
                    failure_flags = obs.failure_flags()
                    prev_action_id = 4  # recovery
                    time.sleep(self.cfg.retry_delay_s)

            # Build step — store router weights & indices
            step = ToolCallStep(
                role=role,
                thought=generated.split("Action:")[0].strip(),
                action=action,
                tool_name=tool_name,
                tool_args=tool_args,
                tool_args_raw=json.dumps(tool_args),
                observation=obs,
                router_weights=r_weights.tolist() if r_weights is not None else None,
                router_indices=r_indices.tolist() if r_indices is not None else None,
            )
            traj.append_step(step)

            # Update failure flags and prev_action
            if obs:
                failure_flags = obs.failure_flags()
            prev_action_id = ROLE_NAMES.index(role) if role in ROLE_NAMES else 0

            # Update prompt
            obs_text = ""
            if obs:
                obs_text = (
                    f"Observation: ERROR({obs.error_type.value}): {obs.error_message}"
                    if obs.is_error
                    else f"Observation: {obs.response_text[:256]}"
                )
            prompt += f" {generated}\n{obs_text}\nThought:"

            if action in ("finalize", "answer"):
                import re
                final_m = re.search(r"Final Answer:\s*(.*?)$", generated, re.DOTALL)
                traj.final_answer = final_m.group(1).strip() if final_m else generated.strip()
                has_successful_call = any(
                    s.tool_name and s.observation and not s.observation.is_error
                    for s in traj.steps
                )
                traj.is_solved = has_successful_call and bool(traj.final_answer)
                break

        # ── Fallback: max_steps exhausted without explicit finalize ──────
        if not traj.final_answer:
            # Try to extract answer from the last generated text
            import re
            last_text = traj.steps[-1].thought if traj.steps else ""
            final_m = re.search(r"Final Answer:\s*(.*?)$", last_text, re.DOTALL)
            traj.final_answer = final_m.group(1).strip() if final_m else last_text.strip()

        if not traj.is_solved:
            has_successful_call = any(
                s.tool_name and s.observation and not s.observation.is_error
                for s in traj.steps
            )
            traj.is_solved = has_successful_call and bool(traj.final_answer)

        traj.total_tokens = sum(
            len(self.tokenizer.encode(s.thought + (s.tool_args_raw or "")))
            for s in traj.steps
        )
        traj.latency_s = time.perf_counter() - t_start
        return traj

