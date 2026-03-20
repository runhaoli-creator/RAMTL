"""
role_adapters.py  –  Five role-specific LoRA adapters (+ optional 6th hybrid bank).

Roles
-----
  0  planner    – high-level task decomposition and tool selection planning
  1  retriever  – schema lookup, API search, context compression
  2  executor   – tool-call formatting, argument grounding, JSON generation
  3  verifier   – output validation, contract checking, hallucination detection
  4  recovery   – failure handling, retry logic, API switching, backtracking

The 6th slot (index 5) is an optional "hybrid" bank used for mixture-of-LoRA fusion
experiments.  It is *not* created unless `enable_hybrid_bank=True`.

All adapters share the same LoRA rank/alpha but maintain independent weight matrices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    PeftModel,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Role definitions
# ---------------------------------------------------------------------------

ROLE_NAMES: list[str] = ["planner", "retriever", "executor", "verifier", "recovery"]
ROLE_IDX: dict[str, int] = {name: i for i, name in enumerate(ROLE_NAMES)}
HYBRID_ROLE_NAME: str = "hybrid"
NUM_CORE_ROLES: int = len(ROLE_NAMES)          # 5
NUM_ROLES_WITH_HYBRID: int = NUM_CORE_ROLES + 1  # 6


@dataclass
class LoraAdapterConfig:
    """Per-role LoRA configuration (all roles share same rank/alpha by default)."""

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    # Injected externally from backbone registry
    target_modules: List[str] = field(default_factory=list)
    # Optional per-role overrides (unused by default)
    r_overrides: Dict[str, int] = field(default_factory=dict)


@dataclass
class RoleAdapterBankConfig:
    """Configuration for the full adapter bank."""

    num_roles: int = NUM_CORE_ROLES           # 5 (main experiment)
    enable_hybrid_bank: bool = False
    lora: LoraAdapterConfig = field(default_factory=LoraAdapterConfig)
    adapter_save_dir: Optional[str] = None


class RoleAdapterBank:
    """
    Creates and manages N role-specific LoRA adapters on top of a backbone model.

    The base model must already be prepared for k-bit training via bitsandbytes
    (i.e., loaded with BitsAndBytesConfig).  Each adapter is a separate PEFT
    adapter name registered on the same underlying model.

    Usage
    -----
        bank = RoleAdapterBank(base_model, target_modules, cfg)
        # Activate planner adapter:
        bank.set_active_role("planner")
        # Forward pass now runs with planner LoRA weights.
    """

    def __init__(
        self,
        base_model,
        target_modules: List[str],
        cfg: RoleAdapterBankConfig,
    ):
        self.cfg = cfg
        self.target_modules = target_modules
        self._role_names: list[str] = self._build_role_list()
        self._active_role: Optional[str] = None

        self.model = self._attach_adapters(base_model)

    # ------------------------------------------------------------------
    def _build_role_list(self) -> list[str]:
        roles = list(ROLE_NAMES[: self.cfg.num_roles])
        if self.cfg.enable_hybrid_bank:
            roles.append(HYBRID_ROLE_NAME)
        return roles

    def _make_lora_config(self, role: str) -> LoraConfig:
        r = self.cfg.lora.r_overrides.get(role, self.cfg.lora.r)
        return LoraConfig(
            r=r,
            lora_alpha=self.cfg.lora.lora_alpha,
            target_modules=self.target_modules,
            lora_dropout=self.cfg.lora.lora_dropout,
            bias=self.cfg.lora.bias,
            task_type=getattr(TaskType, self.cfg.lora.task_type),
        )

    def _attach_adapters(self, base_model):
        """
        Iteratively adds one PEFT adapter per role to the model.
        The first adapter uses get_peft_model; subsequent ones use add_adapter.
        """
        from peft import prepare_model_for_kbit_training

        logger.info("Preparing backbone for k-bit training ...")
        model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=True,
        )

        first_role = self._role_names[0]
        logger.info(f"Attaching first adapter: {first_role}")
        lora_cfg = self._make_lora_config(first_role)
        model = get_peft_model(model, lora_cfg, adapter_name=first_role)

        for role in self._role_names[1:]:
            logger.info(f"Adding adapter: {role}")
            lora_cfg = self._make_lora_config(role)
            model.add_adapter(role, lora_cfg)

        # Default: activate first role
        self._active_role = first_role
        model.set_adapter(first_role)

        total_trainable = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        logger.info(f"Total trainable parameters: {total_trainable / 1e6:.2f}M")
        model.print_trainable_parameters()
        return model

    # ------------------------------------------------------------------
    @property
    def role_names(self) -> list[str]:
        return list(self._role_names)

    @property
    def num_roles(self) -> int:
        return len(self._role_names)

    @property
    def active_role(self) -> Optional[str]:
        return self._active_role

    def set_active_role(self, role: str) -> None:
        if role not in self._role_names:
            raise ValueError(f"Unknown role '{role}'. Available: {self._role_names}")
        self._active_role = role
        self.model.set_adapter(role)

    def set_active_role_by_idx(self, idx: int) -> None:
        self.set_active_role(self._role_names[idx])

    def get_role_idx(self, role: str) -> int:
        return self._role_names.index(role)

    # ------------------------------------------------------------------
    # Mixture-of-LoRA fusion (for hybrid / top-k routing)
    # ------------------------------------------------------------------

    def merge_role_weights(
        self,
        role_weights: torch.Tensor,
        base_model_hidden_states=None,
    ):
        """
        Soft mixture of LoRA adapters via weighted delta-weight sum.

        role_weights : (num_roles,)  simplex weights (summing to 1).

        Performs a manual weighted sum of LoRA deltas W = sum_i w_i * (A_i @ B_i)
        and registers a merged temporary adapter.  This is expensive and intended
        for evaluation / analysis only.
        """
        # Build per-role delta dictionaries
        deltas: list[dict] = []
        for role in self._role_names:
            d: dict = {}
            state = self.model.get_adapter_state_dict(role)
            # Identify paired A/B matrices and compute delta
            a_keys = [k for k in state if "lora_A" in k]
            for a_key in a_keys:
                b_key = a_key.replace("lora_A", "lora_B")
                if b_key in state:
                    A = state[a_key].float()
                    B = state[b_key].float()
                    # scaling: alpha / r
                    scaling = self.cfg.lora.lora_alpha / self.cfg.lora.r
                    d[a_key] = (B @ A) * scaling
            deltas.append(d)

        # Weighted sum of deltas
        w = role_weights.float()
        merged: dict = {}
        for key in deltas[0]:
            merged[key] = sum(w[i] * deltas[i][key] for i in range(len(deltas)))

        return merged

    # ------------------------------------------------------------------
    def save_adapters(self, path: str) -> None:
        logger.info(f"Saving all adapters to {path}")
        self.model.save_pretrained(path)

    def load_adapters(self, path: str) -> None:
        import os
        path = os.path.abspath(path)
        logger.info(f"Loading adapters from {path}")
        for role in self._role_names:
            # PEFT save_pretrained saves each adapter in a subdirectory.
            # Check if role subdirectory exists; if so, load from there.
            role_dir = os.path.join(path, role)
            if os.path.isdir(role_dir) and os.path.exists(
                os.path.join(role_dir, "adapter_model.safetensors")
            ):
                logger.info(f"  Loading adapter '{role}' from {role_dir}")
                self.model.load_adapter(role_dir, adapter_name=role)
            else:
                # Fall back to loading from the parent path (all adapters together)
                logger.info(f"  Loading adapter '{role}' from {path}")
                self.model.load_adapter(path, adapter_name=role)

    def __repr__(self) -> str:
        return (
            f"RoleAdapterBank(roles={self._role_names}, "
            f"r={self.cfg.lora.r}, alpha={self.cfg.lora.lora_alpha})"
        )
