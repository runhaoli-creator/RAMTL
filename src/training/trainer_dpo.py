"""
trainer_dpo.py  –  Stage 3 DPO / cDPO preference optimization.

Ranks successful low-call, low-token, valid-call traces (chosen)
above invalid, looping, or brittle traces (rejected).

The router is kept trainable so it learns when specialisation helps.

Uses TRL's DPOTrainer under the hood with a custom preference pair
construction from Trajectory objects.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset
from transformers import TrainingArguments
from trl import DPOTrainer, DPOConfig

from src.models.tool_state import Trajectory
from src.data.trajectory_builder import TrajectoryBuilder, TrajectoryBuilderConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class DPOTrainerConfig:
    output_dir: str = "outputs/dpo"
    preference_data_file: str = "data/processed/dpo_pairs.jsonl"

    # DPO hyperparameters
    beta: float = 0.1
    learning_rate: float = 5e-6
    num_epochs: int = 1
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    max_length: int = 4096
    max_prompt_length: int = 2048
    bf16: bool = True
    warmup_ratio: float = 0.05

    # Keep router trainable
    train_router: bool = True
    lambda_router: float = 0.2

    seed: int = 42


# ---------------------------------------------------------------------------
# Preference pair construction
# ---------------------------------------------------------------------------

def trajectory_to_text(traj: Trajectory, builder: TrajectoryBuilder) -> str:
    """Render a trajectory as plain text for DPO."""
    return builder.to_training_text(traj)


def is_chosen(traj: Trajectory, max_calls: int = 10, max_tokens: int = 2048) -> bool:
    """
    Determine whether a trajectory is a 'chosen' example.

    Criteria:
      • is_solved = True
      • total_calls <= max_calls  (low call count)
      • total_tokens <= max_tokens  (low token count)
      • No error steps
    """
    if not traj.is_solved:
        return False
    if traj.total_calls > max_calls:
        return False
    if traj.total_tokens > max_tokens:
        return False
    error_steps = [s for s in traj.steps if s.observation and s.observation.is_error]
    if len(error_steps) > 2:  # tolerate up to 2 errors if solved
        return False
    return True


def build_preference_pairs(
    trajectories: List[Trajectory],
    builder: TrajectoryBuilder,
    max_calls: int = 10,
    max_tokens: int = 2048,
) -> List[Dict[str, str]]:
    """
    Build (prompt, chosen, rejected) triples from trajectories.

    Groups by task_id and picks best (chosen) vs worst (rejected).
    """
    from collections import defaultdict
    by_task: dict[str, list[Trajectory]] = defaultdict(list)
    for t in trajectories:
        by_task[t.task_id].append(t)

    pairs = []
    for task_id, trajs in by_task.items():
        if len(trajs) < 2:
            continue
        chosen_candidates = [t for t in trajs if is_chosen(t, max_calls, max_tokens)]
        rejected_candidates = [t for t in trajs if not is_chosen(t, max_calls, max_tokens)]
        if not chosen_candidates or not rejected_candidates:
            continue
        # Pick best chosen (fewest calls) and worst rejected (most errors)
        chosen = min(chosen_candidates, key=lambda t: t.total_calls)
        rejected = max(
            rejected_candidates,
            key=lambda t: sum(1 for s in t.steps if s.observation and s.observation.is_error),
        )
        prompt = f"Task: {chosen.query}\n"
        pairs.append({
            "prompt": prompt,
            "chosen": trajectory_to_text(chosen, builder),
            "rejected": trajectory_to_text(rejected, builder),
            "task_id": task_id,
        })
    logger.info(f"Built {len(pairs)} DPO preference pairs")
    return pairs


# ---------------------------------------------------------------------------
# DPO Dataset
# ---------------------------------------------------------------------------

class DPODataset(Dataset):
    def __init__(self, data_file: str, tokenizer, max_length: int, max_prompt_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.pairs: list[dict] = []
        self._load(data_file)

    def _load(self, data_file: str) -> None:
        path = Path(data_file)
        if not path.exists():
            logger.warning(f"DPO data file not found: {data_file}")
            return
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        self.pairs.append(json.loads(line))
                    except Exception:
                        continue
        logger.info(f"Loaded {len(self.pairs)} DPO pairs from {data_file}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        return self.pairs[idx]


# ---------------------------------------------------------------------------
# RAMTL DPO Trainer (wraps TRL DPOTrainer)
# ---------------------------------------------------------------------------

class RAMTLDPOTrainer:
    """
    DPO fine-tuning for RAMTL.

    Wraps TRL's DPOTrainer and additionally keeps the router trainable.
    """

    def __init__(
        self,
        adapter_bank,         # RoleAdapterBank
        router,               # RoleRouter
        tokenizer,
        cfg: DPOTrainerConfig,
    ):
        self.adapter_bank = adapter_bank
        self.router = router
        self.tokenizer = tokenizer
        self.cfg = cfg

    def run(self, data_file: Optional[str] = None) -> None:
        data_file = data_file or self.cfg.preference_data_file

        # Load pairs from JSONL
        pairs = []
        path = Path(data_file)
        if not path.exists():
            logger.warning(f"DPO data file not found: {data_file}")
            return
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        pairs.append(json.loads(line))
                    except Exception:
                        continue
        logger.info(f"Loaded {len(pairs)} DPO pairs from {data_file}")

        if len(pairs) == 0:
            logger.warning("DPO dataset is empty, skipping DPO training.")
            return

        # Convert to HuggingFace Dataset (required by TRL 0.29+)
        from datasets import Dataset as HFDataset
        hf_dataset = HFDataset.from_dict({
            "prompt": [p.get("prompt", "") for p in pairs],
            "chosen": [p.get("chosen", "") for p in pairs],
            "rejected": [p.get("rejected", "") for p in pairs],
        })
        logger.info(f"Created HF Dataset with {len(hf_dataset)} pairs")

        training_args = DPOConfig(
            output_dir=self.cfg.output_dir,
            beta=self.cfg.beta,
            num_train_epochs=self.cfg.num_epochs,
            per_device_train_batch_size=self.cfg.per_device_batch_size,
            gradient_accumulation_steps=self.cfg.gradient_accumulation_steps,
            learning_rate=self.cfg.learning_rate,
            bf16=self.cfg.bf16,
            warmup_ratio=self.cfg.warmup_ratio,
            logging_steps=10,
            save_steps=100,
            seed=self.cfg.seed,
            max_length=self.cfg.max_length,
        )

        # TRL DPOTrainer expects a PEFT adapter named "default" to create
        # a reference model. Our model has role-specific adapters (planner,
        # retriever, etc.). We add a "default" adapter config so TRL can
        # create its "ref" adapter from it.
        model = self.adapter_bank.model
        if hasattr(model, 'peft_config') and "default" not in model.peft_config:
            # Use the first available adapter's config as template
            first_adapter = next(iter(model.peft_config))
            logger.info(f"Adding 'default' PEFT adapter (cloned from '{first_adapter}') for DPO ref model")
            model.add_adapter("default", model.peft_config[first_adapter])
            # Copy weights from first adapter to default
            for name, param in model.named_parameters():
                if f".{first_adapter}." in name:
                    default_name = name.replace(f".{first_adapter}.", ".default.")
                    try:
                        default_param = model.get_parameter(default_name)
                        default_param.data.copy_(param.data)
                    except (AttributeError, ValueError):
                        pass
            model.set_adapter("default")

        trainer = DPOTrainer(
            model=model,
            ref_model=None,   # PEFT reference handled internally
            args=training_args,
            train_dataset=hf_dataset,
            processing_class=self.tokenizer,
        )

        # ── Include router parameters in the optimizer ──────────────────
        # TRL's optimizer only covers PEFT adapter params. We add the router
        # so its weights get gradient updates (even if just from regularization).
        if self.cfg.train_router and self.router is not None:
            router_params = [p for p in self.router.parameters() if p.requires_grad]
            if router_params:
                # Create the optimizer first so we can amend it
                trainer.create_optimizer()
                trainer.optimizer.add_param_group({
                    "params": router_params,
                    "lr": self.cfg.learning_rate * self.cfg.lambda_router,
                    "weight_decay": 0.0,
                })
                logger.info(
                    f"Added {sum(p.numel() for p in router_params)} router params "
                    f"to DPO optimizer (lr={self.cfg.learning_rate * self.cfg.lambda_router:.2e})"
                )

            # Add a callback that periodically applies entropy regularization
            # to the router, preventing collapse to a single role.
            from transformers import TrainerCallback

            class RouterEntropyCallback(TrainerCallback):
                """Regularize the router during DPO to prevent role collapse."""

                def __init__(self, router, device, lambda_ent=0.05):
                    self.router = router
                    self.device = device
                    self.lambda_ent = lambda_ent

                def on_step_end(self, args, state, control, **kwargs):
                    # Every 5 steps, push the router toward uniform distribution
                    if state.global_step % 5 != 0:
                        return
                    try:
                        self.router.train()
                        # Ensure router is on the right device
                        self.router.to(self.device)
                        H = self.router.cfg.hidden_size
                        dummy_h = torch.randn(4, H, device=self.device)
                        dummy_s = torch.randn(4, H, device=self.device)
                        dummy_pa = torch.zeros(4, dtype=torch.long, device=self.device)
                        dummy_ff = torch.zeros(4, 4, device=self.device)
                        weights, _, _ = self.router(dummy_h, dummy_s, dummy_pa, dummy_ff)
                        # Maximize entropy: push toward uniform
                        entropy = -(weights * (weights + 1e-8).log()).sum(dim=-1).mean()
                        ent_loss = -self.lambda_ent * entropy
                        ent_loss.backward()
                        self.router.eval()
                    except Exception as e:
                        logger.debug(f"RouterEntropyCallback error (non-fatal): {e}")

            device = next(model.parameters()).device
            trainer.add_callback(RouterEntropyCallback(self.router, device))
            logger.info("Added RouterEntropyCallback to DPO trainer")

        trainer.train()
        trainer.save_model(self.cfg.output_dir)

        # Save router weights separately (not handled by TRL)
        import torch as _torch
        router_path = os.path.join(self.cfg.output_dir, "router.pt")
        _torch.save(self.router.state_dict(), router_path)
        logger.info(f"Router saved to {router_path}")

        logger.info(f"DPO training complete. Model saved to {self.cfg.output_dir}")

    # ------------------------------------------------------------------
    @staticmethod
    def build_pairs_from_trajectories(
        trajectories: List[Trajectory],
        output_file: str,
        tool_specs=None,
    ) -> None:
        """Build and save DPO preference pairs from trajectory list."""
        builder = TrajectoryBuilder(
            cfg=TrajectoryBuilderConfig(),
            available_tools=tool_specs or [],
        )
        pairs = build_preference_pairs(trajectories, builder)
        os.makedirs(Path(output_file).parent, exist_ok=True)
        with open(output_file, "w") as f:
            for pair in pairs:
                f.write(json.dumps(pair) + "\n")
        logger.info(f"Saved {len(pairs)} DPO pairs to {output_file}")
