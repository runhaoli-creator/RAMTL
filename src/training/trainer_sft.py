"""
trainer_sft.py  –  Stage 1 & 2 Supervised Fine-Tuning trainer.

Stage 1: SFT on ToolBench + API-Bank tool trajectories.
Stage 2: Stability-aware SFT on StableToolBench with injected failures.

Joint loss:
  L = L_LM  +  lambda_router * L_router  +  lambda_ent * L_entropy

Where:
  L_LM     = causal LM cross-entropy on step tokens
  L_router = cross-entropy on router output vs. gold role labels
  L_entropy= router entropy regularisation (from router module)
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup
from tqdm import tqdm

from src.models.backbone import BackboneModel, BackboneConfig
from src.models.role_adapters import RoleAdapterBank, RoleAdapterBankConfig
from src.models.router import RoleRouter, RouterConfig
from src.models.tool_state import Trajectory
from src.data.trajectory_builder import TrajectoryBuilder, TrajectoryBuilderConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class SFTConfig:
    # Paths
    output_dir: str = "outputs/sft"
    train_data_dirs: List[str] = field(default_factory=lambda: [
        "data/processed/toolbench_train.jsonl",
        "data/processed/apibank_train.jsonl",
    ])
    eval_data_dirs: List[str] = field(default_factory=lambda: [
        "data/processed/toolbench_eval.jsonl",
    ])
    stability_data_dir: Optional[str] = "data/processed/stabletoolbench_train.jsonl"

    # Training hyperparameters
    learning_rate: float = 2e-4
    num_epochs: int = 3
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    bf16: bool = True
    max_seq_len: int = 4096

    # Loss weights
    lambda_router: float = 0.3
    lambda_entropy: float = 1e-3

    # Stability training
    stage2_inject_failure_rate: float = 0.3

    # Logging
    log_every_n_steps: int = 10
    save_every_n_epochs: int = 1
    eval_every_n_epochs: int = 1

    # Seeds
    seed: int = 42


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TrajectoryDataset(Dataset):
    """
    Dataset of Trajectory objects serialised as JSONL.
    Each item is a (text, gold_role_labels) pair.
    """

    def __init__(
        self,
        data_files: List[str],
        tokenizer,
        max_seq_len: int = 4096,
        tool_specs=None,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples: list[dict] = []
        builder_cfg = TrajectoryBuilderConfig()
        self.builder = TrajectoryBuilder(
            cfg=builder_cfg,
            available_tools=tool_specs or [],
        )
        self._load(data_files)

    def _load(self, files: List[str]) -> None:
        for f in files:
            path = Path(f)
            if not path.exists():
                logger.warning(f"Training data not found: {f}")
                continue
            with open(path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                        traj = Trajectory.from_dict(d)
                        text = self.builder.to_training_text(traj)
                        gold_roles = [s.gold_role or "executor" for s in traj.steps]
                        self.samples.append({
                            "text": text,
                            "gold_roles": gold_roles,
                            "task_id": traj.task_id,
                        })
                    except Exception as e:
                        logger.debug(f"Skip line: {e}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        enc = self.tokenizer(
            sample["text"],
            max_length=self.max_seq_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": enc["input_ids"].squeeze(0).clone(),
            "gold_roles": sample["gold_roles"],
            "task_id": sample["task_id"],
        }


def collate_fn(batch: list) -> dict:
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "gold_roles": [b["gold_roles"] for b in batch],
        "task_ids": [b["task_id"] for b in batch],
    }


# ---------------------------------------------------------------------------
# RAMTL SFT Trainer
# ---------------------------------------------------------------------------

class RAMTLSFTTrainer:
    """
    Trains the RAMTL model: backbone (frozen) + LoRA adapters + router.

    The trainer handles both Stage 1 (standard SFT) and Stage 2
    (stability-aware SFT with injected failures).
    """

    def __init__(
        self,
        backbone_model: BackboneModel,
        adapter_bank: RoleAdapterBank,
        router: RoleRouter,
        cfg: SFTConfig,
    ):
        self.backbone = backbone_model
        self.adapter_bank = adapter_bank
        self.router = router
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Move router to device
        self.router = self.router.to(self.device)

        # Trainable parameters: LoRA adapters + router
        trainable = (
            [p for p in adapter_bank.model.parameters() if p.requires_grad]
            + list(router.parameters())
        )
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        # AMP scaler – GradScaler is only useful for FP16; BF16 has enough
        # dynamic range that loss-scaling is unnecessary.
        self._use_amp = cfg.bf16
        self.scaler = torch.amp.GradScaler('cuda', enabled=False)

        # Logging
        os.makedirs(cfg.output_dir, exist_ok=True)
        self._log_fh = open(os.path.join(cfg.output_dir, "train_log.jsonl"), "w")

    # ------------------------------------------------------------------
    def _lm_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    def _router_loss(
        self,
        hidden_states: torch.Tensor,   # (B, H)
        gold_roles: List[List[str]],
        failure_flags_batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute router CE loss + entropy regularisation."""
        B = hidden_states.size(0)
        gold_indices = []
        for roles in gold_roles:
            role = roles[0] if roles else "executor"
            idx = self.adapter_bank.get_role_idx(role) if role in self.adapter_bank.role_names else 0
            gold_indices.append(idx)
        gold_t = torch.tensor(gold_indices, dtype=torch.long, device=self.device)

        schema_summary = hidden_states.detach().clone()
        prev_action = torch.zeros(B, dtype=torch.long, device=self.device)
        if failure_flags_batch is None:
            failure_flags = torch.zeros(B, 4, device=self.device)
        else:
            failure_flags = failure_flags_batch.to(self.device)

        weights, indices, ent_loss = self.router(
            hidden_states, schema_summary, prev_action, failure_flags
        )
        # Get logits from MLP directly for CE
        act_emb = self.router.action_embed(prev_action)
        x = torch.cat([hidden_states, schema_summary, act_emb, failure_flags.float()], dim=-1)
        logits = self.router.mlp(x)
        router_ce = F.cross_entropy(logits, gold_t)
        return router_ce, ent_loss

    # ------------------------------------------------------------------
    def train(
        self,
        train_dataset: TrajectoryDataset,
        eval_dataset: Optional[TrajectoryDataset] = None,
    ) -> None:
        loader = DataLoader(
            train_dataset,
            batch_size=self.cfg.per_device_batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=2,
        )

        total_steps = len(loader) * self.cfg.num_epochs // self.cfg.gradient_accumulation_steps
        scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(total_steps * self.cfg.warmup_ratio),
            num_training_steps=total_steps,
        )

        global_step = 0
        for epoch in range(1, self.cfg.num_epochs + 1):
            self.adapter_bank.model.train()
            self.router.train()
            epoch_lm_loss = 0.0
            epoch_router_loss = 0.0

            pbar = tqdm(loader, desc=f"Epoch {epoch}/{self.cfg.num_epochs}")
            for step_idx, batch in enumerate(pbar):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                labels[labels == self.backbone.tokenizer.pad_token_id] = -100
                gold_roles = batch["gold_roles"]

                # Activate first-step role for the batch
                primary_role = gold_roles[0][0] if gold_roles and gold_roles[0] else "executor"
                if primary_role in self.adapter_bank.role_names:
                    self.adapter_bank.set_active_role(primary_role)

                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self._use_amp):
                    outputs = self.adapter_bank.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                    )
                    lm_loss = self._lm_loss(outputs.logits, labels)

                    # Router loss on final-token hidden state
                    last_hidden = outputs.hidden_states[-1][:, -1, :].float()
                    router_ce, ent_loss = self._router_loss(last_hidden, gold_roles)

                    loss = (
                        lm_loss
                        + self.cfg.lambda_router * router_ce
                        + self.cfg.lambda_entropy * ent_loss
                    )
                    loss = loss / self.cfg.gradient_accumulation_steps

                self.scaler.scale(loss).backward()
                epoch_lm_loss += lm_loss.item()
                epoch_router_loss += router_ce.item()

                if (step_idx + 1) % self.cfg.gradient_accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.adapter_bank.model.parameters() if p.requires_grad]
                        + list(self.router.parameters()),
                        self.cfg.max_grad_norm,
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    scheduler.step()
                    self.optimizer.zero_grad()
                    global_step += 1

                    if global_step % self.cfg.log_every_n_steps == 0:
                        log_entry = {
                            "step": global_step,
                            "epoch": epoch,
                            "lm_loss": epoch_lm_loss / (step_idx + 1),
                            "router_loss": epoch_router_loss / (step_idx + 1),
                        }
                        self._log_fh.write(json.dumps(log_entry) + "\n")
                        self._log_fh.flush()
                        pbar.set_postfix(lm=f"{log_entry['lm_loss']:.4f}",
                                         rtr=f"{log_entry['router_loss']:.4f}")

            if epoch % self.cfg.save_every_n_epochs == 0:
                save_path = os.path.join(self.cfg.output_dir, f"epoch_{epoch}")
                self.adapter_bank.save_adapters(save_path)
                torch.save(
                    self.router.state_dict(),
                    os.path.join(save_path, "router.pt"),
                )
                logger.info(f"Saved checkpoint at {save_path}")

        self._log_fh.close()
        logger.info("SFT training complete.")
