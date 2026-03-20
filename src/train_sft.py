"""
train_sft.py  –  Entry point: Stages 1 & 2 SFT training.

Usage
-----
  python -m src.train_sft --config configs/exp/ramtl_mistral7b_sft.yaml
  # Override any config:
  python -m src.train_sft --config configs/exp/ramtl_mistral7b_sft.yaml \
      backbone.backbone_name=gemma2-9b \
      lora.r=32 \
      train.num_epochs=2
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import torch
from omegaconf import OmegaConf

from src.models.backbone import BackboneModel, BackboneConfig
from src.models.role_adapters import RoleAdapterBank, RoleAdapterBankConfig, LoraAdapterConfig
from src.models.router import RoleRouter, RouterConfig
from src.training.trainer_sft import RAMTLSFTTrainer, SFTConfig, TrajectoryDataset
from src.utils.logging import setup_logging
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="RAMTL SFT Training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args, overrides = parser.parse_known_args()
    return args, overrides


def main():
    args, overrides = parse_args()
    cfg = OmegaConf.load(args.config)
    if overrides:
        override_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, override_cfg)

    setup_logging(cfg.get("log_level", "INFO"))
    set_seed(cfg.get("seed", 42))

    logger.info("=== RAMTL SFT Training ===")
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    # 1. Load backbone
    backbone_cfg = BackboneConfig(**OmegaConf.to_container(cfg.backbone, resolve=True))
    backbone = BackboneModel(backbone_cfg)

    # 2. Build adapter bank
    lora_cfg = LoraAdapterConfig(**OmegaConf.to_container(cfg.lora, resolve=True))
    lora_cfg.target_modules = backbone.get_lora_target_modules()
    adapter_cfg = RoleAdapterBankConfig(
        num_roles=cfg.get("num_roles", 5),
        enable_hybrid_bank=cfg.get("enable_hybrid_bank", False),
        lora=lora_cfg,
        adapter_save_dir=cfg.train.output_dir,
    )
    adapter_bank = RoleAdapterBank(backbone.model, backbone.get_lora_target_modules(), adapter_cfg)

    # 3. Build router
    router_cfg = RouterConfig(
        hidden_size=backbone.hidden_size,
        num_roles=adapter_cfg.num_roles,
        **OmegaConf.to_container(cfg.router, resolve=True),
    )
    router = RoleRouter(router_cfg)

    # 4. Build datasets
    sft_cfg = SFTConfig(**OmegaConf.to_container(cfg.train, resolve=True))
    train_dataset = TrajectoryDataset(
        data_files=sft_cfg.train_data_dirs,
        tokenizer=backbone.tokenizer,
        max_seq_len=sft_cfg.max_seq_len,
    )
    eval_dataset = TrajectoryDataset(
        data_files=sft_cfg.eval_data_dirs,
        tokenizer=backbone.tokenizer,
        max_seq_len=sft_cfg.max_seq_len,
    ) if sft_cfg.eval_data_dirs else None

    logger.info(f"Train samples: {len(train_dataset)}, Eval samples: {len(eval_dataset) if eval_dataset else 0}")

    # 5. Train
    trainer = RAMTLSFTTrainer(
        backbone_model=backbone,
        adapter_bank=adapter_bank,
        router=router,
        cfg=sft_cfg,
    )
    trainer.train(train_dataset, eval_dataset)

    logger.info("SFT training complete.")


if __name__ == "__main__":
    main()
