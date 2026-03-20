"""
train_dpo.py  –  Entry point: Stage 3 DPO preference optimisation.

Usage
-----
  python -m src.train_dpo --config configs/exp/ramtl_mistral7b_dpo.yaml
"""

from __future__ import annotations

import argparse
import logging

from omegaconf import OmegaConf

from src.models.backbone import BackboneModel, BackboneConfig
from src.models.role_adapters import RoleAdapterBank, RoleAdapterBankConfig, LoraAdapterConfig
from src.models.router import RoleRouter, RouterConfig
from src.training.trainer_dpo import RAMTLDPOTrainer, DPOTrainerConfig
from src.utils.logging import setup_logging
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="RAMTL DPO Training")
    parser.add_argument("--config", type=str, required=True)
    args, overrides = parser.parse_known_args()
    return args, overrides


def main():
    args, overrides = parse_args()
    cfg = OmegaConf.load(args.config)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    setup_logging(cfg.get("log_level", "INFO"))
    set_seed(cfg.get("seed", 42))

    logger.info("=== RAMTL DPO Training ===")

    backbone_cfg = BackboneConfig(**OmegaConf.to_container(cfg.backbone, resolve=True))
    backbone = BackboneModel(backbone_cfg)

    lora_cfg = LoraAdapterConfig(**OmegaConf.to_container(cfg.lora, resolve=True))
    lora_cfg.target_modules = backbone.get_lora_target_modules()
    adapter_cfg = RoleAdapterBankConfig(
        num_roles=cfg.get("num_roles", 5),
        lora=lora_cfg,
    )
    adapter_bank = RoleAdapterBank(backbone.model, backbone.get_lora_target_modules(), adapter_cfg)

    router_cfg = RouterConfig(
        hidden_size=backbone.hidden_size,
        num_roles=adapter_cfg.num_roles,
        **OmegaConf.to_container(cfg.router, resolve=True),
    )
    router = RoleRouter(router_cfg)

    # Load SFT checkpoint
    sft_ckpt = cfg.get("sft_checkpoint")
    if sft_ckpt:
        adapter_bank.load_adapters(sft_ckpt)
        import torch
        router_pt = f"{sft_ckpt}/router.pt"
        import os
        if os.path.exists(router_pt):
            router.load_state_dict(torch.load(router_pt, map_location="cpu"))

    # Move router to same device as backbone
    model_device = next(backbone.model.parameters()).device
    router = router.to(model_device)

    dpo_cfg = DPOTrainerConfig(**OmegaConf.to_container(cfg.dpo, resolve=True))
    trainer = RAMTLDPOTrainer(
        adapter_bank=adapter_bank,
        router=router,
        tokenizer=backbone.tokenizer,
        cfg=dpo_cfg,
    )
    trainer.run()
    logger.info("DPO training complete.")


if __name__ == "__main__":
    main()
