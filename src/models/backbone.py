"""
backbone.py  –  RAMTL frozen-backbone loader.

Supported backbones
-------------------
  mistral-7b  :  mistralai/Mistral-7B-Instruct-v0.2   (GQA + SWA)
  gemma2-2b   :  google/gemma-2-2b-it
  gemma2-9b   :  google/gemma-2-9b-it
  phi3-mini   :  microsoft/Phi-3-mini-4k-instruct

Each model is loaded with 4-bit NF4 QLoRA via bitsandbytes so that the frozen
trunk never requires full-precision weight updates.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

BACKBONE_REGISTRY: dict[str, dict] = {
    "mistral-7b": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.2",
        "chat_template": "mistral",
        "max_position_embeddings": 32768,
        "hidden_size": 4096,
        "lora_target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    },
    "gemma2-2b": {
        "model_id": "google/gemma-2-2b-it",
        "chat_template": "gemma",
        "max_position_embeddings": 8192,
        "hidden_size": 2304,
        "lora_target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    },
    "gemma2-9b": {
        "model_id": "google/gemma-2-9b-it",
        "chat_template": "gemma",
        "max_position_embeddings": 8192,
        "hidden_size": 3584,
        "lora_target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    },
    "phi3-mini": {
        "model_id": "microsoft/Phi-3-mini-4k-instruct",
        "chat_template": "phi3",
        "max_position_embeddings": 4096,
        "hidden_size": 3072,
        "lora_target_modules": [
            "qkv_proj", "o_proj",
            "gate_up_proj", "down_proj",
        ],
    },
}


@dataclass
class BackboneConfig:
    """Configuration for loading a backbone model."""

    backbone_name: str = "mistral-7b"
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True
    device_map: str = "auto"
    trust_remote_code: bool = True
    torch_dtype: str = "bfloat16"
    attn_implementation: Optional[str] = None  # "flash_attention_2" if installed
    max_seq_len: Optional[int] = None
    cache_dir: Optional[str] = None
    # Extra tokenizer kwargs
    tokenizer_kwargs: dict = field(default_factory=dict)


class BackboneModel:
    """
    Wraps a causal-LM loaded with 4-bit QLoRA.

    Usage
    -----
        bm = BackboneModel(BackboneConfig(backbone_name="mistral-7b"))
        model, tokenizer = bm.model, bm.tokenizer
        hidden_size = bm.hidden_size
    """

    def __init__(self, cfg: BackboneConfig):
        self.cfg = cfg
        if cfg.backbone_name not in BACKBONE_REGISTRY:
            raise ValueError(
                f"Unknown backbone '{cfg.backbone_name}'. "
                f"Choose from: {list(BACKBONE_REGISTRY)}"
            )
        self._meta = BACKBONE_REGISTRY[cfg.backbone_name]
        self.model_id: str = self._meta["model_id"]
        self.hidden_size: int = self._meta["hidden_size"]
        self.lora_target_modules: list[str] = self._meta["lora_target_modules"]

        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model()

    # ------------------------------------------------------------------
    def _load_tokenizer(self):
        logger.info(f"Loading tokenizer for {self.model_id}")
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=self.cfg.trust_remote_code,
            cache_dir=self.cfg.cache_dir,
            **self.cfg.tokenizer_kwargs,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        return tokenizer

    def _load_model(self):
        logger.info(f"Loading backbone model {self.model_id} with 4-bit QLoRA")
        compute_dtype = getattr(torch, self.cfg.bnb_4bit_compute_dtype)

        bnb_config = None
        if self.cfg.load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.cfg.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=self.cfg.bnb_4bit_use_double_quant,
            )

        model_kwargs = dict(
            trust_remote_code=self.cfg.trust_remote_code,
            device_map=self.cfg.device_map,
            cache_dir=self.cfg.cache_dir,
        )

        # For models that are now natively supported in transformers >=5.x,
        # disable trust_remote_code to avoid outdated cached modeling code.
        _native_models = {"phi-3", "phi3", "gemma-2", "gemma2", "mistral"}
        if any(tag in self.model_id.lower() for tag in _native_models):
            model_kwargs["trust_remote_code"] = False
        if bnb_config is not None:
            model_kwargs["quantization_config"] = bnb_config
        else:
            model_kwargs["torch_dtype"] = getattr(torch, self.cfg.torch_dtype)

        if self.cfg.attn_implementation:
            model_kwargs["attn_implementation"] = self.cfg.attn_implementation

        model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)

        # Freeze everything – LoRA adapters will carry gradient
        for param in model.parameters():
            param.requires_grad = False

        logger.info(
            f"Backbone loaded. Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B"
        )
        return model

    # ------------------------------------------------------------------
    @property
    def chat_template(self) -> str:
        return self._meta["chat_template"]

    def get_lora_target_modules(self) -> list[str]:
        return self.lora_target_modules

    def __repr__(self) -> str:
        return f"BackboneModel(name={self.cfg.backbone_name}, id={self.model_id})"
