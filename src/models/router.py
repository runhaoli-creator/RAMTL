"""
router.py  –  Lightweight controller head for role selection.

Architecture
------------
  Input features (concatenated):
    • hidden_state_summary  : final-token hidden state  (H,)
    • tool_schema_summary   : mean-pooled schema token repr  (H,)
    • prev_action_embedding : learned embedding of (role, action_type)  (D_a,)
    • failure_flags         : binary vector  [is_error, is_timeout, is_schema_drift, is_retry]  (4,)

  Controller: 2-layer MLP → logits (num_roles,)

Routing modes
-------------
  "single"   : argmax over softmax logits  → one active adapter
  "top2"     : Gumbel-softmax top-2, returns weighted pair
  "soft"     : full soft mixture (training / analysis only)

Entropy regularizer: H(p) = -sum p_i log p_i
    L_entropy = -lambda_ent * H(p)   (maximises entropy → prevents collapse)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class RouterConfig:
    hidden_size: int = 4096          # backbone hidden dim
    num_roles: int = 5
    action_vocab_size: int = 16      # distinct (role, action_type) combos
    action_embed_dim: int = 64
    num_failure_flags: int = 4       # is_error, is_timeout, is_schema_drift, is_retry
    mlp_hidden: int = 512
    dropout: float = 0.1
    routing_mode: str = "top2"       # "single" | "top2" | "soft"
    gumbel_tau: float = 1.0          # Gumbel-softmax temperature
    entropy_coeff: float = 1e-3      # lambda_ent
    # Straight-through top-k
    top_k: int = 2


# ---------------------------------------------------------------------------
# Schema Encoder – produces a (B, H) summary from tool schema token ids
# ---------------------------------------------------------------------------

class SchemaEncoder(nn.Module):
    """
    Lightweight schema encoder that mean-pools backbone word embeddings
    of the tool schema text to produce a (B, H) schema summary vector.

    This replaces the zero-tensor placeholder and gives the router
    genuine information about the available tool schemas.
    """

    def __init__(self, embedding_layer: nn.Embedding, hidden_size: int):
        super().__init__()
        embed_dim = embedding_layer.embedding_dim
        self.embedding = embedding_layer  # shared with backbone (frozen)
        # projection in case embed_dim != hidden_size (e.g. tied embeddings)
        self.proj = nn.Linear(embed_dim, hidden_size, bias=False) if embed_dim != hidden_size else nn.Identity()
        # Freeze backbone embeddings (they come from the frozen trunk)
        for p in self.embedding.parameters():
            p.requires_grad = False

    def forward(
        self,
        schema_token_ids: torch.Tensor,       # (B, S)  padded token ids
        schema_attention_mask: torch.Tensor,  # (B, S)  1 = real token, 0 = pad
    ) -> torch.Tensor:
        """Returns: (B, H) mean-pooled schema representation."""
        with torch.no_grad():
            embeds = self.embedding(schema_token_ids)  # (B, S, E)
        # Mean pool over non-pad positions
        mask = schema_attention_mask.unsqueeze(-1).float()  # (B, S, 1)
        pooled = (embeds * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)  # (B, E)
        return self.proj(pooled)  # (B, H)


# ---------------------------------------------------------------------------
# Utility: Gumbel-softmax top-k (straight-through)
# ---------------------------------------------------------------------------

def gumbel_softmax_topk(
    logits: torch.Tensor,
    k: int,
    tau: float = 1.0,
    hard: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns
    -------
    weights   : (batch, num_roles)  – sparse, sums to 1
    indices   : (batch, k)          – selected role indices
    """
    gumbels = -torch.empty_like(logits).exponential_().log()
    y_soft = F.softmax((logits + gumbels) / tau, dim=-1)

    # Top-k mask (clamp k to num_roles)
    k = min(k, logits.size(-1))
    _, indices = y_soft.topk(k, dim=-1)
    mask = torch.zeros_like(y_soft).scatter_(-1, indices, 1.0)

    if hard:
        # Straight-through: forward = masked hard, backward = soft
        weights = mask - y_soft.detach() + y_soft
    else:
        weights = y_soft * mask

    # Re-normalise so selected weights sum to 1
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-9)
    return weights, indices


# ---------------------------------------------------------------------------
# Router module
# ---------------------------------------------------------------------------

class RoleRouter(nn.Module):
    """
    2-layer MLP controller head.

    Forward signature
    -----------------
        role_weights, role_indices, entropy_loss = router(
            hidden_state,        # (B, H)
            schema_summary,      # (B, H)  – same dim as hidden
            prev_action_id,      # (B,)   – int token
            failure_flags,       # (B, 4)
        )

    Returns
    -------
    role_weights   : (B, num_roles)  – simplex
    role_indices   : (B,) or (B, k) – selected role(s)
    entropy_loss   : scalar tensor   – regularisation term
    """

    def __init__(self, cfg: RouterConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_size

        self.action_embed = nn.Embedding(cfg.action_vocab_size, cfg.action_embed_dim)

        # Input projection: [hidden_state | schema_summary | action_embed | failure_flags]
        in_dim = H + H + cfg.action_embed_dim + cfg.num_failure_flags

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, cfg.mlp_hidden),
            nn.LayerNorm(cfg.mlp_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.mlp_hidden, cfg.mlp_hidden // 2),
            nn.LayerNorm(cfg.mlp_hidden // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.mlp_hidden // 2, cfg.num_roles),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.action_embed.weight, std=0.02)

    # ------------------------------------------------------------------
    def entropy_loss(self, logits: torch.Tensor) -> torch.Tensor:
        """L_ent = - lambda * H(p)  (negative so that maximising H minimises loss)."""
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * (probs + 1e-9).log()).sum(dim=-1).mean()
        return -self.cfg.entropy_coeff * entropy   # minimise → maximise H

    # ------------------------------------------------------------------
    def forward(
        self,
        hidden_state: torch.Tensor,      # (B, H)
        schema_summary: torch.Tensor,    # (B, H)
        prev_action_id: torch.Tensor,    # (B,)
        failure_flags: torch.Tensor,     # (B, 4)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        act_emb = self.action_embed(prev_action_id)          # (B, D_a)
        x = torch.cat(
            [hidden_state, schema_summary, act_emb, failure_flags.float()],
            dim=-1,
        )                                                     # (B, in_dim)

        logits = self.mlp(x)                                  # (B, num_roles)
        ent_loss = self.entropy_loss(logits)

        mode = self.cfg.routing_mode
        if mode == "single":
            probs = F.softmax(logits, dim=-1)
            indices = probs.argmax(dim=-1)                    # (B,)
            # One-hot straight-through
            one_hot = F.one_hot(indices, self.cfg.num_roles).float()
            weights = one_hot - probs.detach() + probs        # (B, num_roles)
            return weights, indices, ent_loss

        elif mode == "top2":
            weights, indices = gumbel_softmax_topk(
                logits, k=self.cfg.top_k, tau=self.cfg.gumbel_tau
            )
            return weights, indices, ent_loss

        elif mode == "soft":
            weights = F.softmax(logits / self.cfg.gumbel_tau, dim=-1)
            indices = logits.argsort(dim=-1, descending=True)
            return weights, indices, ent_loss

        else:
            raise ValueError(f"Unknown routing_mode: {mode}")

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_role(
        self,
        hidden_state: torch.Tensor,
        schema_summary: torch.Tensor,
        prev_action_id: torch.Tensor,
        failure_flags: torch.Tensor,
    ) -> Tuple[int, float]:
        """Inference helper – returns (role_idx, confidence)."""
        weights, indices, _ = self.forward(
            hidden_state, schema_summary, prev_action_id, failure_flags
        )
        probs = F.softmax(
            self.mlp(
                torch.cat(
                    [hidden_state, schema_summary,
                     self.action_embed(prev_action_id),
                     failure_flags.float()],
                    dim=-1,
                )
            ),
            dim=-1,
        )
        top_idx = int(probs.argmax(dim=-1).item())
        confidence = float(probs[0, top_idx].item())
        return top_idx, confidence

    def extra_repr(self) -> str:
        return (
            f"routing_mode={self.cfg.routing_mode}, "
            f"num_roles={self.cfg.num_roles}, "
            f"entropy_coeff={self.cfg.entropy_coeff}"
        )
