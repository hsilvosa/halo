"""Starter neural policy (simple 2-layer MLP) serving as the baseline for structural diffs."""

from typing import Any

import torch
import torch.nn as nn


class StarterPolicy(nn.Module):
    """Minimal flat-MLP actor-critic baseline with legal-action logit masking."""

    def __init__(self, obs_shape: tuple[int, int, int], num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        in_dim = obs_shape[0] * obs_shape[1] * obs_shape[2]
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor, legal_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        logits = self.policy_head(h)
        masked_logits = logits.masked_fill(~legal_mask, -1e9)
        value = self.value_head(h).squeeze(-1)
        return masked_logits, value


def build_policy(obs_shape: tuple[int, int, int], num_actions: int, cfg: dict[str, Any]) -> nn.Module:
    """Construct the candidate actor-critic policy from observation shape, action count, and config."""
    return StarterPolicy(obs_shape, num_actions, hidden_dim=int(cfg.get("hidden_dim", 128)))
