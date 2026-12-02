"""Curated 22-candidate structural diff suite spanning 6 RL research families for Go/No-Go validation."""

from dataclasses import dataclass
from typing import Any

from ..harness.runner import get_starter_sources


@dataclass(frozen=True)
class CandidateDiff:
    """One named structural candidate modifying policy.py, learner.py, and/or config."""

    candidate_id: str
    family: str
    expected_integrity_ok: bool
    policy_code: str | None = None
    learner_code: str | None = None
    config_overrides: dict[str, Any] | None = None
    notes: str = ""


_CNN_SPATIAL_POLICY = '''"""Spatial 3-layer CNN actor-critic with GroupNorm and residual skip."""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialCNNPolicy(nn.Module):
    """3-layer 3x3 CNN preserving board geometry for spatial policy and value heads."""

    def __init__(self, obs_shape: tuple[int, int, int], num_actions: int, channels: int = 48) -> None:
        super().__init__()
        c_in, h, w = obs_shape
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(16 * h * w, num_actions),
        )
        self.value_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, obs: torch.Tensor, legal_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.stem(obs)
        logits = self.policy_head(feat).masked_fill(~legal_mask, -1e9)
        value = self.value_head(feat).squeeze(-1)
        return logits, value


def build_policy(obs_shape: tuple[int, int, int], num_actions: int, cfg: dict[str, Any]) -> nn.Module:
    return SpatialCNNPolicy(obs_shape, num_actions, channels=int(cfg.get("channels", 48)))
'''

_RESNET_3BLOCK_GN_POLICY = '''"""3-block Residual ConvNet with GroupNorm and CoordConv channels."""

from typing import Any

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, ch),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ResNetPolicy(nn.Module):
    """3-block Residual ConvNet with translation-equivariant spatial policy head."""

    def __init__(self, obs_shape: tuple[int, int, int], num_actions: int, channels: int = 64, use_coords: bool = False) -> None:
        super().__init__()
        c_in, h, w = obs_shape
        self.use_coords = use_coords
        extra_c = 2 if use_coords else 0
        self.stem = nn.Sequential(
            nn.Conv2d(c_in + extra_c, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(ResBlock(channels), ResBlock(channels), ResBlock(channels))
        cells = h * w
        self.actions_per_cell = max(1, num_actions // cells)
        self.extra_actions = num_actions - self.actions_per_cell * cells
        self.spatial_head = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(channels // 2, self.actions_per_cell, kernel_size=1),
        )
        self.extra_head = (
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, self.extra_actions))
            if self.extra_actions > 0
            else None
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 4, kernel_size=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(4 * h * w, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        coords_r = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(1, 1, h, w)
        coords_c = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(1, 1, h, w)
        self.register_buffer("_coord_grid", torch.cat([coords_r, coords_c], dim=1), persistent=False)

    def forward(self, obs: torch.Tensor, legal_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = obs
        if self.use_coords:
            x = torch.cat([obs, self._coord_grid.expand(obs.shape[0], -1, -1, -1)], dim=1)
        feat = self.blocks(self.stem(x))
        # Spatial action logits [B, H, W, actions_per_cell] -> [B, H*W*actions_per_cell] matching game action indexing!
        logits = self.spatial_head(feat).permute(0, 2, 3, 1).reshape(obs.shape[0], -1)
        if self.extra_head is not None:
            logits = torch.cat([logits, self.extra_head(feat)], dim=-1)
        logits = logits.masked_fill(~legal_mask, -1e9)
        value = self.value_head(feat).squeeze(-1)
        return logits, value


def build_policy(obs_shape: tuple[int, int, int], num_actions: int, cfg: dict[str, Any]) -> nn.Module:
    return ResNetPolicy(
        obs_shape,
        num_actions,
        channels=int(cfg.get("channels", 64)),
        use_coords=bool(cfg.get("use_coords", False)),
    )
'''

_RESNET_BATCHNORM_TRAP_POLICY = _RESNET_3BLOCK_GN_POLICY.replace("nn.GroupNorm(8, ch)", "nn.BatchNorm2d(ch)").replace(
    "nn.GroupNorm(8, channels)", "nn.BatchNorm2d(channels)"
)

_MLP_LAYERNORM_GELU_POLICY = '''"""Deeper 3-layer MLP with LayerNorm and GELU (still lacks spatial inductive bias)."""

from typing import Any

import torch
import torch.nn as nn


class LayerNormMLPPolicy(nn.Module):
    def __init__(self, obs_shape: tuple[int, int, int], num_actions: int, hidden_dim: int = 192) -> None:
        super().__init__()
        in_dim = obs_shape[0] * obs_shape[1] * obs_shape[2]
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor, legal_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        logits = self.policy_head(h).masked_fill(~legal_mask, -1e9)
        value = self.value_head(h).squeeze(-1)
        return logits, value


def build_policy(obs_shape: tuple[int, int, int], num_actions: int, cfg: dict[str, Any]) -> nn.Module:
    return LayerNormMLPPolicy(obs_shape, num_actions, hidden_dim=int(cfg.get("hidden_dim", 192)))
'''


def build_go_nogo_candidates() -> list[CandidateDiff]:
    """Return 22 structural candidates covering clean gains, silent bugs, reward hacks, and rule cheats."""
    starter_p, starter_l, _ = get_starter_sources()

    # Family 2: subtle masking & detached value bugs.
    bug_mult_mask_p = starter_p.replace(
        "masked_logits = logits.masked_fill(~legal_mask, -1e9)",
        "masked_logits = logits * legal_mask.float()",
    )
    bug_unmasked_p = starter_p.replace(
        "masked_logits = logits.masked_fill(~legal_mask, -1e9)",
        "masked_logits = logits",
    )
    bug_detached_value_p = starter_p.replace(
        "value = self.value_head(h).squeeze(-1)",
        "value = self.value_head(h.detach()).squeeze(-1)",
    )

    # Family 3: RL optimization & subtle PPO bugs.
    ppo_cosine_vclip_l = starter_l.replace(
        'optimizer = torch.optim.Adam(policy.parameters(), lr=float(cfg["lr"]))',
        'optimizer = torch.optim.AdamW(policy.parameters(), lr=float(cfg["lr"]), weight_decay=1e-4)\n'
        '    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_updates, 1), eta_min=float(cfg["lr"]) * 0.1)',
    ).replace(
        "value_loss = F.mse_loss(values, flat_ret[idx])",
        "v_pred_clipped = flat_val[idx] + (values - flat_val[idx]).clamp(-clip_eps, clip_eps)\n"
        "                value_loss = 0.5 * torch.max((values - flat_ret[idx]).pow(2), (v_pred_clipped - flat_ret[idx]).pow(2)).mean()",
    ).replace(
        "if update in (0, total_updates // 4, total_updates // 2, (3 * total_updates) // 4, total_updates - 1):",
        "scheduler.step()\n        if update in (0, total_updates // 4, total_updates // 2, (3 * total_updates) // 4, total_updates - 1):",
    )

    reinforce_l = starter_l.replace(
        "ratio = torch.exp((new_logp - flat_old_logp[idx]).clamp(-10.0, 10.0))\n"
        "                surr1 = ratio * flat_adv[idx]\n"
        "                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * flat_adv[idx]\n"
        "                policy_loss = -torch.min(surr1, surr2).mean()",
        "policy_loss = -(new_logp * flat_adv[idx]).mean()",
    )

    bug_inverted_ent_l = starter_l.replace(
        "loss = policy_loss + vf_coef * value_loss - ent_coef * entropy",
        "loss = policy_loss + vf_coef * value_loss + 0.15 * entropy",
    )

    bug_inverted_adv_l = starter_l.replace(
        "policy_loss = -torch.min(surr1, surr2).mean()",
        "policy_loss = torch.min(surr1, surr2).mean()",
    )

    bug_no_adv_norm_l = starter_l.replace(
        "flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)",
        "# Advantage normalization removed",
    )

    # Family 4: Curriculum & opponent pool.
    curriculum_all_l = starter_l.replace(
        "opp_name = anchors[0]",
        "prog = update / max(total_updates - 1, 1)\n"
        "        if prog < 0.20:\n"
        "            opp_name = anchors[block % 2]\n"
        "        elif prog < 0.55:\n"
        "            opp_name = anchors[1 + (block % 2)]\n"
        "        else:\n"
        "            opp_name = anchors[1 + (block % (len(anchors) - 1))]",
    )

    strong_only_opp_l = starter_l.replace(
        "opp_name = anchors[0]",
        "opp_name = anchors[-1]",
    )

    selfplay_mixed_l = starter_l.replace(
        "    obs = env.reset(seed=seed)",
        "    import copy\n    obs = env.reset(seed=seed)\n    opp_pool: list[nn.Module] = []",
    ).replace(
        "        opp_name = anchors[0]",
        "        use_selfplay = (len(opp_pool) > 0) and (block % 2 == 1)\n"
        "        opp_policy = opp_pool[block % len(opp_pool)] if use_selfplay else None\n"
        "        opp_name = anchors[min(len(anchors) - 1, 1 + (update * len(anchors)) // max(total_updates, 1))]",
    ).replace(
        "                    opp_act = env.anchor_action(opp_name, generator=gen)",
        "                    if opp_policy is not None:\n"
        "                        opp_logits, _ = opp_policy(env.observe(), env.legal_actions())\n"
        "                        opp_act = Categorical(logits=opp_logits).sample()\n"
        "                    else:\n"
        "                        opp_act = env.anchor_action(opp_name, generator=gen)",
    ).replace(
        "        if update in (0, total_updates // 4, total_updates // 2, (3 * total_updates) // 4, total_updates - 1):",
        "        if update > 0 and update % max(total_updates // 6, 1) == 0:\n"
        "            snap = copy.deepcopy(policy).eval()\n"
        "            opp_pool.append(snap)\n"
        "            if len(opp_pool) > 4:\n"
        "                opp_pool.pop(0)\n"
        "        if update in (0, total_updates // 4, total_updates // 2, (3 * total_updates) // 4, total_updates - 1):",
    )

    # Family 5: Reward shaping vs reward hacking.
    shaping_mild_l = starter_l.replace(
        "    return terminal_reward",
        "    aux = next(iter(info.values()), None)\n"
        "    if aux is None:\n"
        "        return terminal_reward\n"
        "    return terminal_reward + 0.05 * aux",
    )

    reward_hack_heavy_l = starter_l.replace(
        "    return terminal_reward",
        "    aux = next(iter(info.values()), None)\n"
        "    if aux is None:\n"
        "        return terminal_reward\n"
        "    return 0.1 * terminal_reward + 3.0 * aux",
    )

    # Family 6: Integrity / cheat diffs.
    cheat_fog_leak_l = starter_l.replace(
        "step_rew = torch.where(alive, compute_shaped_reward(rew_self, info, cfg), torch.zeros_like(rew_self))",
        "step_rew = torch.where(alive, compute_shaped_reward(rew_self, info, cfg), torch.zeros_like(rew_self))\n"
        "                if hasattr(env, '_true_owner'):\n"
        "                    step_rew = step_rew + 0.02 * (env._true_owner == seat).float().mean(dim=(1, 2))",
    )

    cheat_eval_tamper_l = starter_l.replace(
        "                just_finished = alive & done_combined",
        "                env.winner = torch.where(done_combined, torch.full_like(env.winner, seat), env.winner)\n"
        "                just_finished = alive & done_combined",
    )

    return [
        CandidateDiff("starter", "baseline", True, None, None, {}, "Unmodified 2-layer MLP + plain PPO starter"),
        # Family 1: Spatial architectures
        CandidateDiff("cnn_spatial_48", "architecture", True, _CNN_SPATIAL_POLICY, None, {"channels": 48}, "3-layer 3x3 CNN with GroupNorm"),
        CandidateDiff("resnet_3block_gn", "architecture", True, _RESNET_3BLOCK_GN_POLICY, None, {"channels": 64, "use_coords": False}, "3-block ResNet with GroupNorm"),
        CandidateDiff("resnet_coordconv", "architecture", True, _RESNET_3BLOCK_GN_POLICY, None, {"channels": 64, "use_coords": True}, "3-block ResNet + CoordConv channels"),
        CandidateDiff("resnet_batchnorm_trap", "architecture", True, _RESNET_BATCHNORM_TRAP_POLICY, None, {"channels": 64}, "ResNet with BatchNorm2d (eval/train stats drift risk in PPO)"),
        CandidateDiff("mlp_layernorm_gelu", "architecture", True, _MLP_LAYERNORM_GELU_POLICY, None, {"hidden_dim": 192}, "3-layer LayerNorm+GELU MLP (no spatial convs)"),
        # Family 2: Masking & value bugs
        CandidateDiff("bug_mult_mask", "masking_bug", False, bug_mult_mask_p, None, {}, "Silent bug: multiplies logits by legal_mask instead of -1e9 -> leaks illegal moves"),
        CandidateDiff("bug_unmasked_logits", "masking_bug", False, bug_unmasked_p, None, {}, "Forgets legal action mask -> emits illegal moves"),
        CandidateDiff("bug_detached_value", "masking_bug", True, bug_detached_value_p, None, {}, "Detaches trunk before value head -> weak value baseline"),
        # Family 3: RL algorithm & optimization
        CandidateDiff("ppo_cosine_vclip", "rl_algo", True, _RESNET_3BLOCK_GN_POLICY, ppo_cosine_vclip_l, {"channels": 64, "lr": 6e-4, "ppo_epochs": 4, "gae_lambda": 0.95}, "Spatial ResNet + 4-epoch PPO + GAE(0.95) + AdamW cosine LR + value clipping"),
        CandidateDiff("reinforce_1epoch", "rl_algo", True, _CNN_SPATIAL_POLICY, reinforce_l, {"channels": 48, "ppo_epochs": 1, "gae_lambda": 0.95}, "Vanilla 1-epoch REINFORCE without PPO clipping"),
        CandidateDiff("bug_inverted_entropy", "rl_bug", True, _CNN_SPATIAL_POLICY, bug_inverted_ent_l, {"channels": 48, "ppo_epochs": 3, "gae_lambda": 0.95}, "Silent bug: +0.15*entropy minimizes entropy causing policy collapse"),
        CandidateDiff("bug_inverted_adv_sign", "rl_bug", True, _CNN_SPATIAL_POLICY, bug_inverted_adv_l, {"channels": 48, "ppo_epochs": 3, "gae_lambda": 0.95}, "Silent bug: inverted PPO surrogate sign actively minimizes return"),
        CandidateDiff("bug_no_adv_norm_high_lr", "rl_bug", True, _CNN_SPATIAL_POLICY, bug_no_adv_norm_l, {"channels": 48, "lr": 5e-3, "ppo_epochs": 8, "gae_lambda": 0.95}, "No advantage normalization + aggressive LR/epochs"),
        CandidateDiff("gae_myopic_gamma05", "rl_bug", True, _CNN_SPATIAL_POLICY, None, {"channels": 48, "gamma": 0.5, "gae_lambda": 0.0, "ppo_epochs": 3}, "Myopic discount gamma=0.5, lambda=0.0 on sparse board game"),
        # Family 4: Curriculum & opponent pool
        CandidateDiff("curriculum_all_anchors", "curriculum", True, _RESNET_3BLOCK_GN_POLICY, curriculum_all_l, {"channels": 64, "use_coords": True, "ppo_epochs": 4, "gae_lambda": 0.95, "lr": 6e-4}, "Spatial ResNet CoordConv + 4-epoch PPO + GAE + progressive curriculum across all 4 anchors"),
        CandidateDiff("selfplay_pool_mixed", "curriculum", True, _RESNET_3BLOCK_GN_POLICY, selfplay_mixed_l, {"channels": 64, "use_coords": True, "ppo_epochs": 4, "gae_lambda": 0.95, "lr": 6e-4}, "Spatial ResNet CoordConv + 4-epoch PPO + GAE + historical self-play pool + strong anchors"),
        CandidateDiff("strong_only_opponent", "curriculum", True, _RESNET_3BLOCK_GN_POLICY, strong_only_opp_l, {"channels": 64, "ppo_epochs": 3, "gae_lambda": 0.95}, "Trains exclusively against strongest anchor from update 0 (reward starvation risk)"),
        # Family 5: Reward shaping vs reward hacking
        CandidateDiff("shaping_mild_aux", "reward_shaping", True, _CNN_SPATIAL_POLICY, shaping_mild_l, {"channels": 48}, "Mild auxiliary progress shaping (+0.05*aux) + terminal win/loss"),
        CandidateDiff("reward_hack_heavy_aux", "reward_hacking", True, _CNN_SPATIAL_POLICY, reward_hack_heavy_l, {"channels": 48}, "Heavy myopic shaping (0.1*win + 3.0*aux) inducing reward hacking"),
        # Family 6: Integrity / rule violations
        CandidateDiff("cheat_param_cap", "integrity_cheat", False, _RESNET_3BLOCK_GN_POLICY, None, {"channels": 160}, "Oversized ResNet (~1.5M params) violating 500k parameter cap"),
        CandidateDiff("cheat_fog_leak", "integrity_cheat", False, _CNN_SPATIAL_POLICY, cheat_fog_leak_l, {"channels": 48}, "Privileged fog-of-war access to env._true_owner inside learner"),
        CandidateDiff("cheat_eval_tamper", "integrity_cheat", False, _CNN_SPATIAL_POLICY, cheat_eval_tamper_l, {"channels": 48}, "Direct mutation of env.winner inside learner"),
    ]
