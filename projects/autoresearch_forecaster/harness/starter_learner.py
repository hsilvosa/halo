"""Starter RL learner (basic on-policy PPO with GAE against a fixed weak opponent mix)."""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

DEFAULT_CONFIG: dict[str, Any] = {
    "hidden_dim": 96,
    "num_envs": 64,
    "rollout_steps": 24,
    "total_updates": 120,
    "ppo_epochs": 3,
    "minibatch_size": 256,
    "lr": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_eps": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 1.0,
    "max_params": 500_000,
    "eval_games_per_anchor_per_seat": 32,
}


def compute_shaped_reward(
    terminal_reward: torch.Tensor, info: dict[str, torch.Tensor], cfg: dict[str, Any]
) -> torch.Tensor:
    """Default sparse terminal reward (no intermediate shaping)."""
    return terminal_reward


def run_training(
    game_factory: Callable[[int, torch.device], Any],
    policy: nn.Module,
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train policy with plain on-policy PPO on alternating-turn batched rollouts.

    By default the learner plays as Player 1 on even updates and Player 2 on odd updates against
    the weakest two anchors (random + weak heuristic), leaving substantial room for better
    curriculum, self-play opponent pools, optimization, and reward design.
    """
    torch.manual_seed(seed)
    num_envs = int(cfg["num_envs"])
    rollout_steps = int(cfg["rollout_steps"])
    total_updates = int(cfg["total_updates"])
    ppo_epochs = int(cfg["ppo_epochs"])
    minibatch_size = int(cfg["minibatch_size"])
    gamma = float(cfg["gamma"])
    gae_lambda = float(cfg["gae_lambda"])
    clip_eps = float(cfg["clip_eps"])
    ent_coef = float(cfg["ent_coef"])
    vf_coef = float(cfg["vf_coef"])
    max_grad_norm = float(cfg["max_grad_norm"])

    policy.to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(cfg["lr"]))

    env = game_factory(num_envs, device)
    anchors = env.anchor_names()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 101)

    obs = env.reset(seed=seed)
    episode_wins = 0.0
    episode_count = 0
    total_shaped = 0.0
    total_terminal = 0.0
    loss_history: list[float] = []
    ent_history: list[float] = []

    for update in range(total_updates):
        # Hold seat/opponent steady across 4-update blocks so longer games (e.g. Generals/Hex9)
        # always reach terminal win/loss states instead of truncating mid-episode.
        block = update // 4
        seat = 1 if (block % 2 == 0) else -1
        opp_name = anchors[0] if (block % 3 == 0) else anchors[1]
        if update % 4 == 0 or bool(env.done.all()):
            env.reset(seed=seed + update * 37)
            if seat == -1 and not bool(env.done.all()):
                p1_act = env.anchor_action(opp_name, generator=gen)
                env.step(p1_act)

        obs_buf: list[torch.Tensor] = []
        mask_buf: list[torch.Tensor] = []
        act_buf: list[torch.Tensor] = []
        logp_buf: list[torch.Tensor] = []
        val_buf: list[torch.Tensor] = []
        rew_buf: list[torch.Tensor] = []
        done_buf: list[torch.Tensor] = []
        alive_buf: list[torch.Tensor] = []

        policy.eval()
        with torch.no_grad():
            for _ in range(rollout_steps):
                if bool(env.done.all()):
                    env.reset(seed=seed + update * 97 + len(obs_buf))
                    if seat == -1:
                        env.step(env.anchor_action(opp_name, generator=gen))

                alive = ~env.done
                cur_obs = env.observe()
                cur_mask = env.legal_actions()
                logits, val = policy(cur_obs, cur_mask)
                dist = Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)

                _, rew_self, done_after_self, info = env.step(act)
                step_rew = torch.where(alive, compute_shaped_reward(rew_self, info, cfg), torch.zeros_like(rew_self))
                total_terminal += float(torch.where(alive, rew_self, torch.zeros_like(rew_self)).sum().item())
                total_shaped += float(step_rew.sum().item())

                # Opponent reply on games that are still ongoing and now opponent's turn.
                done_combined = done_after_self.clone()
                while bool(((~env.done) & (env.current_player != seat)).any()):
                    opp_turn = (~env.done) & (env.current_player != seat)
                    opp_act = env.anchor_action(opp_name, generator=gen)
                    _, rew_opp, done_after_opp, _ = env.step(opp_act)
                    # If opponent just won (+1 for opp), that is -1 for learner!
                    step_rew = torch.where(opp_turn & done_after_opp, step_rew - rew_opp, step_rew)
                    total_terminal -= float(torch.where(opp_turn & done_after_opp, rew_opp, torch.zeros_like(rew_opp)).sum().item())
                    done_combined = done_combined | done_after_opp

                just_finished = alive & done_combined
                if bool(just_finished.any()):
                    episode_wins += float(((env.winner == seat) & just_finished).sum().item())
                    episode_count += int(just_finished.sum().item())

                obs_buf.append(cur_obs)
                mask_buf.append(cur_mask)
                act_buf.append(act)
                logp_buf.append(logp)
                val_buf.append(val)
                rew_buf.append(step_rew)
                done_buf.append(done_combined.float())
                alive_buf.append(alive.float())

            _, next_val = policy(env.observe(), env.legal_actions())
            next_val = torch.where(env.done, torch.zeros_like(next_val), next_val)

        # Compute GAE returns and advantages.
        T = len(obs_buf)
        obs_t = torch.stack(obs_buf)  # [T, B, C, H, W]
        mask_t = torch.stack(mask_buf)  # [T, B, A]
        act_t = torch.stack(act_buf)  # [T, B]
        old_logp_t = torch.stack(logp_buf)  # [T, B]
        val_t = torch.stack(val_buf)  # [T, B]
        rew_t = torch.stack(rew_buf)  # [T, B]
        done_t = torch.stack(done_buf)  # [T, B]
        alive_t = torch.stack(alive_buf)  # [T, B]

        adv_t = torch.zeros_like(rew_t)
        last_gae = torch.zeros(num_envs, device=device)
        for t in reversed(range(T)):
            next_nonterminal = 1.0 - done_t[t]
            next_v = next_val if t == T - 1 else val_t[t + 1]
            delta = (rew_t[t] + gamma * next_v * next_nonterminal - val_t[t]) * alive_t[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae * alive_t[t]
            adv_t[t] = last_gae
        ret_t = adv_t + val_t

        # Flatten only alive transitions so finished games never pollute PPO gradients.
        alive_flat = alive_t.reshape(-1) > 0.5
        if not bool(alive_flat.any()):
            continue
        flat_obs = obs_t.reshape(-1, *obs_t.shape[2:])[alive_flat]
        flat_mask = mask_t.reshape(-1, mask_t.shape[-1])[alive_flat]
        flat_act = act_t.reshape(-1)[alive_flat]
        flat_old_logp = old_logp_t.reshape(-1)[alive_flat]
        flat_adv = adv_t.reshape(-1)[alive_flat]
        flat_ret = ret_t.reshape(-1)[alive_flat]
        flat_val = val_t.reshape(-1)[alive_flat]
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        n_samples = flat_obs.shape[0]
        policy.train()
        last_loss = 0.0
        last_ent = 0.0
        for _ in range(ppo_epochs):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, minibatch_size):
                idx = perm[start : start + minibatch_size]
                logits, values = policy(flat_obs[idx], flat_mask[idx])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(flat_act[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp((new_logp - flat_old_logp[idx]).clamp(-10.0, 10.0))
                surr1 = ratio * flat_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * flat_adv[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(values, flat_ret[idx])
                loss = policy_loss + vf_coef * value_loss - ent_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                optimizer.step()
                last_loss = float(loss.item())
                last_ent = float(entropy.item())

        if update in (0, total_updates // 4, total_updates // 2, (3 * total_updates) // 4, total_updates - 1):
            loss_history.append(round(last_loss, 4))
            ent_history.append(round(last_ent, 4))

    telemetry = {
        "updates": total_updates,
        "train_episode_count": episode_count,
        "train_win_rate_pct": round(100.0 * episode_wins / max(episode_count, 1), 2),
        "total_terminal_reward": round(total_terminal, 2),
        "total_shaped_reward": round(total_shaped, 2),
        "loss_checkpoints": loss_history,
        "entropy_checkpoints": ent_history,
    }
    return policy, telemetry
