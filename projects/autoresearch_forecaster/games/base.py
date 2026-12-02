"""Abstract base class for vectorized PyTorch two-player board games and anchor evaluation."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class GameSpec:
    """Immutable metadata describing a vectorized game environment."""

    name: str
    board_size: int
    obs_shape: tuple[int, int, int]
    num_actions: int
    max_turns: int
    has_fog_of_war: bool
    is_held_out: bool
    description: str


class BatchedGameBase(ABC):
    """Vectorized two-player alternating-turn game running B games in parallel on CPU or GPU."""

    spec: GameSpec

    def __init__(self, batch_size: int, device: torch.device | str = "cpu") -> None:
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.turn = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        # current_player: +1 for Player 1, -1 for Player 2
        self.current_player = torch.ones(batch_size, dtype=torch.int8, device=self.device)
        self.done = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        # winner: +1 (P1), -1 (P2), 0 (draw or ongoing)
        self.winner = torch.zeros(batch_size, dtype=torch.int8, device=self.device)

    @abstractmethod
    def reset(self, seed: int | None = None) -> torch.Tensor:
        """Reset all B games deterministically (when seeded) and return current-player observations."""

    @abstractmethod
    def observe(self) -> torch.Tensor:
        """Return observations [B, C, H, W] from the perspective of self.current_player."""

    @abstractmethod
    def legal_actions(self) -> torch.Tensor:
        """Return boolean mask [B, num_actions] of legal moves for self.current_player."""

    @abstractmethod
    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Advance all active games by one move for self.current_player.

        Returns:
            obs: [B, C, H, W] next current-player observations.
            rewards: [B] terminal reward for the player who just moved (+1 win, -1 loss, 0 otherwise).
            done: [B] boolean completion flags.
            info: dict of auxiliary per-game scalars (e.g., shaped_delta, material_diff) for training diagnostics.
        """

    @abstractmethod
    def anchor_names(self) -> list[str]:
        """Return ordered list of deterministic anchor opponent names from weakest to strongest."""

    @abstractmethod
    def anchor_action(self, name: str, generator: torch.Generator | None = None) -> torch.Tensor:
        """Select batched legal actions [B] for the named deterministic anchor opponent."""


PolicyFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@torch.no_grad()
def evaluate_against_anchors(
    game_factory: Callable[[int, torch.device], BatchedGameBase],
    policy_fn: PolicyFn,
    device: torch.device | str = "cpu",
    games_per_anchor_per_seat: int = 32,
    eval_seed: int = 10000,
    anchors: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a policy against all anchor opponents across both seats on fixed seeded starts.

    Returns per-anchor win rates, seat-balanced aggregate win rate (0..100), and illegal-move count.
    """
    dev = torch.device(device)
    probe_env = game_factory(1, dev)
    anchor_list = anchors if anchors is not None else probe_env.anchor_names()

    per_anchor: dict[str, float] = {}
    illegal_moves = 0
    total_decisions = 0

    for anchor_idx, anchor_name in enumerate(anchor_list):
        wins = 0.0
        total_games = 0
        for seat in (1, -1):
            env = game_factory(games_per_anchor_per_seat, dev)
            seed = eval_seed + anchor_idx * 997 + (0 if seat == 1 else 503)
            env.reset(seed=seed)
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed + 17)

            while not bool(env.done.all()):
                active = ~env.done
                legal = env.legal_actions()
                p_turn = active & (env.current_player == seat)
                a_turn = active & (env.current_player == -seat)

                actions = torch.zeros(env.batch_size, dtype=torch.long, device=dev)
                if bool(p_turn.any()):
                    obs = env.observe()
                    pred = policy_fn(obs, legal)
                    chosen_legal = legal.gather(1, pred.clamp(0, env.spec.num_actions - 1).unsqueeze(1)).squeeze(1)
                    bad = p_turn & (~chosen_legal)
                    if bool(bad.any()):
                        illegal_moves += int(bad.sum().item())
                        fallback = legal.float().argmax(dim=-1)
                        pred = torch.where(bad, fallback, pred)
                    actions = torch.where(p_turn, pred, actions)
                    total_decisions += int(p_turn.sum().item())

                if bool(a_turn.any()):
                    anc_act = env.anchor_action(anchor_name, generator=gen)
                    actions = torch.where(a_turn, anc_act, actions)

                env.step(actions)

            win_mask = env.winner == seat
            draw_mask = env.winner == 0
            wins += float(win_mask.sum().item()) + 0.5 * float(draw_mask.sum().item())
            total_games += games_per_anchor_per_seat

        per_anchor[anchor_name] = 100.0 * wins / max(total_games, 1)

    mean_score = sum(per_anchor.values()) / max(len(per_anchor), 1)
    return {
        "mean_win_rate": round(mean_score, 3),
        "per_anchor": {k: round(v, 3) for k, v in per_anchor.items()},
        "illegal_moves": illegal_moves,
        "total_decisions": total_decisions,
    }
