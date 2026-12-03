"""Unit tests for all 5 vectorized PyTorch games, fog-of-war isolation, and anchor strength."""

import pytest
import torch

from projects.autoresearch_forecaster.games.base import evaluate_against_anchors
from projects.autoresearch_forecaster.games.registry import ALL_GAMES, build_game, make_game_factory


@pytest.mark.parametrize("game_name", ALL_GAMES)
def test_game_rollout_terminates_and_is_deterministic(game_name: str) -> None:
    """Every game must terminate cleanly under anchor play and be bit-identical under the same seed."""
    env1 = build_game(game_name, batch_size=8, device="cpu")
    env2 = build_game(game_name, batch_size=8, device="cpu")
    obs1 = env1.reset(seed=123)
    obs2 = env2.reset(seed=123)
    assert obs1.shape == (8, *env1.spec.obs_shape)
    assert torch.equal(obs1, obs2)

    g1 = torch.Generator().manual_seed(999)
    g2 = torch.Generator().manual_seed(999)
    steps = 0
    while not bool(env1.done.all()):
        legal1 = env1.legal_actions()
        assert legal1.shape == (8, env1.spec.num_actions)
        assert bool(legal1.any(dim=-1).all())
        a1 = env1.anchor_action("random", generator=g1)
        a2 = env2.anchor_action("random", generator=g2)
        assert torch.equal(a1, a2)
        o1, r1, d1, _ = env1.step(a1)
        o2, r2, d2, _ = env2.step(a2)
        assert torch.equal(o1, o2)
        assert torch.equal(r1, r2)
        assert torch.equal(d1, d2)
        assert bool(torch.isfinite(o1).all())
        steps += 1
        assert steps <= env1.spec.max_turns + 5

    assert bool(env1.done.all())
    if game_name in ("hex7", "hex9", "breakthrough7"):
        # Hex and Breakthrough cannot draw unless timeout; verify decisive winners on normal random play.
        assert bool((env1.winner != 0).all())


@pytest.mark.parametrize("game_name", ALL_GAMES)
def test_strongest_anchor_crushes_random(game_name: str) -> None:
    """Strongest deterministic anchor must clearly outperform random across both seats."""
    env = build_game(game_name, batch_size=1, device="cpu")
    strongest = env.anchor_names()[-1]

    # Measure strongest anchor vs random by playing them head-to-head across both seats.
    wins = 0.0
    total = 0
    for seat in (1, -1):
        e = build_game(game_name, batch_size=24, device="cpu")
        e.reset(seed=777 + seat)
        gen = torch.Generator().manual_seed(555 + seat)
        while not bool(e.done.all()):
            active = ~e.done
            s_turn = active & (e.current_player == seat)
            r_turn = active & (e.current_player == -seat)
            act = torch.zeros(e.batch_size, dtype=torch.long)
            if bool(s_turn.any()):
                act = torch.where(s_turn, e.anchor_action(strongest, generator=gen), act)
            if bool(r_turn.any()):
                act = torch.where(r_turn, e.anchor_action("random", generator=gen), act)
            e.step(act)
        wins += float((e.winner == seat).sum().item()) + 0.5 * float((e.winner == 0).sum().item())
        total += 24
    wr = 100.0 * wins / total
    assert wr >= 75.0, f"{game_name}: strongest anchor '{strongest}' only scored {wr:.1f}% vs random"


def test_generals_fog_of_war_hides_enemy_general_at_start() -> None:
    """MiniGeneralsGame must strictly hide the enemy general and enemy tiles under initial fog of war."""
    env = build_game("generals8", batch_size=16, device="cpu")
    obs = env.reset(seed=42)
    # Channel 2 = visible enemy tiles, Channel 7 = visible generals, Channel 8 = fog mask.
    assert float(obs[:, 2].sum().item()) == 0.0, "Enemy tiles leaked through initial fog of war!"
    # Only 1 general (own general) should be visible per board at start.
    visible_generals_per_board = obs[:, 7].sum(dim=(1, 2))
    assert bool((visible_generals_per_board == 1.0).all()), f"Expected 1 visible general, got {visible_generals_per_board}"
    # Most of the 8x8 board should start under fog (>40 cells fogged).
    assert float(obs[:, 8].sum(dim=(1, 2)).min().item()) >= 40.0


def test_pokebattle_hides_unrevealed_opponent_bench_at_start() -> None:
    """PokeBattle3v3Game must strictly hide unrevealed opponent reserve slots 1 and 2."""
    env = build_game("pokebattle3v3", batch_size=16, device="cpu")
    obs = env.reset(seed=42)
    # Col 0 = my team (all 3 slots visible -> channel 11 is_hidden == 0).
    assert float(obs[:, 11, :, 0].sum().item()) == 0.0
    # Col 1 = opp team: slot 0 visible (hidden==0), slots 1 & 2 hidden (hidden==1) and all other visible feats == 0!
    assert float(obs[:, 11, 0, 1].sum().item()) == 0.0
    assert bool((obs[:, 11, 1:, 1] == 1.0).all())
    # Opponent unrevealed HP/stats/types (channels 0..5, 7..10, 12..19) must be strictly zero!
    for ch in list(range(0, 6)) + list(range(7, 11)) + list(range(12, 20)):
        assert float(obs[:, ch, 1:, 1].abs().sum().item()) == 0.0, f"Channel {ch} leaked hidden opponent bench!"


def test_polytopia_fog_of_war_and_economy_isolation() -> None:
    """PolytopiaLiteGame must strictly hide enemy capital & units under initial 3x3 fog of war."""
    env = build_game("polytopia7", batch_size=16, device="cpu")
    obs = env.reset(seed=42)
    assert obs.shape == (16, 13, 7, 7)
    # Channel 1 = visible enemy cities, Channels 7..9 = visible enemy units -> must be 0 at start!
    assert float(obs[:, 1].sum().item()) == 0.0, "Enemy capital leaked through Polytopia fog of war!"
    assert float(obs[:, 7:10].sum().item()) == 0.0, "Enemy units leaked through Polytopia fog of war!"
    # Channel 10 = fog mask: at least 35/49 cells must start fogged.
    assert float(obs[:, 10].sum(dim=(1, 2)).min().item()) >= 35.0
    # Channel 11 = my_stars / 20.0 == 4/20 = 0.2
    assert torch.allclose(obs[:, 11], torch.full_like(obs[:, 11], 0.2))
    # Export frame produces valid JSON-serializable dict for visual replay.
    fr = env.export_frame(0)
    assert fr["stars"] == [4, 4] and len(fr["terrain"]) == 7 and len(fr["terrain"][0]) == 7


def test_evaluate_against_anchors_smoke() -> None:
    """Anchor evaluation harness returns clean bounded scores and zero illegal moves for legal policy."""

    def uniform_legal_policy(obs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        return legal.float().argmax(dim=-1)

    res = evaluate_against_anchors(
        make_game_factory("hex7"),
        uniform_legal_policy,
        device="cpu",
        games_per_anchor_per_seat=4,
        eval_seed=100,
    )
    assert 0.0 <= res["mean_win_rate"] <= 100.0
    assert res["illegal_moves"] == 0
    assert set(res["per_anchor"].keys()) == {"random", "center_bridge", "noisy_path", "shortest_path"}
