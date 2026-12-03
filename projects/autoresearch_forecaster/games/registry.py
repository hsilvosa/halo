"""Registry and factory for training and strictly held-out vectorized games."""

from collections.abc import Callable

import torch

from .base import BatchedGameBase
from .breakthrough_game import BreakthroughGame
from .generals_game import MiniGeneralsGame
from .hex_game import HexGame
from .othello_game import OthelloGame
from .pokebattle_game import PokeBattle3v3Game
from .polytopia_game import PolytopiaLiteGame

TRAIN_GAMES: tuple[str, ...] = ("hex7", "othello6", "generals8", "pokebattle3v3")
HELD_OUT_GAMES: tuple[str, ...] = ("breakthrough7", "hex9", "polytopia7")
ALL_GAMES: tuple[str, ...] = TRAIN_GAMES + HELD_OUT_GAMES


def build_game(name: str, batch_size: int, device: torch.device | str = "cpu") -> BatchedGameBase:
    """Instantiate a vectorized game by canonical registry name."""
    if name == "hex7":
        return HexGame(batch_size=batch_size, board_size=7, device=device, is_held_out=False)
    if name == "hex9":
        return HexGame(batch_size=batch_size, board_size=9, device=device, is_held_out=True)
    if name == "othello6":
        return OthelloGame(batch_size=batch_size, board_size=6, device=device, is_held_out=False)
    if name == "generals8":
        return MiniGeneralsGame(batch_size=batch_size, board_size=8, device=device, is_held_out=False)
    if name == "pokebattle3v3":
        return PokeBattle3v3Game(batch_size=batch_size, device=device, is_held_out=False)
    if name == "breakthrough7":
        return BreakthroughGame(batch_size=batch_size, board_size=7, device=device, is_held_out=True)
    if name == "polytopia7":
        return PolytopiaLiteGame(batch_size=batch_size, board_size=7, device=device, is_held_out=True)
    raise ValueError(f"Unknown game '{name}'. Valid games: {', '.join(ALL_GAMES)}")


def make_game_factory(name: str) -> Callable[[int, torch.device], BatchedGameBase]:
    """Return a callable (batch_size, device) -> BatchedGameBase for evaluation and training."""
    if name not in ALL_GAMES:
        raise ValueError(f"Unknown game '{name}'. Valid games: {', '.join(ALL_GAMES)}")
    return lambda batch_size, device: build_game(name, batch_size=batch_size, device=device)
