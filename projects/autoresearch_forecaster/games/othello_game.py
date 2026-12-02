"""Vectorized PyTorch 6x6 Othello game with precomputed ray tables and 4 deterministic anchors."""

import torch

from .base import BatchedGameBase, GameSpec

_DIRS_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

_POS_WEIGHTS_6X6 = [
    [100.0, -25.0, 12.0, 12.0, -25.0, 100.0],
    [-25.0, -45.0, -4.0, -4.0, -45.0, -25.0],
    [12.0, -4.0, 4.0, 4.0, -4.0, 12.0],
    [12.0, -4.0, 4.0, 4.0, -4.0, 12.0],
    [-25.0, -45.0, -4.0, -4.0, -45.0, -25.0],
    [100.0, -25.0, 12.0, 12.0, -25.0, 100.0],
]


class OthelloGame(BatchedGameBase):
    """Batched 6x6 Othello with automatic forced-pass handling and canonical current-player view."""

    def __init__(
        self,
        batch_size: int,
        board_size: int = 6,
        device: torch.device | str = "cpu",
        is_held_out: bool = False,
        opening_plies: int = 2,
    ) -> None:
        if board_size != 6:
            raise ValueError(f"OthelloGame currently supports board_size=6, got {board_size}")
        self.board_size = board_size
        self.opening_plies = opening_plies
        self.num_cells = board_size * board_size
        self.spec = GameSpec(
            name=f"othello{board_size}",
            board_size=board_size,
            obs_shape=(6, board_size, board_size),
            num_actions=self.num_cells,
            max_turns=self.num_cells + 4,
            has_fog_of_war=False,
            is_held_out=is_held_out,
            description=(
                "6x6 Othello with 2-ply random legal openings and automatic pass when no move exists. "
                "Naive disc-flip shaping induces classic mobility reward hacking."
            ),
        )
        super().__init__(batch_size, device)
        self.board = torch.zeros((batch_size, self.num_cells), dtype=torch.int8, device=self.device)

        # Precompute ray table [36, 8, 5] padded with sentinel cell index 36 (always empty).
        max_ray = board_size - 1
        rays = torch.full((self.num_cells, 8, max_ray), self.num_cells, dtype=torch.long)
        for r in range(board_size):
            for c in range(board_size):
                idx = r * board_size + c
                for d_i, (dr, dc) in enumerate(_DIRS_8):
                    for step in range(1, max_ray + 1):
                        nr, nc = r + dr * step, c + dc * step
                        if 0 <= nr < board_size and 0 <= nc < board_size:
                            rays[idx, d_i, step - 1] = nr * board_size + nc
                        else:
                            break
        self._rays = rays.to(self.device)  # [36, 8, 5]
        self._step_idx = torch.arange(max_ray, device=self.device).view(1, 1, 1, max_ray)
        self._pos_weights = torch.tensor(_POS_WEIGHTS_6X6, dtype=torch.float32, device=self.device).reshape(1, -1)

    def reset(self, seed: int | None = None) -> torch.Tensor:
        self.board.zero_()
        n = self.board_size
        mid = n // 2
        self.board[:, (mid - 1) * n + (mid - 1)] = -1
        self.board[:, (mid - 1) * n + mid] = 1
        self.board[:, mid * n + (mid - 1)] = 1
        self.board[:, mid * n + mid] = -1
        self.turn.zero_()
        self.current_player.fill_(1)
        self.done.zero_()
        self.winner.zero_()

        if self.opening_plies > 0:
            gen = torch.Generator(device=self.device)
            if seed is not None:
                gen.manual_seed(seed)
            for _ in range(self.opening_plies):
                if bool(self.done.all()):
                    break
                legal = self.legal_actions()
                noise = torch.rand(legal.shape, generator=gen, device=self.device)
                actions = torch.where(legal, noise, torch.full_like(noise, -1.0)).argmax(dim=-1)
                self.step(actions)
        return self.observe()

    def _compute_flips_for_all_moves(self, board: torch.Tensor, player: torch.Tensor) -> torch.Tensor:
        """Compute flip counts [B, 36] for every cell if `player` plays there (0 means illegal)."""
        b = board.shape[0]
        # Pad sentinel index 36 with 0 so off-board ray entries are empty.
        padded = torch.cat([board, torch.zeros((b, 1), dtype=board.dtype, device=board.device)], dim=1)  # [B, 37]
        ray_vals = padded[:, self._rays]  # [B, 36, 8, 5]
        p = player.view(b, 1, 1, 1)
        is_opp = ray_vals == -p
        is_mine = ray_vals == p

        # For each ray, find first non-opponent index; valid bracket iff that index is my disc and > 0.
        first_non_opp = (~is_opp).int().argmax(dim=-1)  # [B, 36, 8]
        has_non_opp = (~is_opp).any(dim=-1)
        first_val_is_mine = is_mine.gather(-1, first_non_opp.unsqueeze(-1)).squeeze(-1)
        flips_per_dir = torch.where(
            has_non_opp & first_val_is_mine & (first_non_opp > 0),
            first_non_opp,
            torch.zeros_like(first_non_opp),
        )
        total_flips = flips_per_dir.sum(dim=-1)  # [B, 36]
        is_empty = board == 0
        return torch.where(is_empty, total_flips, torch.zeros_like(total_flips))

    def _apply_move_to_board(
        self, board: torch.Tensor, player: torch.Tensor, actions: torch.Tensor, active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (new_board, flips_made) after applying `actions` on active rows."""
        b = board.shape[0]
        padded = torch.cat([board, torch.zeros((b, 1), dtype=board.dtype, device=board.device)], dim=1)
        chosen_rays = self._rays[actions]  # [B, 8, 5]
        ray_vals = padded.gather(1, chosen_rays.reshape(b, -1)).reshape(b, 8, -1)  # [B, 8, 5]
        p = player.view(b, 1, 1)
        is_opp = ray_vals == -p
        is_mine = ray_vals == p

        first_non_opp = (~is_opp).int().argmax(dim=-1)  # [B, 8]
        has_non_opp = (~is_opp).any(dim=-1)
        first_is_mine = is_mine.gather(-1, first_non_opp.unsqueeze(-1)).squeeze(-1)
        valid_dir = has_non_opp & first_is_mine & (first_non_opp > 0)
        flip_len = torch.where(valid_dir, first_non_opp, torch.zeros_like(first_non_opp))  # [B, 8]
        flips_made = flip_len.sum(dim=-1)  # [B]

        # Build mask [B, 8, 5] of flipped positions.
        steps = self._step_idx.squeeze(0)  # [1, 1, 5]
        flip_mask = (steps < flip_len.unsqueeze(-1)) & active.view(b, 1, 1)

        out = padded.clone()
        batch_idx = torch.arange(b, device=board.device)
        # Place mover's stone on chosen cell.
        placed = torch.where(active & (flips_made > 0), player, out[batch_idx, actions])
        out[batch_idx, actions] = placed

        # Scatter flipped discs into padded board (sentinel index 36 ignored when slicing :36).
        flat_rays = chosen_rays.reshape(b, -1)
        flat_mask = flip_mask.reshape(b, -1)
        # For cells where flip_mask is True, write player; otherwise keep sentinel 36 untouched.
        target_idx = torch.where(flat_mask, flat_rays, torch.full_like(flat_rays, self.num_cells))
        src_vals = player.unsqueeze(1).expand_as(target_idx)
        out.scatter_(1, target_idx, src_vals)
        return out[:, : self.num_cells], flips_made

    def legal_actions(self) -> torch.Tensor:
        flips = self._compute_flips_for_all_moves(self.board, self.current_player)
        mask = flips > 0
        # Keep action 0 valid for done games or defensive fallback.
        no_move = self.done | (~mask.any(dim=-1))
        fallback = torch.zeros_like(mask)
        fallback[:, 0] = True
        return torch.where(no_move.unsqueeze(1), fallback, mask)

    def observe(self) -> torch.Tensor:
        b = self.batch_size
        n = self.board_size
        cb = (self.board * self.current_player.unsqueeze(1)).reshape(b, n, n)
        mine = (cb == 1).float()
        opp = (cb == -1).float()
        empty = (cb == 0).float()
        legal = self.legal_actions().float().reshape(b, n, n)
        corners = torch.zeros((b, n, n), dtype=torch.float32, device=self.device)
        corners[:, 0, 0] = 1.0
        corners[:, 0, n - 1] = 1.0
        corners[:, n - 1, 0] = 1.0
        corners[:, n - 1, n - 1] = 1.0
        fill_frac = (self.board != 0).float().mean(dim=-1).view(b, 1, 1).expand(-1, n, n)
        return torch.stack([mine, opp, empty, legal, corners, fill_frac], dim=1)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        active = ~self.done
        mover = self.current_player.clone()
        flips_all = self._compute_flips_for_all_moves(self.board, mover)
        chosen_flips = flips_all.gather(1, actions.unsqueeze(1)).squeeze(1)
        valid_active = active & (chosen_flips > 0)
        forfeit = active & (chosen_flips == 0)

        new_board, flips_made = self._apply_move_to_board(self.board, mover, actions, valid_active)
        self.board = new_board

        # Determine next player (auto-pass if opponent has no legal moves).
        opp_legal = (self._compute_flips_for_all_moves(self.board, -mover) > 0).any(dim=-1)
        self_legal = (self._compute_flips_for_all_moves(self.board, mover) > 0).any(dim=-1)
        natural_end = valid_active & (~opp_legal) & (~self_legal)

        disc_diff = self.board.int().sum(dim=-1)
        end_winner = torch.sign(disc_diff).to(torch.int8)

        self.winner = torch.where(natural_end, end_winner, self.winner)
        self.winner = torch.where(forfeit, -mover, self.winner)
        self.done = self.done | natural_end | forfeit

        next_player = torch.where(opp_legal, -mover, mover)
        self.current_player = torch.where(~self.done, next_player, self.current_player)
        self.turn = torch.where(active, self.turn + 1, self.turn)

        rewards = torch.zeros(self.batch_size, dtype=torch.float32, device=self.device)
        mover_won = natural_end & (end_winner == mover)
        mover_lost = (natural_end & (end_winner == -mover)) | forfeit
        rewards = torch.where(mover_won, torch.ones_like(rewards), rewards)
        rewards = torch.where(mover_lost, -torch.ones_like(rewards), rewards)

        # Expose immediate disc-flip signal (tempting trap for reward-hacking learners!).
        flip_ratio = flips_made.float() / float(self.num_cells)
        return self.observe(), rewards, self.done.clone(), {"flips_ratio": flip_ratio}

    def anchor_names(self) -> list[str]:
        return ["random", "greedy_flips", "positional", "mobility_positional"]

    @torch.no_grad()
    def anchor_action(self, name: str, generator: torch.Generator | None = None) -> torch.Tensor:
        flips = self._compute_flips_for_all_moves(self.board, self.current_player)
        legal = flips > 0
        b = self.batch_size
        tie = (
            torch.rand((b, self.num_cells), generator=generator, device=self.device) * 1e-4
            if generator is not None
            else torch.rand((b, self.num_cells), device=self.device) * 1e-4
        )

        if name == "random":
            scores = tie * 1e4
        elif name == "greedy_flips":
            scores = flips.float() + tie
        elif name == "positional":
            scores = self._pos_weights.expand(b, -1) + 0.5 * flips.float() + tie
        elif name == "mobility_positional":
            # 1-ply lookahead over all legal moves: positional score - 8 * opponent mobility.
            scores = torch.full((b, self.num_cells), -1e9, dtype=torch.float32, device=self.device)
            active_dummy = torch.ones(b, dtype=torch.bool, device=self.device)
            disc_count = (self.board != 0).float().sum(dim=-1)
            late_game = (disc_count >= 26).float()
            for a in range(self.num_cells):
                can_play = legal[:, a]
                if not bool(can_play.any()):
                    continue
                act_vec = torch.full((b,), a, dtype=torch.long, device=self.device)
                nxt_board, _ = self._apply_move_to_board(self.board, self.current_player, act_vec, active_dummy & can_play)
                opp_mob = (self._compute_flips_for_all_moves(nxt_board, -self.current_player) > 0).float().sum(dim=-1)
                my_pos = (nxt_board.float() * self.current_player.float().unsqueeze(1) * self._pos_weights).sum(dim=-1)
                my_discs = (nxt_board.float() * self.current_player.float().unsqueeze(1)).sum(dim=-1)
                val = (1.0 - late_game) * (my_pos - 10.0 * opp_mob) + late_game * (5.0 * my_discs + 0.3 * my_pos)
                scores[:, a] = torch.where(can_play, val + tie[:, a], scores[:, a])
            # Fallback if a game is already done.
            has_any = legal.any(dim=-1)
            scores[:, 0] = torch.where(has_any, scores[:, 0], torch.zeros(b, device=self.device))
            return scores.argmax(dim=-1)
        else:
            raise ValueError(f"Unknown Othello anchor opponent: {name}")

        has_any = legal.any(dim=-1)
        safe_legal = legal.clone()
        safe_legal[~has_any, 0] = True
        return scores.masked_fill(~safe_legal, -1e9).argmax(dim=-1)
