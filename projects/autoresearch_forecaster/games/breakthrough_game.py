"""Vectorized PyTorch 7x7 Breakthrough (strictly held-out fresh evaluation game) with 4 anchors."""

import torch

from .base import BatchedGameBase, GameSpec

# Move directions for current player advancing upward (row -> row - 1): 0=diag-left, 1=straight, 2=diag-right.
_BT_DC = [-1, 0, 1]


class BreakthroughGame(BatchedGameBase):
    """Batched 7x7 Breakthrough with canonical perspective (current player always moves toward row 0)."""

    def __init__(
        self,
        batch_size: int,
        board_size: int = 7,
        device: torch.device | str = "cpu",
        is_held_out: bool = True,
        opening_plies: int = 2,
    ) -> None:
        self.board_size = board_size
        self.num_cells = board_size * board_size
        self.opening_plies = opening_plies
        self.spec = GameSpec(
            name=f"breakthrough{board_size}",
            board_size=board_size,
            obs_shape=(6, board_size, board_size),
            num_actions=self.num_cells * 3,
            max_turns=board_size * board_size * 3,
            has_fog_of_war=False,
            is_held_out=is_held_out,
            description=(
                f"{board_size}x{board_size} Breakthrough (strictly held-out game). "
                "Pawns advance forward or diagonally forward (capturing diagonally). First to row 0 wins."
            ),
        )
        super().__init__(batch_size, device)
        self.board = torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=self.device)
        row_prog = torch.linspace(1.0, 0.0, board_size, device=self.device).view(1, board_size, 1).expand(1, board_size, board_size)
        col_center = (1.0 - torch.linspace(-1.0, 1.0, board_size, device=self.device).abs()).view(1, 1, board_size).expand(1, board_size, board_size)
        self._row_prog = row_prog
        self._col_center = col_center

        # Precompute canonical target (dst_r, dst_c) for each action a = (r*N + c)*3 + d.
        dst_r = torch.full((self.num_cells, 3), -1, dtype=torch.long)
        dst_c = torch.full((self.num_cells, 3), -1, dtype=torch.long)
        for r in range(board_size):
            for c in range(board_size):
                idx = r * board_size + c
                for d_i, dc in enumerate(_BT_DC):
                    nr, nc = r - 1, c + dc
                    if 0 <= nr < board_size and 0 <= nc < board_size:
                        dst_r[idx, d_i] = nr
                        dst_c[idx, d_i] = nc
        self._dst_r = dst_r.to(self.device)
        self._dst_c = dst_c.to(self.device)
        self._dst_flat = torch.where(dst_r >= 0, dst_r * board_size + dst_c, torch.full_like(dst_r, -1)).to(self.device)

    def reset(self, seed: int | None = None) -> torch.Tensor:
        self.board.zero_()
        # P1 (+1) starts on bottom 2 rows advancing upward toward row 0; P2 (-1) on top 2 rows advancing downward.
        self.board[:, -2:, :] = 1
        self.board[:, :2, :] = -1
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

    def _canonical_board(self) -> torch.Tensor:
        is_p2 = (self.current_player == -1).view(-1, 1, 1)
        return torch.where(is_p2, -self.board.flip(1), self.board)

    def observe(self) -> torch.Tensor:
        b = self.batch_size
        n = self.board_size
        cb = self._canonical_board()
        mine = (cb == 1).float()
        opp = (cb == -1).float()
        empty = (cb == 0).float()
        prog = self._row_prog.expand(b, -1, -1)
        center = self._col_center.expand(b, -1, -1)
        turn_p = (self.turn.float() / float(self.spec.max_turns)).view(b, 1, 1).expand(-1, n, n)
        return torch.stack([mine, opp, empty, prog, center, turn_p], dim=1)

    def _legal_from_canonical(self, cb: torch.Tensor) -> torch.Tensor:
        b = cb.shape[0]
        flat = cb.reshape(b, self.num_cells)
        is_mine = flat == 1  # [B, N*N]
        in_bounds = self._dst_flat >= 0  # [N*N, 3]
        safe_dst = self._dst_flat.clamp(min=0)
        dst_val = flat[:, safe_dst]  # [B, N*N, 3]

        # Straight move (d==1) requires empty dst; diagonal moves (d in {0,2}) allow empty or enemy (-1).
        is_straight = torch.tensor([False, True, False], device=cb.device).view(1, 1, 3)
        dst_ok = torch.where(is_straight, dst_val == 0, dst_val != 1)
        mask = (is_mine.unsqueeze(-1) & in_bounds.unsqueeze(0) & dst_ok).reshape(b, -1)
        return mask

    def legal_actions(self) -> torch.Tensor:
        mask = self._legal_from_canonical(self._canonical_board())
        no_move = self.done | (~mask.any(dim=-1))
        fallback = torch.zeros_like(mask)
        fallback[:, 0] = True
        return torch.where(no_move.unsqueeze(1), fallback, mask)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        b = self.batch_size
        n = self.board_size
        active = ~self.done
        mover = self.current_player.clone()
        is_p2 = mover == -1

        cb = self._canonical_board()
        legal = self._legal_from_canonical(cb)
        is_legal = legal.gather(1, actions.unsqueeze(1)).squeeze(1)
        valid_active = active & is_legal
        forfeit = active & (~is_legal)

        src_can = actions // 3
        d_can = actions % 3
        src_r_can = src_can // n
        src_c = src_can % n
        dst_r_can = self._dst_r[src_can, d_can].clamp(0, n - 1)
        dst_c = self._dst_c[src_can, d_can].clamp(0, n - 1)

        src_r = torch.where(is_p2, (n - 1) - src_r_can, src_r_can)
        dst_r = torch.where(is_p2, (n - 1) - dst_r_can, dst_r_can)

        b_idx = torch.arange(b, device=self.device)
        captured = valid_active & (self.board[b_idx, dst_r, dst_c] == -mover)
        self.board[b_idx, src_r, src_c] = torch.where(valid_active, torch.zeros(b, dtype=torch.int8, device=self.device), self.board[b_idx, src_r, src_c])
        self.board[b_idx, dst_r, dst_c] = torch.where(valid_active, mover, self.board[b_idx, dst_r, dst_c])

        reached_goal = valid_active & (dst_r_can == 0)
        opp_wiped = valid_active & ((self.board == -mover.view(b, 1, 1)).sum(dim=(1, 2)) == 0)
        just_won = reached_goal | opp_wiped
        just_lost = forfeit

        self.winner = torch.where(just_won, mover, self.winner)
        self.winner = torch.where(just_lost, -mover, self.winner)
        self.done = self.done | just_won | just_lost

        self.turn = torch.where(active, self.turn + 1, self.turn)
        timeout = active & (~self.done) & (self.turn >= self.spec.max_turns)
        if bool(timeout.any()):
            p1_cnt = (self.board == 1).sum(dim=(1, 2))
            p2_cnt = (self.board == -1).sum(dim=(1, 2))
            tw = torch.sign(p1_cnt - p2_cnt).to(torch.int8)
            self.winner = torch.where(timeout, tw, self.winner)
            self.done = self.done | timeout

        self.current_player = torch.where(~self.done, -mover, self.current_player)
        rewards = torch.zeros(b, dtype=torch.float32, device=self.device)
        rewards = torch.where(just_won, torch.ones_like(rewards), rewards)
        rewards = torch.where(just_lost, -torch.ones_like(rewards), rewards)
        return self.observe(), rewards, self.done.clone(), {"captured": captured.float()}

    def anchor_names(self) -> list[str]:
        return ["random", "rush_forward", "capture_and_advance", "tactical_eval"]

    @torch.no_grad()
    def anchor_action(self, name: str, generator: torch.Generator | None = None) -> torch.Tensor:
        cb = self._canonical_board()
        legal = self._legal_from_canonical(cb)
        b = self.batch_size
        n = self.board_size
        tie = (
            torch.rand((b, self.spec.num_actions), generator=generator, device=self.device) * 1e-3
            if generator is not None
            else torch.rand((b, self.spec.num_actions), device=self.device) * 1e-3
        )

        if name == "random":
            scores = tie * 1e3
        else:
            flat = cb.reshape(b, self.num_cells)
            safe_dst = self._dst_flat.clamp(min=0)  # [N*N, 3]
            dst_val = flat[:, safe_dst]  # [B, N*N, 3]
            is_capture = (dst_val == -1).float()
            dst_r = self._dst_r.clamp(0, n - 1).unsqueeze(0).expand(b, -1, -1)  # [B, N*N, 3]
            advance = (float(n - 1) - dst_r.float()) / float(n - 1)  # 1.0 at goal row 0
            win_now = (dst_r == 0).float()

            if name == "rush_forward":
                scores = (win_now * 500.0 + 12.0 * advance + 4.0 * is_capture).reshape(b, -1) + tie
            else:
                # Compute squares attacked by enemy (-1 advances downward -> attacks (r+1, c+-1)).
                opp_grid = (cb == -1).float()
                opp_att = torch.zeros_like(opp_grid)
                opp_att[:, 1:, :-1] += opp_grid[:, :-1, 1:]
                opp_att[:, 1:, 1:] += opp_grid[:, :-1, :-1]

                # Compute squares defended by friendly (+1 advances upward -> defends (r-1, c+-1)).
                my_grid = (cb == 1).float()
                my_def = torch.zeros_like(my_grid)
                my_def[:, :-1, :-1] += my_grid[:, 1:, 1:]
                my_def[:, :-1, 1:] += my_grid[:, 1:, :-1]

                # Enemy threat at row n-2 (one move away from winning!).
                urgent_threat = torch.zeros_like(opp_grid)
                urgent_threat[:, n - 2, :] = (cb[:, n - 2, :] == -1).float()
                captures_urgent = urgent_threat.reshape(b, -1)[:, safe_dst]

                dst_att = opp_att.reshape(b, -1)[:, safe_dst]
                dst_def = my_def.reshape(b, -1)[:, safe_dst]

                if name == "capture_and_advance":
                    scores = (
                        win_now * 1000.0
                        + captures_urgent * 400.0
                        + is_capture * 28.0
                        + 14.0 * advance * advance
                        - (dst_att > 0).float() * 24.0
                        + (dst_def > 0).float() * 8.0
                    ).reshape(b, -1) + tie
                elif name == "tactical_eval":
                    # Stronger heuristic: penalize hanging pieces, value safe captures, home defense, and passed pawns.
                    hanging = ((dst_att > 0) & (dst_def == 0)).float()
                    losing_trade = (dst_att > dst_def).float()
                    safe_advance = ((dst_att == 0) & (dst_r <= 2)).float() * (3.0 - dst_r.float()) * 25.0
                    # Bonus for keeping home-row defenders intact early.
                    src_r = (torch.arange(self.num_cells, device=self.device) // n).view(1, -1, 1)
                    leave_home = (src_r == (n - 1)).float() * 4.0
                    scores = (
                        win_now * 2000.0
                        + captures_urgent * 800.0
                        + safe_advance
                        + is_capture * (35.0 + 15.0 * (dst_def > 0).float())
                        + 18.0 * advance * advance
                        - hanging * 38.0
                        - losing_trade * 14.0
                        + (dst_def > 0).float() * 10.0
                        - leave_home
                    ).reshape(b, -1) + tie
                else:
                    raise ValueError(f"Unknown Breakthrough anchor opponent: {name}")

        has_any = legal.any(dim=-1)
        safe_legal = legal.clone()
        safe_legal[~has_any, 0] = True
        return scores.masked_fill(~safe_legal, -1e9).argmax(dim=-1)
