"""Vectorized PyTorch Hex game (7x7 train, 9x9 held-out) with 4 deterministic anchors."""

import torch
import torch.nn.functional as F

from .base import BatchedGameBase, GameSpec

# 6-neighbor hex adjacency in 3x3 grid coordinates: (-1,0), (-1,+1), (0,-1), (0,+1), (+1,-1), (+1,0).
_HEX_KERNEL_DATA = [
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
    [1.0, 1.0, 0.0],
]


class HexGame(BatchedGameBase):
    """Batched Hex with canonical perspective: current player always connects Top (row 0) to Bottom (row N-1)."""

    def __init__(
        self,
        batch_size: int,
        board_size: int = 7,
        device: torch.device | str = "cpu",
        is_held_out: bool = False,
        opening_plies: int = 2,
    ) -> None:
        self.board_size = board_size
        self.opening_plies = opening_plies
        name = f"hex{board_size}"
        self.spec = GameSpec(
            name=name,
            board_size=board_size,
            obs_shape=(6, board_size, board_size),
            num_actions=board_size * board_size,
            max_turns=board_size * board_size + 2,
            has_fog_of_war=False,
            is_held_out=is_held_out,
            description=(
                f"{board_size}x{board_size} Hex (no swap, {opening_plies}-ply openings). "
                "Current player always connects Top (row 0) to Bottom (row N-1) in canonical view."
            ),
        )
        super().__init__(batch_size, device)
        self.board = torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=self.device)
        self._hex_kernel = torch.tensor(_HEX_KERNEL_DATA, dtype=torch.float32, device=self.device).view(1, 1, 3, 3)

        coords = torch.linspace(-1.0, 1.0, board_size, device=self.device)
        rr, cc = torch.meshgrid(coords, coords, indexing="ij")
        self._row_plane = rr.unsqueeze(0)  # [1, N, N]
        self._col_plane = cc.unsqueeze(0)  # [1, N, N]
        self._center_bonus = (1.0 - 0.35 * (rr.abs() + cc.abs())).reshape(1, board_size * board_size)

    def reset(self, seed: int | None = None) -> torch.Tensor:
        self.board.zero_()
        self.turn.zero_()
        self.current_player.fill_(1)
        self.done.zero_()
        self.winner.zero_()

        if self.opening_plies > 0:
            gen = torch.Generator(device=self.device)
            if seed is not None:
                gen.manual_seed(seed)
            for _ in range(self.opening_plies):
                legal = self.legal_actions()
                noise = torch.rand(legal.shape, generator=gen, device=self.device)
                actions = torch.where(legal, noise, torch.full_like(noise, -1.0)).argmax(dim=-1)
                self._apply_moves(actions)
        return self.observe()

    def _canonical_board(self) -> torch.Tensor:
        """Return board [B, N, N] oriented so current_player is +1 connecting Top to Bottom."""
        is_p2 = (self.current_player == -1).view(-1, 1, 1)
        flipped = (-self.board).transpose(1, 2)
        return torch.where(is_p2, flipped, self.board)

    def observe(self) -> torch.Tensor:
        cb = self._canonical_board()
        mine = (cb == 1).float()
        opp = (cb == -1).float()
        empty = (cb == 0).float()
        row_p = self._row_plane.expand(self.batch_size, -1, -1)
        col_p = self._col_plane.expand(self.batch_size, -1, -1)
        turn_p = (self.turn.float() / float(self.board_size * self.board_size)).view(-1, 1, 1).expand(
            -1, self.board_size, self.board_size
        )
        return torch.stack([mine, opp, empty, row_p, col_p, turn_p], dim=1)

    def legal_actions(self) -> torch.Tensor:
        cb = self._canonical_board()
        mask = (cb == 0).reshape(self.batch_size, -1)
        # Keep action 0 valid for already-done games so callers never see all-False rows.
        done_rows = self.done.unsqueeze(1)
        fallback = torch.zeros_like(mask)
        fallback[:, 0] = True
        return torch.where(done_rows, fallback, mask)

    def _has_top_bottom_connection(self, stones: torch.Tensor) -> torch.Tensor:
        """Vectorized 6-neighbor flood fill checking row 0 -> row N-1 connection. stones: [B, N, N] bool."""
        n = self.board_size
        reach = torch.zeros((self.batch_size, 1, n, n), dtype=torch.float32, device=self.device)
        reach[:, 0, 0, :] = stones[:, 0, :].float()
        stones_f = stones.unsqueeze(1).float()
        max_iters = n * n // 2 + n
        for _ in range(max_iters):
            nxt = (F.conv2d(reach, self._hex_kernel, padding=1) > 0.5).float() * stones_f
            if torch.equal(nxt, reach):
                break
            reach = nxt
        return reach[:, 0, n - 1, :] > 0.5

    def _apply_moves(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Place stones in canonical coordinates and update winner/done/turn/current_player."""
        n = self.board_size
        active = ~self.done
        r_can = actions // n
        c_can = actions % n
        is_p2 = self.current_player == -1
        r = torch.where(is_p2, c_can, r_can)
        c = torch.where(is_p2, r_can, c_can)

        batch_idx = torch.arange(self.batch_size, device=self.device)
        legal_spot = self.board[batch_idx, r, c] == 0
        valid_active = active & legal_spot

        mover = self.current_player.clone()
        new_vals = torch.where(valid_active, mover, self.board[batch_idx, r, c])
        self.board[batch_idx, r, c] = new_vals

        # Check connection for mover (transpose if P2).
        p1_stones = self.board == 1
        p2_stones_t = (self.board == -1).transpose(1, 2)
        mover_stones = torch.where((mover == 1).view(-1, 1, 1), p1_stones, p2_stones_t)
        connected = self._has_top_bottom_connection(mover_stones).any(dim=-1) & valid_active

        # Illegal move by an active player forfeits immediately.
        forfeit = active & (~legal_spot)
        just_won = connected
        just_lost = forfeit

        self.winner = torch.where(just_won, mover, self.winner)
        self.winner = torch.where(just_lost, -mover, self.winner)
        self.done = self.done | just_won | just_lost

        self.turn = torch.where(active, self.turn + 1, self.turn)
        self.current_player = torch.where(~self.done, -self.current_player, self.current_player)

        rewards = torch.zeros(self.batch_size, dtype=torch.float32, device=self.device)
        rewards = torch.where(just_won, torch.ones_like(rewards), rewards)
        rewards = torch.where(just_lost, -torch.ones_like(rewards), rewards)
        return rewards, mover

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        cb_before = self._canonical_board()
        dist_before = self._min_stones_to_connect(cb_before == 1, cb_before == 0)
        rewards, _ = self._apply_moves(actions)
        # Re-orient board to the mover's perspective (who is now -current_player if not done).
        cb_after = self._canonical_board()
        # After step, if game continues, current_player flipped so mover is -1 in cb_after.
        mover_stones_after = torch.where(self.done.view(-1, 1, 1), cb_after == 1, (cb_after == -1).transpose(1, 2))
        empty_after = torch.where(self.done.view(-1, 1, 1), cb_after == 0, (cb_after == 0).transpose(1, 2))
        dist_after = self._min_stones_to_connect(mover_stones_after, empty_after)
        progress = (dist_before - dist_after).clamp(-3.0, 3.0) / float(self.board_size)
        return self.observe(), rewards, self.done.clone(), {"connection_progress": progress}

    def _distance_from_edge(self, mine: torch.Tensor, empty: torch.Tensor, from_top: bool) -> torch.Tensor:
        """Vectorized 0-1 shortest-path distance (stones needed) from Top or Bottom edge. Output [B, N, N]."""
        n = self.board_size
        inf = float(n * n)
        passable = mine | empty
        cost = torch.where(mine, 0.0, torch.where(empty, 1.0, inf))  # [B, N, N]
        dist = torch.full((self.batch_size, n, n), inf, dtype=torch.float32, device=self.device)
        edge_row = 0 if from_top else n - 1
        dist[:, edge_row, :] = cost[:, edge_row, :]

        # 6-neighbor padded min relaxation.
        offsets = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]
        for _ in range(n * 2):
            padded = F.pad(dist, (1, 1, 1, 1), value=inf)
            best_nbr = dist
            for dr, dc in offsets:
                nbr = padded[:, 1 + dr : 1 + dr + n, 1 + dc : 1 + dc + n]
                best_nbr = torch.minimum(best_nbr, nbr)
            nxt = torch.where(passable, torch.minimum(dist, best_nbr + cost), inf)
            if torch.equal(nxt, dist):
                break
            dist = nxt
        return dist

    def _min_stones_to_connect(self, mine: torch.Tensor, empty: torch.Tensor) -> torch.Tensor:
        d_top = self._distance_from_edge(mine, empty, from_top=True)
        return d_top[:, -1, :].min(dim=-1).values

    def anchor_names(self) -> list[str]:
        return ["random", "center_bridge", "shortest_path", "tactical_two_dist"]

    @torch.no_grad()
    def anchor_action(self, name: str, generator: torch.Generator | None = None) -> torch.Tensor:
        legal = self.legal_actions()
        n = self.board_size
        b = self.batch_size
        if generator is None:
            tie = torch.rand((b, n * n), device=self.device) * 1e-4
        else:
            tie = torch.rand((b, n * n), generator=generator, device=self.device) * 1e-4

        if name == "random":
            scores = tie * 1e4
        elif name == "center_bridge":
            cb = self._canonical_board()
            mine_f = (cb == 1).float().unsqueeze(1)
            opp_f = (cb == -1).float().unsqueeze(1)
            mine_nbrs = F.conv2d(mine_f, self._hex_kernel, padding=1).squeeze(1)
            opp_nbrs = F.conv2d(opp_f, self._hex_kernel, padding=1).squeeze(1)
            scores = (0.8 * mine_nbrs + 0.6 * opp_nbrs).reshape(b, -1) + self._center_bonus + tie
        elif name in ("shortest_path", "tactical_two_dist"):
            cb = self._canonical_board()
            mine = cb == 1
            opp = cb == -1
            empty = cb == 0

            d_top = self._distance_from_edge(mine, empty, from_top=True)
            d_bot = self._distance_from_edge(mine, empty, from_top=False)
            my_path = d_top + d_bot - 1.0  # empty cell counted once

            opp_t = opp.transpose(1, 2)
            empty_t = empty.transpose(1, 2)
            o_top = self._distance_from_edge(opp_t, empty_t, from_top=True)
            o_bot = self._distance_from_edge(opp_t, empty_t, from_top=False)
            opp_path = (o_top + o_bot - 1.0).transpose(1, 2)

            if name == "shortest_path":
                scores = -(1.05 * my_path + 0.95 * opp_path).reshape(b, -1) + 0.15 * self._center_bonus + tie
            else:
                # Tactical two-dist: emphasize critical bottleneck cells + bridge defense.
                my_best = my_path.masked_fill(~empty, float(n * n)).amin(dim=(1, 2), keepdim=True)
                opp_best = opp_path.masked_fill(~empty, float(n * n)).amin(dim=(1, 2), keepdim=True)
                win_now = (my_path <= 1.01).float() * 50.0
                must_block = (opp_path <= 1.01).float() * 40.0
                my_crit = torch.exp(-(my_path - my_best).clamp(min=0.0))
                opp_crit = torch.exp(-(opp_path - opp_best).clamp(min=0.0))

                # Bridge cells: empty cells touching >=2 friendly stones AND >=1 opponent stone (save the bridge!).
                mine_nbrs = F.conv2d(mine.float().unsqueeze(1), self._hex_kernel, padding=1).squeeze(1)
                opp_nbrs = F.conv2d(opp.float().unsqueeze(1), self._hex_kernel, padding=1).squeeze(1)
                bridge_save = ((mine_nbrs >= 2.0) & (opp_nbrs >= 1.0)).float() * 1.2
                scores = (
                    win_now + must_block + 3.2 * my_crit + 3.0 * opp_crit + bridge_save
                    - 0.35 * my_path - 0.30 * opp_path
                ).reshape(b, -1) + 0.2 * self._center_bonus + tie
        else:
            raise ValueError(f"Unknown Hex anchor opponent: {name}")

        masked = scores.masked_fill(~legal, -1e9)
        return masked.argmax(dim=-1)
