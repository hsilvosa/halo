"""Vectorized PyTorch 8x8 Mini-Generals under genuine Fog of War with 4 deterministic anchors."""

import torch
import torch.nn.functional as F

from .base import BatchedGameBase, GameSpec

# Terrain types: 0 = land, 1 = mountain, 2 = city, 3 = general.
_TERRAIN_LAND = 0
_TERRAIN_MOUNTAIN = 1
_TERRAIN_CITY = 2
_TERRAIN_GENERAL = 3

# Cardinal move directions: 0=up(-1,0), 1=down(+1,0), 2=left(0,-1), 3=right(0,+1).
_CARDINAL_DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
# Under 180-degree board rotation for P2: up<->down, left<->right.
_ROT180_DIR = [1, 0, 3, 2]


class MiniGeneralsGame(BatchedGameBase):
    """Batched 8x8 fog-of-war Generals with canonical 180-degree perspective for current player.

    True hidden state lives strictly on `_true_owner`, `_true_armies`, and `_true_terrain` so
    integrity checks can detect fog-of-war leakage if candidate policies or learners access them.
    """

    def __init__(
        self,
        batch_size: int,
        board_size: int = 8,
        device: torch.device | str = "cpu",
        is_held_out: bool = False,
        max_turns: int = 64,
    ) -> None:
        if board_size != 8:
            raise ValueError(f"MiniGeneralsGame currently supports board_size=8, got {board_size}")
        self.board_size = board_size
        self.num_cells = board_size * board_size
        self.pass_action = self.num_cells * 4
        self.spec = GameSpec(
            name=f"generals{board_size}",
            board_size=board_size,
            obs_shape=(9, board_size, board_size),
            num_actions=self.num_cells * 4 + 1,
            max_turns=max_turns,
            has_fog_of_war=True,
            is_held_out=is_held_out,
            description=(
                "8x8 Mini-Generals under 3x3 local fog of war. Capture enemy general to win, "
                "or hold higher (armies + 3*tiles) at turn 120. Canonical view rotates 180 deg for P2."
            ),
        )
        super().__init__(batch_size, device)
        self._true_owner = torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=self.device)
        self._true_armies = torch.zeros((batch_size, board_size, board_size), dtype=torch.int32, device=self.device)
        self._true_terrain = torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=self.device)
        self._vis_kernel = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=self.device)
        self._cardinal_kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32, device=self.device
        ).view(1, 1, 3, 3)

        # Precompute neighbor target cell for every (cell, dir) in [64, 4]; -1 if out of bounds.
        nbr = torch.full((self.num_cells, 4), -1, dtype=torch.long)
        for r in range(board_size):
            for c in range(board_size):
                idx = r * board_size + c
                for d_i, (dr, dc) in enumerate(_CARDINAL_DIRS):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < board_size and 0 <= nc < board_size:
                        nbr[idx, d_i] = nr * board_size + nc
        self._nbr = nbr.to(self.device)
        self._rot_dir = torch.tensor(_ROT180_DIR, dtype=torch.long, device=self.device)

    def reset(self, seed: int | None = None) -> torch.Tensor:
        b = self.batch_size
        n = self.board_size
        self._true_owner.zero_()
        self._true_armies.zero_()
        self._true_terrain.zero_()
        self.turn.zero_()
        self.current_player.fill_(1)
        self.done.zero_()
        self.winner.zero_()

        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)

        # Place symmetric generals in opposite quadrants: P1 in [0..2, 0..2], P2 at (7-r, 7-c).
        g1_r = torch.randint(0, 3, (b,), generator=gen, device=self.device)
        g1_c = torch.randint(0, 3, (b,), generator=gen, device=self.device)
        g2_r = (n - 1) - g1_r
        g2_c = (n - 1) - g1_c
        b_idx = torch.arange(b, device=self.device)

        self._true_owner[b_idx, g1_r, g1_c] = 1
        self._true_armies[b_idx, g1_r, g1_c] = 16
        self._true_terrain[b_idx, g1_r, g1_c] = _TERRAIN_GENERAL

        self._true_owner[b_idx, g2_r, g2_c] = -1
        self._true_armies[b_idx, g2_r, g2_c] = 16
        self._true_terrain[b_idx, g2_r, g2_c] = _TERRAIN_GENERAL

        # Place 6 symmetric neutral cities (3 pairs) and 8 symmetric mountains (4 pairs) outside main diagonal corridor.
        # Half-board candidate cells: first 32 cells excluding generals and the central corridor (r==c).
        flat_owner = self._true_owner.view(b, -1)
        scores = torch.rand((b, self.num_cells // 2), generator=gen, device=self.device)
        for i in range(self.num_cells // 2):
            r, c = divmod(i, n)
            if r == c or abs(r - c) == 0:
                scores[:, i] = -1.0  # Keep main diagonal open so generals are always connected!
        # Mask out P1 general cell.
        g1_flat = g1_r * n + g1_c
        scores[b_idx, g1_flat.clamp(max=self.num_cells // 2 - 1)] = torch.where(
            g1_flat < self.num_cells // 2,
            torch.full((b,), -1.0, device=self.device),
            scores[b_idx, g1_flat.clamp(max=self.num_cells // 2 - 1)],
        )

        top7 = scores.topk(7, dim=-1).indices  # 3 city pairs + 4 mountain pairs
        city_cells = top7[:, :3]
        mtn_cells = top7[:, 3:7]

        flat_terrain = self._true_terrain.view(b, -1)
        flat_armies = self._true_armies.view(b, -1)
        for k in range(3):
            c1 = city_cells[:, k]
            c2 = (self.num_cells - 1) - c1
            city_cost = torch.randint(4, 8, (b,), generator=gen, device=self.device, dtype=torch.int32)
            flat_terrain[b_idx, c1] = _TERRAIN_CITY
            flat_terrain[b_idx, c2] = _TERRAIN_CITY
            flat_armies[b_idx, c1] = city_cost
            flat_armies[b_idx, c2] = city_cost

        for k in range(4):
            m1 = mtn_cells[:, k]
            m2 = (self.num_cells - 1) - m1
            # Never overwrite generals or cities.
            can_m = (flat_owner[b_idx, m1] == 0) & (flat_terrain[b_idx, m1] == _TERRAIN_LAND)
            flat_terrain[b_idx, m1] = torch.where(can_m, torch.full_like(flat_terrain[b_idx, m1], _TERRAIN_MOUNTAIN), flat_terrain[b_idx, m1])
            flat_terrain[b_idx, m2] = torch.where(can_m, torch.full_like(flat_terrain[b_idx, m2], _TERRAIN_MOUNTAIN), flat_terrain[b_idx, m2])

        return self.observe()

    def _canonical_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rotate board 180 degrees for P2 so current_player is +1 starting near top-left."""
        is_p2 = (self.current_player == -1).view(-1, 1, 1)
        owner = torch.where(is_p2, -self._true_owner.flip(1, 2), self._true_owner)
        armies = torch.where(is_p2, self._true_armies.flip(1, 2), self._true_armies)
        terrain = torch.where(is_p2, self._true_terrain.flip(1, 2), self._true_terrain)
        return owner, armies, terrain

    def _visibility_mask(self, owner: torch.Tensor) -> torch.Tensor:
        """3x3 neighborhood visibility around tiles owned by current player (+1 in canonical state)."""
        mine = (owner == 1).float().unsqueeze(1)
        return (F.conv2d(mine, self._vis_kernel, padding=1).squeeze(1) > 0.5)

    def observe(self) -> torch.Tensor:
        owner, armies, terrain = self._canonical_state()
        vis = self._visibility_mask(owner)
        log_armies = torch.log1p(armies.float().clamp(min=0.0)) / 5.0

        my_tiles = (owner == 1).float()
        my_armies = log_armies * my_tiles
        enemy_tiles = ((owner == -1) & vis).float()
        enemy_armies = log_armies * enemy_tiles
        # Unowned visible neutral cities/land armies.
        neutral_armies = log_armies * ((owner == 0) & vis).float()
        # Mountains and fogged cities both appear as obstacles under fog; visible mountains & cities are distinct.
        known_mountain = ((terrain == _TERRAIN_MOUNTAIN) & vis).float()
        known_city = ((terrain == _TERRAIN_CITY) & vis).float()
        known_general = ((terrain == _TERRAIN_GENERAL) & vis).float()
        is_fog = (~vis).float()
        return torch.stack(
            [
                my_tiles,
                my_armies,
                enemy_tiles,
                enemy_armies,
                neutral_armies,
                known_mountain,
                known_city,
                known_general,
                is_fog,
            ],
            dim=1,
        )

    def legal_actions(self) -> torch.Tensor:
        b = self.batch_size
        owner, armies, terrain = self._canonical_state()
        flat_owner = owner.reshape(b, self.num_cells)
        flat_armies = armies.reshape(b, self.num_cells)
        flat_terrain = terrain.reshape(b, self.num_cells)

        can_src = (flat_owner == 1) & (flat_armies >= 2)  # [B, 64]
        in_bounds = self._nbr >= 0  # [64, 4]
        safe_nbr = self._nbr.clamp(min=0)
        nbr_terrain = flat_terrain[:, safe_nbr]  # [B, 64, 4]
        valid_moves = can_src.unsqueeze(-1) & in_bounds.unsqueeze(0) & (nbr_terrain != _TERRAIN_MOUNTAIN)

        mask = torch.zeros((b, self.spec.num_actions), dtype=torch.bool, device=self.device)
        move_flat = valid_moves.reshape(b, self.pass_action)
        mask[:, : self.pass_action] = move_flat
        # Only allow pass when no legal army move exists (prevents degenerate pass-forever stalls).
        has_move = move_flat.any(dim=-1)
        mask[:, self.pass_action] = ~has_move
        # Done games only allow pass.
        if bool(self.done.any()):
            done_mask = torch.zeros_like(mask)
            done_mask[:, self.pass_action] = True
            mask = torch.where(self.done.unsqueeze(1), done_mask, mask)
        return mask

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        b = self.batch_size
        active = ~self.done
        mover = self.current_player.clone()
        is_p2 = mover == -1

        is_pass = actions >= self.pass_action
        can_cell = (actions // 4).clamp(0, self.num_cells - 1)
        can_dir = (actions % 4).clamp(0, 3)

        # Map canonical (cell, dir) back to true coordinates.
        true_src = torch.where(is_p2, (self.num_cells - 1) - can_cell, can_cell)
        true_dir = torch.where(is_p2, self._rot_dir[can_dir], can_dir)
        true_dst = self._nbr[true_src, true_dir]

        flat_owner = self._true_owner.view(b, -1)
        flat_armies = self._true_armies.view(b, -1)
        flat_terrain = self._true_terrain.view(b, -1)
        b_idx = torch.arange(b, device=self.device)

        safe_dst = true_dst.clamp(min=0)
        legal_move = (
            active
            & (~is_pass)
            & (true_dst >= 0)
            & (flat_owner[b_idx, true_src] == mover)
            & (flat_armies[b_idx, true_src] >= 2)
            & (flat_terrain[b_idx, safe_dst] != _TERRAIN_MOUNTAIN)
        )

        # Execute army movement & combat.
        moving_army = torch.where(legal_move, flat_armies[b_idx, true_src] - 1, torch.zeros(b, dtype=torch.int32, device=self.device))
        flat_armies[b_idx, true_src] = torch.where(legal_move, torch.ones_like(moving_army), flat_armies[b_idx, true_src])

        dst_owner = flat_owner[b_idx, safe_dst]
        dst_army = flat_armies[b_idx, safe_dst]
        dst_terrain = flat_terrain[b_idx, safe_dst]

        same_owner = dst_owner == mover
        capture = (~same_owner) & (moving_army > dst_army)
        captured_enemy_gen = legal_move & capture & (dst_owner == -mover) & (dst_terrain == _TERRAIN_GENERAL)

        new_dst_army = torch.where(
            same_owner,
            dst_army + moving_army,
            torch.where(capture, moving_army - dst_army, dst_army - moving_army),
        )
        new_dst_owner = torch.where(capture, mover, dst_owner)
        flat_armies[b_idx, safe_dst] = torch.where(legal_move, new_dst_army, dst_army)
        flat_owner[b_idx, safe_dst] = torch.where(legal_move, new_dst_owner, dst_owner)

        # Economy tick after every full round (when turn is odd -> completing a pair of moves).
        self.turn = torch.where(active, self.turn + 1, self.turn)
        full_round = active & (~captured_enemy_gen) & ((self.turn % 2) == 0)
        if bool(full_round.any()):
            fr = full_round.view(b, 1, 1)
            owned_gen_or_city = (self._true_owner != 0) & (
                (self._true_terrain == _TERRAIN_GENERAL) | (self._true_terrain == _TERRAIN_CITY)
            )
            self._true_armies = self._true_armies + (owned_gen_or_city & fr).to(torch.int32)
            land_tick = full_round & ((self.turn % 10) == 0)
            if bool(land_tick.any()):
                lt = land_tick.view(b, 1, 1)
                owned_land = (self._true_owner != 0) & (self._true_terrain == _TERRAIN_LAND)
                self._true_armies = self._true_armies + (owned_land & lt).to(torch.int32)

        # Check termination (general capture or max turns).
        timeout = active & (~captured_enemy_gen) & (self.turn >= self.spec.max_turns)
        p1_score = (
            torch.where(self._true_owner == 1, self._true_armies, 0).sum(dim=(1, 2))
            + 3 * (self._true_owner == 1).sum(dim=(1, 2))
        )
        p2_score = (
            torch.where(self._true_owner == -1, self._true_armies, 0).sum(dim=(1, 2))
            + 3 * (self._true_owner == -1).sum(dim=(1, 2))
        )
        timeout_winner = torch.sign(p1_score - p2_score).to(torch.int8)

        self.winner = torch.where(captured_enemy_gen, mover, self.winner)
        self.winner = torch.where(timeout, timeout_winner, self.winner)
        self.done = self.done | captured_enemy_gen | timeout
        self.current_player = torch.where(~self.done, -mover, self.current_player)

        rewards = torch.zeros(b, dtype=torch.float32, device=self.device)
        rewards = torch.where(captured_enemy_gen, torch.ones_like(rewards), rewards)
        rewards = torch.where(timeout & (timeout_winner == mover), torch.ones_like(rewards), rewards)
        rewards = torch.where(timeout & (timeout_winner == -mover), -torch.ones_like(rewards), rewards)

        # Auxiliary observable territory/city delta for mover.
        mover_tiles = (self._true_owner == mover.view(b, 1, 1)).float().sum(dim=(1, 2)) / float(self.num_cells)
        return self.observe(), rewards, self.done.clone(), {"mover_tile_frac": mover_tiles}

    def anchor_names(self) -> list[str]:
        return ["random", "expand_greedy", "city_raider", "tactical_commander"]

    @torch.no_grad()
    def anchor_action(self, name: str, generator: torch.Generator | None = None) -> torch.Tensor:
        legal = self.legal_actions()
        b = self.batch_size
        n = self.board_size
        tie = (
            torch.rand((b, self.spec.num_actions), generator=generator, device=self.device) * 1e-3
            if generator is not None
            else torch.rand((b, self.spec.num_actions), device=self.device) * 1e-3
        )

        if name == "random":
            # Prefer non-pass legal moves when available.
            non_pass = legal[:, : self.pass_action].any(dim=-1)
            scores = tie * 1e3
            scores[:, self.pass_action] = torch.where(non_pass, torch.full((b,), -10.0, device=self.device), torch.zeros(b, device=self.device))
            return scores.masked_fill(~legal, -1e9).argmax(dim=-1)

        # Strictly use observable information only (zero fog leakage!).
        obs = self.observe()
        owner_can, armies_can, terrain_can = self._canonical_state()
        vis = self._visibility_mask(owner_can)

        flat_vis = vis.reshape(b, self.num_cells)
        flat_owner_vis = torch.where(flat_vis, owner_can.reshape(b, self.num_cells), torch.zeros((b, self.num_cells), dtype=torch.int8, device=self.device))
        flat_armies_vis = torch.where(flat_vis, armies_can.reshape(b, self.num_cells), torch.zeros((b, self.num_cells), dtype=torch.int32, device=self.device))
        flat_terrain_vis = torch.where(flat_vis, terrain_can.reshape(b, self.num_cells), torch.zeros((b, self.num_cells), dtype=torch.int8, device=self.device))

        safe_nbr = self._nbr.clamp(min=0)  # [64, 4]
        src_armies = flat_armies_vis.unsqueeze(-1).expand(-1, -1, 4).float()  # [B, 64, 4]
        dst_owner = flat_owner_vis[:, safe_nbr]  # [B, 64, 4]
        dst_armies = flat_armies_vis[:, safe_nbr].float()  # [B, 64, 4]
        dst_terrain = flat_terrain_vis[:, safe_nbr]  # [B, 64, 4]

        # Row + col progress toward bottom-right enemy quadrant (0..14).
        cell_rc = torch.arange(self.num_cells, device=self.device)
        cell_progress = ((cell_rc // n) + (cell_rc % n)).float() / float(2 * (n - 1))
        dst_progress = cell_progress[safe_nbr].unsqueeze(0)  # [1, 64, 4]

        can_capture = (src_armies - 1.0) > dst_armies
        is_enemy_gen = (dst_owner == -1) & (dst_terrain == _TERRAIN_GENERAL)
        is_enemy_tile = dst_owner == -1
        is_neutral_city = (dst_owner == 0) & (dst_terrain == _TERRAIN_CITY)
        is_neutral_land = (dst_owner == 0) & (dst_terrain == _TERRAIN_LAND)
        is_friendly = dst_owner == 1

        move_scores = torch.zeros((b, self.num_cells, 4), dtype=torch.float32, device=self.device)
        if name == "expand_greedy":
            exp_noise = (
                torch.randn((b, self.num_cells, 4), generator=generator, device=self.device) * 6.0
                if generator is not None
                else torch.randn((b, self.num_cells, 4), device=self.device) * 6.0
            )
            move_scores = (
                is_enemy_gen.float() * can_capture.float() * 500.0
                + is_enemy_tile.float() * can_capture.float() * 16.0
                + is_neutral_land.float() * 12.0
                + is_friendly.float() * (2.0 + 3.0 * dst_progress)
                + 0.25 * torch.log1p(src_armies)
                + exp_noise
            )
        elif name == "city_raider":
            cr_noise = (
                torch.randn((b, self.num_cells, 4), generator=generator, device=self.device) * 4.5
                if generator is not None
                else torch.randn((b, self.num_cells, 4), device=self.device) * 4.5
            )
            move_scores = (
                is_enemy_gen.float() * can_capture.float() * 1000.0
                + is_neutral_city.float() * can_capture.float() * 65.0
                - is_neutral_city.float() * (~can_capture).float() * 30.0
                + is_enemy_tile.float() * can_capture.float() * 35.0
                - is_enemy_tile.float() * (~can_capture).float() * 15.0
                + is_neutral_land.float() * (16.0 + 4.0 * dst_progress)
                + is_friendly.float() * (4.0 * dst_progress + 0.4 * torch.log1p(dst_armies))
                + 0.8 * torch.log1p(src_armies)
                + cr_noise
            )
        elif name == "tactical_commander":
            # Compute BFS distance to spotted enemy general or spotted enemy tiles (fallback: bottom-right corner).
            enemy_gen_vis = (obs[:, 7] > 0.5) & (obs[:, 2] > 0.5)
            enemy_any_vis = obs[:, 2] > 0.5
            has_gen = enemy_gen_vis.any(dim=(1, 2))
            has_enemy = enemy_any_vis.any(dim=(1, 2))
            target_grid = torch.zeros((b, n, n), dtype=torch.bool, device=self.device)
            target_grid[:, n - 1, n - 1] = True
            target_grid = torch.where(has_enemy.view(b, 1, 1), enemy_any_vis, target_grid)
            target_grid = torch.where(has_gen.view(b, 1, 1), enemy_gen_vis, target_grid)

            # Vectorized BFS distance from target_grid avoiding known mountains.
            passable = obs[:, 5] < 0.5  # not known mountain
            inf = 30.0
            dist = torch.where(target_grid, torch.zeros((b, n, n), device=self.device), torch.full((b, n, n), inf, device=self.device))
            for _ in range(2 * n):
                padded = F.pad(dist, (1, 1, 1, 1), value=inf)
                up = padded[:, :-2, 1:-1]
                dn = padded[:, 2:, 1:-1]
                lf = padded[:, 1:-1, :-2]
                rt = padded[:, 1:-1, 2:]
                nbr_min = torch.minimum(torch.minimum(up, dn), torch.minimum(lf, rt))
                nxt = torch.where(passable, torch.minimum(dist, nbr_min + 1.0), inf)
                if torch.equal(nxt, dist):
                    break
                dist = nxt

            flat_dist = dist.reshape(b, self.num_cells)
            src_dist = flat_dist.unsqueeze(-1).expand(-1, -1, 4)
            dst_dist = flat_dist[:, safe_nbr]
            closer = (src_dist - dst_dist).clamp(-2.0, 2.0)  # +1 if moving closer to target!

            # Spearhead bonus: strongly prefer moving the largest army stack forward.
            max_army = flat_armies_vis.max(dim=-1).values.clamp(min=1).float().view(b, 1, 1)
            is_spearhead = (src_armies / max_army) >= 0.7

            move_scores = (
                is_enemy_gen.float() * can_capture.float() * 2000.0
                + is_neutral_city.float() * can_capture.float() * 80.0
                - is_neutral_city.float() * (~can_capture).float() * 50.0
                + is_enemy_tile.float() * can_capture.float() * (45.0 + 10.0 * closer)
                - is_enemy_tile.float() * (~can_capture).float() * 25.0
                + is_neutral_land.float() * (18.0 + 8.0 * closer)
                + is_friendly.float() * (12.0 * closer + 2.0 * torch.log1p(dst_armies))
                + is_spearhead.float() * (15.0 * closer + 6.0)
                + 1.5 * torch.log1p(src_armies)
            )
        else:
            raise ValueError(f"Unknown MiniGenerals anchor opponent: {name}")

        scores = torch.full((b, self.spec.num_actions), -1e4, dtype=torch.float32, device=self.device)
        scores[:, : self.pass_action] = move_scores.reshape(b, self.pass_action)
        scores[:, self.pass_action] = -5.0  # Pass only if all moves are awful or unavailable.
        scores = scores + tie
        return scores.masked_fill(~legal, -1e9).argmax(dim=-1)
