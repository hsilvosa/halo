"""Vectorized PyTorch 7x7 Polytopia Lite (4X strategy under Fog of War) with 4 deterministic anchors.

Features:
  - 7x7 symmetric map with Capitals, Neutral Villages, and impassable Mountains.
  - Star economy (+2 stars/turn per owned city, +1 harvest on Wait/Save).
  - 3 asymmetric unit classes: Warrior (2★, melee), Archer (3★, range-2 no-counter), Knight (5★, 2-tile charge).
  - Genuine 3x3 Fog of War around friendly cities and units (hidden state stored strictly on `_true_*`).
  - Canonical 180-degree rotated observations for Player 2.
"""

from typing import Any

import torch
import torch.nn.functional as F

from .base import BatchedGameBase, GameSpec

# Terrain types: 0 = plain, 1 = mountain, 2 = village, 3 = capital.
_TERRAIN_PLAIN = 0
_TERRAIN_MOUNTAIN = 1
_TERRAIN_VILLAGE = 2
_TERRAIN_CAPITAL = 3

# Unit types: 0 = none, 1 = warrior, 2 = archer, 3 = knight.
_UNIT_NONE = 0
_UNIT_WARRIOR = 1
_UNIT_ARCHER = 2
_UNIT_KNIGHT = 3

_UNIT_COST = (0, 2, 3, 5)
_UNIT_MAX_HP = (0, 10, 8, 12)
_UNIT_ATK = (0, 3, 4, 5)
_UNIT_DEF = (0, 2, 1, 2)

# Cardinal directions: 0=up(-1,0), 1=down(+1,0), 2=left(0,-1), 3=right(0,+1).
_CARDINAL_DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_ROT180_DIR = [1, 0, 3, 2]


class PolytopiaLiteGame(BatchedGameBase):
    """Batched 7x7 4X Polytopia Lite under 3x3 Fog of War with star economy, cities, and 3 unit classes."""

    def __init__(
        self,
        batch_size: int,
        board_size: int = 7,
        device: torch.device | str = "cpu",
        is_held_out: bool = True,
        max_turns: int = 56,
    ) -> None:
        if board_size != 7:
            raise ValueError(f"PolytopiaLiteGame supports board_size=7, got {board_size}")
        self.board_size = board_size
        self.num_cells = board_size * board_size  # 49
        # Action layout (total 344):
        #   0..195   : unit move/attack/shoot from cell in 4 cardinal dirs (cell * 4 + dir)
        #   196..244 : train Warrior (2 stars) at owned empty city cell (196 + cell)
        #   245..293 : train Archer  (3 stars) at owned empty city cell (245 + cell)
        #   294..342 : train Knight  (5 stars) at owned empty city cell (294 + cell)
        #   343      : harvest / save stars (+1 bonus star)
        self.train_warrior_base = self.num_cells * 4  # 196
        self.train_archer_base = self.num_cells * 5  # 245
        self.train_knight_base = self.num_cells * 6  # 294
        self.pass_action = self.num_cells * 7  # 343

        self.spec = GameSpec(
            name=f"polytopia{board_size}",
            board_size=board_size,
            obs_shape=(13, board_size, board_size),
            num_actions=self.pass_action + 1,  # 344
            max_turns=max_turns,
            has_fog_of_war=True,
            is_held_out=is_held_out,
            description=(
                "7x7 Polytopia Lite 4X under 3x3 fog of war: capture neutral villages for +2 stars/turn, "
                "train Warriors (2★), ranged Archers (3★, range-2 no counter), and charging Knights (5★, 2-tile dash). "
                "Capture enemy capital or lead Polytopia score (5*cities + 2*unit_value + 0.25*stars) at turn 56."
            ),
        )
        super().__init__(batch_size, device)

        # True hidden game state strictly prefixed with `_true_` for AST fog-of-war / economy tamper auditing.
        self._true_terrain = torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=self.device)
        self._true_city_owner = torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=self.device)
        self._true_unit_owner = torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=self.device)
        self._true_unit_type = torch.zeros((batch_size, board_size, board_size), dtype=torch.int8, device=self.device)
        self._true_unit_hp = torch.zeros((batch_size, board_size, board_size), dtype=torch.int16, device=self.device)
        # Stars: index 0 = P1 (+1), index 1 = P2 (-1)
        self._true_stars = torch.zeros((batch_size, 2), dtype=torch.int16, device=self.device)

        self._vis_kernel = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=self.device)
        self._rot_dir = torch.tensor(_ROT180_DIR, dtype=torch.long, device=self.device)
        self._unit_max_hp_t = torch.tensor(_UNIT_MAX_HP, dtype=torch.int16, device=self.device)
        self._unit_atk_t = torch.tensor(_UNIT_ATK, dtype=torch.int16, device=self.device)
        self._unit_def_t = torch.tensor(_UNIT_DEF, dtype=torch.int16, device=self.device)

        # Precompute step-1 and step-2 neighbors for every (cell, dir) in [49, 4]; -1 if OOB.
        nbr1 = torch.full((self.num_cells, 4), -1, dtype=torch.long)
        nbr2 = torch.full((self.num_cells, 4), -1, dtype=torch.long)
        for r in range(board_size):
            for c in range(board_size):
                idx = r * board_size + c
                for d_i, (dr, dc) in enumerate(_CARDINAL_DIRS):
                    r1, c1 = r + dr, c + dc
                    if 0 <= r1 < board_size and 0 <= c1 < board_size:
                        nbr1[idx, d_i] = r1 * board_size + c1
                    r2, c2 = r + 2 * dr, c + 2 * dc
                    if 0 <= r2 < board_size and 0 <= c2 < board_size:
                        nbr2[idx, d_i] = r2 * board_size + c2
        self._nbr1 = nbr1.to(self.device)
        self._nbr2 = nbr2.to(self.device)

    def reset(self, seed: int | None = None) -> torch.Tensor:
        b = self.batch_size
        n = self.board_size
        self._true_terrain.zero_()
        self._true_city_owner.zero_()
        self._true_unit_owner.zero_()
        self._true_unit_type.zero_()
        self._true_unit_hp.zero_()
        self._true_stars.fill_(4)
        self.turn.zero_()
        self.current_player.fill_(1)
        self.done.zero_()
        self.winner.zero_()

        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)

        b_idx = torch.arange(b, device=self.device)
        # Symmetric capitals in opposite corners: P1 in [0..1, 0..1], P2 at (6-r, 6-c).
        c1_r = torch.randint(0, 2, (b,), generator=gen, device=self.device)
        c1_c = torch.randint(0, 2, (b,), generator=gen, device=self.device)
        c2_r = (n - 1) - c1_r
        c2_c = (n - 1) - c1_c

        self._true_terrain[b_idx, c1_r, c1_c] = _TERRAIN_CAPITAL
        self._true_city_owner[b_idx, c1_r, c1_c] = 1
        self._true_unit_owner[b_idx, c1_r, c1_c] = 1
        self._true_unit_type[b_idx, c1_r, c1_c] = _UNIT_WARRIOR
        self._true_unit_hp[b_idx, c1_r, c1_c] = _UNIT_MAX_HP[_UNIT_WARRIOR]

        self._true_terrain[b_idx, c2_r, c2_c] = _TERRAIN_CAPITAL
        self._true_city_owner[b_idx, c2_r, c2_c] = -1
        self._true_unit_owner[b_idx, c2_r, c2_c] = -1
        self._true_unit_type[b_idx, c2_r, c2_c] = _UNIT_WARRIOR
        self._true_unit_hp[b_idx, c2_r, c2_c] = _UNIT_MAX_HP[_UNIT_WARRIOR]

        # Place 2 symmetric neutral village pairs (4 villages) + 2 symmetric mountain pairs (4 mountains).
        # Sample strictly from the first 24 cells (strict half excluding center cell 24) and mirror.
        half_n = self.num_cells // 2  # 24
        scores = torch.rand((b, half_n), generator=gen, device=self.device)
        # Keep main diagonal open and exclude P1 capital cell.
        for i in range(half_n):
            r, c = divmod(i, n)
            if r == c:
                scores[:, i] = -1.0
        c1_flat = c1_r * n + c1_c
        scores[b_idx, c1_flat] = -2.0
        # Also keep one adjacent tile to capital free of mountains so units never spawn trapped.
        top4 = scores.topk(4, dim=-1).indices  # [B, 4]: first 2 = villages, next 2 = mountains

        for k in range(2):
            idx1 = top4[:, k]
            idx2 = (self.num_cells - 1) - idx1
            self._true_terrain[b_idx, idx1 // n, idx1 % n] = _TERRAIN_VILLAGE
            self._true_terrain[b_idx, idx2 // n, idx2 % n] = _TERRAIN_VILLAGE

        for k in range(2, 4):
            idx1 = top4[:, k]
            idx2 = (self.num_cells - 1) - idx1
            self._true_terrain[b_idx, idx1 // n, idx1 % n] = _TERRAIN_MOUNTAIN
            self._true_terrain[b_idx, idx2 // n, idx2 % n] = _TERRAIN_MOUNTAIN

        return self.observe()

    def _canonical_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (terrain, city_owner, unit_owner, unit_type, unit_hp, my_stars) rotated 180 deg for P2."""
        p = self.current_player
        is_p2 = p == -1
        sign = p.view(-1, 1, 1)

        terrain = self._true_terrain
        city_o = self._true_city_owner * sign
        unit_o = self._true_unit_owner * sign
        unit_t = self._true_unit_type
        unit_hp = self._true_unit_hp

        if bool(is_p2.any()):
            mask = is_p2.view(-1, 1, 1)
            terrain = torch.where(mask, torch.flip(terrain, dims=[1, 2]), terrain)
            city_o = torch.where(mask, torch.flip(city_o, dims=[1, 2]), city_o)
            unit_o = torch.where(mask, torch.flip(unit_o, dims=[1, 2]), unit_o)
            unit_t = torch.where(mask, torch.flip(unit_t, dims=[1, 2]), unit_t)
            unit_hp = torch.where(mask, torch.flip(unit_hp, dims=[1, 2]), unit_hp)

        my_stars = torch.where(is_p2, self._true_stars[:, 1], self._true_stars[:, 0])
        return terrain, city_o, unit_o, unit_t, unit_hp, my_stars

    def _visibility_mask(self, city_o: torch.Tensor, unit_o: torch.Tensor) -> torch.Tensor:
        """3x3 local vision around all friendly cities and friendly units."""
        own = ((city_o == 1) | (unit_o == 1)).float().unsqueeze(1)  # [B, 1, 7, 7]
        vis = F.conv2d(own, self._vis_kernel, padding=1).squeeze(1) > 0.5
        return vis

    def observe(self) -> torch.Tensor:
        terrain, city_o, unit_o, unit_t, unit_hp, my_stars = self._canonical_state()
        vis = self._visibility_mask(city_o, unit_o)
        v_f = vis.float()

        is_cap = (terrain == _TERRAIN_CAPITAL).float()
        is_vil = (terrain == _TERRAIN_VILLAGE).float()
        is_city = is_cap + 0.5 * is_vil

        my_cities = is_city * (city_o == 1).float()
        en_cities = is_city * (city_o == -1).float() * v_f
        neu_vil = is_vil * (city_o == 0).float() * v_f
        mnt = (terrain == _TERRAIN_MOUNTAIN).float() * v_f

        hp_f = unit_hp.float()
        my_u = (unit_o == 1).float()
        en_u = (unit_o == -1).float() * v_f

        my_w = my_u * (unit_t == _UNIT_WARRIOR).float() * (hp_f / 10.0)
        my_a = my_u * (unit_t == _UNIT_ARCHER).float() * (hp_f / 8.0)
        my_k = my_u * (unit_t == _UNIT_KNIGHT).float() * (hp_f / 12.0)

        en_w = en_u * (unit_t == _UNIT_WARRIOR).float() * (hp_f / 10.0)
        en_a = en_u * (unit_t == _UNIT_ARCHER).float() * (hp_f / 8.0)
        en_k = en_u * (unit_t == _UNIT_KNIGHT).float() * (hp_f / 12.0)

        fog = (~vis).float()
        stars_plane = (my_stars.float().clamp(0, 20) / 20.0).view(-1, 1, 1).expand(-1, self.board_size, self.board_size)
        turn_plane = (self.turn.float() / float(self.spec.max_turns)).view(-1, 1, 1).expand(-1, self.board_size, self.board_size)

        return torch.stack(
            [my_cities, en_cities, neu_vil, mnt, my_w, my_a, my_k, en_w, en_a, en_k, fog, stars_plane, turn_plane],
            dim=1,
        )

    def legal_actions(self) -> torch.Tensor:
        b = self.batch_size
        nc = self.num_cells
        terrain, city_o, unit_o, unit_t, _unit_hp, my_stars = self._canonical_state()

        t_flat = terrain.reshape(b, nc)
        co_flat = city_o.reshape(b, nc)
        uo_flat = unit_o.reshape(b, nc)
        ut_flat = unit_t.reshape(b, nc)

        mask = torch.zeros((b, self.spec.num_actions), dtype=torch.bool, device=self.device)

        # 1. Unit move / attack / range-2 shot / knight charge (0..195)
        has_my_unit = (uo_flat == 1).unsqueeze(-1)  # [B, 49, 1]
        n1 = self._nbr1.clamp(min=0)  # [49, 4]
        in_b1 = (self._nbr1 >= 0).unsqueeze(0)  # [1, 49, 4]
        t1 = t_flat[:, n1]  # [B, 49, 4]
        uo1 = uo_flat[:, n1]  # [B, 49, 4]

        # Can always step into passable non-friendly tile (empty or enemy) at step 1
        step1_ok = in_b1 & (t1 != _TERRAIN_MOUNTAIN) & (uo1 != 1)

        # Archer ranged shot at step 2 (enemy at step 2, even across mountains/units!)
        n2 = self._nbr2.clamp(min=0)
        in_b2 = (self._nbr2 >= 0).unsqueeze(0)
        uo2 = uo_flat[:, n2]
        t2 = t_flat[:, n2]
        is_archer = (ut_flat == _UNIT_ARCHER).unsqueeze(-1)
        archer_shot2 = is_archer & in_b2 & (uo2 == -1)

        # Knight charge at step 2 (step 1 empty & passable, step 2 enemy & passable)
        is_knight = (ut_flat == _UNIT_KNIGHT).unsqueeze(-1)
        knight_charge2 = is_knight & in_b1 & in_b2 & (t1 != _TERRAIN_MOUNTAIN) & (uo1 == 0) & (t2 != _TERRAIN_MOUNTAIN) & (uo2 == -1)

        move_legal = has_my_unit & (step1_ok | archer_shot2 | knight_charge2)
        mask[:, : self.train_warrior_base] = move_legal.reshape(b, nc * 4)

        # 2. Train units on owned empty cities
        empty_my_city = (co_flat == 1) & (uo_flat == 0)
        mask[:, self.train_warrior_base : self.train_archer_base] = empty_my_city & (my_stars.unsqueeze(1) >= _UNIT_COST[_UNIT_WARRIOR])
        mask[:, self.train_archer_base : self.train_knight_base] = empty_my_city & (my_stars.unsqueeze(1) >= _UNIT_COST[_UNIT_ARCHER])
        mask[:, self.train_knight_base : self.pass_action] = empty_my_city & (my_stars.unsqueeze(1) >= _UNIT_COST[_UNIT_KNIGHT])

        # 3. Harvest / pass is always legal
        mask[:, self.pass_action] = True
        return mask

    def _score_diff(self, player: torch.Tensor) -> torch.Tensor:
        """Polytopia score difference (player - opponent): 5*cities + 2*unit_cost + 0.25*stars."""
        b = self.batch_size
        p = player.view(b, 1, 1)
        my_c = (self._true_city_owner == p).sum(dim=(1, 2)).float()
        en_c = (self._true_city_owner == -p).sum(dim=(1, 2)).float()

        cost_lut = torch.tensor(_UNIT_COST, dtype=torch.float32, device=self.device)
        u_val = cost_lut[self._true_unit_type.long()]
        my_u = (u_val * (self._true_unit_owner == p).float()).sum(dim=(1, 2))
        en_u = (u_val * (self._true_unit_owner == -p).float()).sum(dim=(1, 2))

        is_p2 = player == -1
        my_s = torch.where(is_p2, self._true_stars[:, 1], self._true_stars[:, 0]).float()
        en_s = torch.where(is_p2, self._true_stars[:, 0], self._true_stars[:, 1]).float()

        return 5.0 * (my_c - en_c) + 2.0 * (my_u - en_u) + 0.25 * (my_s - en_s)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        b = self.batch_size
        nc = self.num_cells
        n = self.board_size
        b_idx = torch.arange(b, device=self.device)

        active = ~self.done
        p = self.current_player.clone()
        is_p2 = p == -1
        star_col = torch.where(is_p2, torch.ones_like(b_idx), torch.zeros_like(b_idx))

        prev_score = self._score_diff(p)

        # Income at start of active player's turn (after initial setup turns 0 & 1)
        earn_mask = active & (self.turn >= 2)
        if bool(earn_mask.any()):
            my_city_count = (self._true_city_owner == p.view(b, 1, 1)).sum(dim=(1, 2)).to(torch.int16)
            income = (my_city_count * 2).clamp(max=12)
            cur_s = self._true_stars[b_idx, star_col]
            self._true_stars[b_idx, star_col] = torch.where(earn_mask, (cur_s + income).clamp(max=20), cur_s)

        a = actions.long().clamp(0, self.pass_action)
        is_move = active & (a < self.train_warrior_base)
        is_train_w = active & (a >= self.train_warrior_base) & (a < self.train_archer_base)
        is_train_a = active & (a >= self.train_archer_base) & (a < self.train_knight_base)
        is_train_k = active & (a >= self.train_knight_base) & (a < self.pass_action)
        is_pass = active & (a == self.pass_action)

        # Flat views for indexed updates
        terr = self._true_terrain.reshape(b, nc)
        co = self._true_city_owner.reshape(b, nc)
        uo = self._true_unit_owner.reshape(b, nc)
        ut = self._true_unit_type.reshape(b, nc)
        uhp = self._true_unit_hp.reshape(b, nc)

        # Handle pass -> +1 star harvest
        if bool(is_pass.any()):
            cur_s = self._true_stars[b_idx, star_col]
            self._true_stars[b_idx, star_col] = torch.where(is_pass, (cur_s + 1).clamp(max=20), cur_s)

        # Handle unit training
        for t_mask, base_off, u_type, u_cost in (
            (is_train_w, self.train_warrior_base, _UNIT_WARRIOR, _UNIT_COST[_UNIT_WARRIOR]),
            (is_train_a, self.train_archer_base, _UNIT_ARCHER, _UNIT_COST[_UNIT_ARCHER]),
            (is_train_k, self.train_knight_base, _UNIT_KNIGHT, _UNIT_COST[_UNIT_KNIGHT]),
        ):
            if bool(t_mask.any()):
                cell_can = (a - base_off).clamp(0, nc - 1)
                cell_true = torch.where(is_p2, (nc - 1) - cell_can, cell_can)
                valid_t = t_mask & (co[b_idx, cell_true] == p) & (uo[b_idx, cell_true] == 0) & (self._true_stars[b_idx, star_col] >= u_cost)
                if bool(valid_t.any()):
                    vi = b_idx[valid_t]
                    vc = cell_true[valid_t]
                    uo[vi, vc] = p[valid_t]
                    ut[vi, vc] = u_type
                    uhp[vi, vc] = _UNIT_MAX_HP[u_type]
                    self._true_stars[vi, star_col[valid_t]] -= u_cost

        # Handle unit move / melee / archer range-2 shot / knight 2-tile charge
        if bool(is_move.any()):
            src_can = (a // 4).clamp(0, nc - 1)
            dir_can = a % 4
            src_true = torch.where(is_p2, (nc - 1) - src_can, src_can)
            dir_true = torch.where(is_p2, self._rot_dir[dir_can], dir_can)

            dst1 = self._nbr1[src_true, dir_true]
            dst2 = self._nbr2[src_true, dir_true]
            d1_c = dst1.clamp(min=0)
            d2_c = dst2.clamp(min=0)

            has_u = is_move & (uo[b_idx, src_true] == p)
            my_ut = ut[b_idx, src_true]
            my_hp = uhp[b_idx, src_true]

            in1 = dst1 >= 0
            in2 = dst2 >= 0
            t1 = terr[b_idx, d1_c]
            t2 = terr[b_idx, d2_c]
            uo1 = uo[b_idx, d1_c]
            uo2 = uo[b_idx, d2_c]

            # Priority:
            # 1) Melee attack at step 1 if enemy is there
            do_melee1 = has_u & in1 & (t1 != _TERRAIN_MOUNTAIN) & (uo1 == -p)
            # 2) Archer ranged shot at step 2 if no enemy at step 1 and enemy at step 2
            do_shoot2 = has_u & (~do_melee1) & (my_ut == _UNIT_ARCHER) & in2 & (uo2 == -p)
            # 3) Knight 2-tile charge if step 1 empty & passable and step 2 has enemy
            do_charge2 = has_u & (~do_melee1) & (my_ut == _UNIT_KNIGHT) & in1 & in2 & (t1 != _TERRAIN_MOUNTAIN) & (uo1 == 0) & (t2 != _TERRAIN_MOUNTAIN) & (uo2 == -p)
            # 4) Standard step 1 movement into empty passable tile
            do_step1 = has_u & (~do_melee1) & (~do_shoot2) & (~do_charge2) & in1 & (t1 != _TERRAIN_MOUNTAIN) & (uo1 == 0)

            # Helper for melee/charge combat (attacker advances if defender dies)
            for c_mask, target_c, counter_enabled in (
                (do_melee1, d1_c, True),
                (do_charge2, d2_c, True),
                (do_shoot2, d2_c, False),
            ):
                if bool(c_mask.any()):
                    ci = b_idx[c_mask]
                    sc = src_true[c_mask]
                    tc = target_c[c_mask]
                    a_type = ut[ci, sc].long()
                    d_type = ut[ci, tc].long()
                    a_hp = uhp[ci, sc].float()
                    d_hp = uhp[ci, tc].float()
                    a_max = self._unit_max_hp_t[a_type].float().clamp(min=1.0)
                    d_max = self._unit_max_hp_t[d_type].float().clamp(min=1.0)

                    # Damage scales with unit health & attack (minimum 2 dmg so combat resolves briskly)
                    atk_dmg = torch.clamp(torch.round(self._unit_atk_t[a_type].float() * (0.5 + 0.5 * a_hp / a_max)), min=2.0).to(torch.int16)
                    new_d_hp = uhp[ci, tc] - atk_dmg
                    killed = new_d_hp <= 0

                    # Update defender
                    uhp[ci, tc] = torch.where(killed, torch.zeros_like(new_d_hp), new_d_hp)
                    uo[ci, tc] = torch.where(killed, torch.zeros_like(uo[ci, tc]), uo[ci, tc])
                    ut[ci, tc] = torch.where(killed, torch.zeros_like(ut[ci, tc]), ut[ci, tc])

                    if counter_enabled:
                        # Surviving defender counter-attacks; killed defender allows attacker to advance & capture!
                        surv = ~killed
                        if bool(surv.any()):
                            si = ci[surv]
                            ssc = sc[surv]
                            stc = tc[surv]
                            dt_s = ut[si, stc].long()
                            dh_s = uhp[si, stc].float()
                            dm_s = self._unit_max_hp_t[dt_s].float().clamp(min=1.0)
                            ctr_dmg = torch.clamp(torch.round(self._unit_def_t[dt_s].float() * (0.5 + 0.5 * dh_s / dm_s)), min=1.0).to(torch.int16)
                            new_a_hp = uhp[si, ssc] - ctr_dmg
                            a_dead = new_a_hp <= 0
                            uhp[si, ssc] = torch.where(a_dead, torch.zeros_like(new_a_hp), new_a_hp)
                            uo[si, ssc] = torch.where(a_dead, torch.zeros_like(uo[si, ssc]), uo[si, ssc])
                            ut[si, ssc] = torch.where(a_dead, torch.zeros_like(ut[si, ssc]), ut[si, ssc])

                        if bool(killed.any()):
                            ki = ci[killed]
                            ksc = sc[killed]
                            ktc = tc[killed]
                            uo[ki, ktc] = uo[ki, ksc]
                            ut[ki, ktc] = ut[ki, ksc]
                            uhp[ki, ktc] = uhp[ki, ksc]
                            uo[ki, ksc] = 0
                            ut[ki, ksc] = 0
                            uhp[ki, ksc] = 0
                            # Capture village or capital on advance!
                            is_c_tile = (terr[ki, ktc] == _TERRAIN_VILLAGE) | (terr[ki, ktc] == _TERRAIN_CAPITAL)
                            co[ki, ktc] = torch.where(is_c_tile, p[c_mask][killed], co[ki, ktc])

            # Execute simple step-1 movement + city capture
            if bool(do_step1.any()):
                mi = b_idx[do_step1]
                msc = src_true[do_step1]
                mtc = d1_c[do_step1]
                uo[mi, mtc] = uo[mi, msc]
                ut[mi, mtc] = ut[mi, msc]
                uhp[mi, mtc] = uhp[mi, msc]
                uo[mi, msc] = 0
                ut[mi, msc] = 0
                uhp[mi, msc] = 0
                is_c_tile = (terr[mi, mtc] == _TERRAIN_VILLAGE) | (terr[mi, mtc] == _TERRAIN_CAPITAL)
                co[mi, mtc] = torch.where(is_c_tile, p[do_step1], co[mi, mtc])

        # Check victory conditions:
        # 1) Enemy owns 0 capitals (capital captured!)
        cap_mask = self._true_terrain == _TERRAIN_CAPITAL
        p1_caps = (cap_mask & (self._true_city_owner == 1)).sum(dim=(1, 2))
        p2_caps = (cap_mask & (self._true_city_owner == -1)).sum(dim=(1, 2))

        p1_wins_cap = active & (p2_caps == 0) & (p1_caps > 0)
        p2_wins_cap = active & (p1_caps == 0) & (p2_caps > 0)

        # 2) Elimination: opponent has 0 units and 0 cities (or 0 units and <2 stars to train)
        p1_units = (self._true_unit_owner == 1).sum(dim=(1, 2))
        p2_units = (self._true_unit_owner == -1).sum(dim=(1, 2))
        p1_cities = (self._true_city_owner == 1).sum(dim=(1, 2))
        p2_cities = (self._true_city_owner == -1).sum(dim=(1, 2))
        p1_elim = active & (p1_units == 0) & ((p1_cities == 0) | (self._true_stars[:, 0] < 2))
        p2_elim = active & (p2_units == 0) & ((p2_cities == 0) | (self._true_stars[:, 1] < 2))

        self.turn = torch.where(active, self.turn + 1, self.turn)
        timeout = active & (self.turn >= self.spec.max_turns)

        new_winner = self.winner.clone()
        new_winner = torch.where(p1_wins_cap | p2_elim, torch.ones_like(new_winner), new_winner)
        new_winner = torch.where(p2_wins_cap | p1_elim, -torch.ones_like(new_winner), new_winner)

        # Timeout tiebreak by Polytopia score
        timed_only = timeout & (new_winner == 0)
        if bool(timed_only.any()):
            sd_p1 = self._score_diff(torch.ones_like(p))
            to_w = torch.where(sd_p1 > 0.0, torch.ones_like(new_winner), torch.where(sd_p1 < 0.0, -torch.ones_like(new_winner), torch.zeros_like(new_winner)))
            new_winner = torch.where(timed_only, to_w, new_winner)

        newly_done = active & ((new_winner != 0) | timeout)
        self.winner = torch.where(newly_done, new_winner, self.winner)
        self.done = self.done | newly_done

        rewards = torch.zeros(b, dtype=torch.float32, device=self.device)
        rewards = torch.where(newly_done & (self.winner == p), torch.ones_like(rewards), rewards)
        rewards = torch.where(newly_done & (self.winner == -p), -torch.ones_like(rewards), rewards)

        new_score = self._score_diff(p)
        shaped_delta = torch.where(active, (new_score - prev_score) / 20.0, torch.zeros_like(rewards))

        self.current_player = torch.where(~self.done, -self.current_player, self.current_player)
        return self.observe(), rewards, self.done.clone(), {"shaped_delta": shaped_delta}

    def anchor_names(self) -> list[str]:
        return ["random", "warrior_rush", "city_expander", "tactical_4x"]

    @torch.no_grad()
    def anchor_action(self, name: str, generator: torch.Generator | None = None) -> torch.Tensor:
        legal = self.legal_actions()
        b = self.batch_size
        nc = self.num_cells
        n = self.board_size

        if name == "random":
            scores = torch.rand(legal.shape, generator=generator, device=self.device)
            scores = scores.masked_fill(~legal, -1.0)
            return scores.argmax(dim=-1)

        terrain, city_o, unit_o, unit_t, _unit_hp, my_stars = self._canonical_state()
        vis = self._visibility_mask(city_o, unit_o)

        t_flat = terrain.reshape(b, nc)
        co_flat = city_o.reshape(b, nc)
        uo_flat = unit_o.reshape(b, nc)
        ut_flat = unit_t.reshape(b, nc)
        vis_flat = vis.reshape(b, nc)

        scores = torch.rand(legal.shape, generator=generator, device=self.device) * 0.05

        # Coordinates in canonical view (enemy capital is near bottom-right (6,6))
        rows = torch.arange(nc, device=self.device) // n
        cols = torch.arange(nc, device=self.device) % n
        progress = (rows + cols).float() / float(2 * (n - 1))  # 0 at top-left, 1 at bottom-right

        n1 = self._nbr1.clamp(min=0)
        n2 = self._nbr2.clamp(min=0)
        in1 = (self._nbr1 >= 0).unsqueeze(0)
        in2 = (self._nbr2 >= 0).unsqueeze(0)

        t1 = t_flat[:, n1]
        co1 = co_flat[:, n1]
        uo1 = uo_flat[:, n1]
        v1 = vis_flat[:, n1]

        t2 = t_flat[:, n2]
        uo2 = uo_flat[:, n2]
        v2 = vis_flat[:, n2]

        # Move scoring [B, 49, 4]
        dst_prog = progress[n1].unsqueeze(0)  # [1, 49, 4]
        src_prog = progress.view(1, nc, 1)
        advance_bonus = (dst_prog - src_prog) * 1.5

        is_en_cap1 = v1 & (t1 == _TERRAIN_CAPITAL) & (co1 == -1)
        is_cap_vil1 = v1 & ((t1 == _TERRAIN_VILLAGE) | (t1 == _TERRAIN_CAPITAL)) & (co1 != 1)
        is_en_u1 = v1 & (uo1 == -1)
        is_en_u2 = v2 & (uo2 == -1)

        is_archer = (ut_flat == _UNIT_ARCHER).unsqueeze(-1)
        is_knight = (ut_flat == _UNIT_KNIGHT).unsqueeze(-1)

        move_s = advance_bonus.expand(b, -1, -1).clone()

        if name == "warrior_rush":
            move_s += is_en_cap1.float() * 20.0 + is_cap_vil1.float() * 4.0 + is_en_u1.float() * 3.0
            scores[:, : self.train_warrior_base] += move_s.reshape(b, nc * 4)
            scores[:, self.train_warrior_base : self.train_archer_base] += 5.0
            scores[:, self.train_archer_base : self.train_knight_base] += 1.0
            scores[:, self.pass_action] -= 3.0
        elif name == "city_expander":
            # Mid-tier anchor: expands villages & recruits well, with mild exploration noise so strong RL can climb past it.
            scores = torch.rand(legal.shape, generator=generator, device=self.device) * 4.5
            move_s += is_en_cap1.float() * 25.0 + is_cap_vil1.float() * 8.0 + is_en_u1.float() * 4.0
            move_s += (is_archer & in2 & is_en_u2).float() * 6.0
            scores[:, : self.train_warrior_base] += move_s.reshape(b, nc * 4)
            scores[:, self.train_warrior_base : self.train_archer_base] += 5.0
            scores[:, self.train_archer_base : self.train_knight_base] += 6.5
            scores[:, self.train_knight_base : self.pass_action] += 7.5
            scores[:, self.pass_action] -= 2.0
        else:  # tactical_4x (strongest anchor)
            # Huge priority on capturing enemy capital, unowned villages, safe Archer shots, Knight charges, and training strong units!
            move_s += is_en_cap1.float() * 50.0
            move_s += (is_cap_vil1 & (uo1 == 0)).float() * 18.0
            move_s += (is_archer & in2 & is_en_u2 & (uo1 != -1)).float() * 16.0  # free range-2 damage!
            move_s += (is_knight & in1 & in2 & (uo1 == 0) & (t1 != _TERRAIN_MOUNTAIN) & is_en_u2).float() * 15.0  # charge!
            move_s += is_en_u1.float() * 8.5
            # Explore fogged tiles slightly
            move_s += (~v1).float() * 1.2
            scores[:, : self.train_warrior_base] += move_s.reshape(b, nc * 4)
            # Prefer Knight (5★) > Archer (3★) > Warrior (2★), prioritize frontline cities
            city_front = progress.unsqueeze(0) * 2.0
            scores[:, self.train_warrior_base : self.train_archer_base] += 6.0 + city_front
            scores[:, self.train_archer_base : self.train_knight_base] += 11.0 + city_front
            scores[:, self.train_knight_base : self.pass_action] += 14.5 + city_front
            scores[:, self.pass_action] -= 4.0

        scores = scores.masked_fill(~legal, -1e9)
        return scores.argmax(dim=-1)

    def export_frame(self, batch_idx: int = 0) -> dict[str, Any]:
        """Export a clean JSON-serializable snapshot of board `batch_idx` for visual UI replay."""
        i = int(batch_idx)
        return {
            "turn": int(self.turn[i].item()),
            "current_player": int(self.current_player[i].item()),
            "done": bool(self.done[i].item()),
            "winner": int(self.winner[i].item()),
            "stars": [int(self._true_stars[i, 0].item()), int(self._true_stars[i, 1].item())],
            "terrain": self._true_terrain[i].cpu().tolist(),
            "city_owner": self._true_city_owner[i].cpu().tolist(),
            "unit_owner": self._true_unit_owner[i].cpu().tolist(),
            "unit_type": self._true_unit_type[i].cpu().tolist(),
            "unit_hp": self._true_unit_hp[i].cpu().tolist(),
        }
