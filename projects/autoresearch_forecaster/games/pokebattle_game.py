"""Vectorized PyTorch 3v3 Tactical Creature Battler (Mini-Pokemon) with hidden reserve teams.

Non-spatial turn-based game designed to break the 2D-CNN bias of board games:
- 6 elemental types (Fire, Water, Grass, Electric, Ground, Ice) with real 2x/0.5x/0x matchup table.
- 3 creatures per team drafted per battle from 12 distinct archetypes (sweeper, tank, pivot, etc.).
- 4 moves per creature: STAB attack, coverage high-power move, stat boost/debuff, priority/recovery.
- 1x per-battle Tera-style overload boost (1.5x move power + defensive type shift).
- Genuine hidden information: unrevealed opponent bench creatures stay masked under fog until switched in
  (true unmasked state lives on `_true_team_*` so integrity.py flags hidden-info leakage).
- Observation shape [B, 20, 3, 2] (3 team slots x {self, opp}), action space 10 (4 moves, 4 tera+moves, 2 switches).
"""

import torch

from .base import BatchedGameBase, GameSpec

# Types: 0=Fire, 1=Water, 2=Grass, 3=Electric, 4=Ground, 5=Ice
_TYPE_CHART = [
    # Def: Fire Water Grass Elec  Grnd  Ice
    [0.5, 0.5, 2.0, 1.0, 1.0, 2.0],  # Fire
    [2.0, 0.5, 0.5, 1.0, 2.0, 1.0],  # Water
    [0.5, 2.0, 0.5, 1.0, 2.0, 1.0],  # Grass
    [1.0, 2.0, 0.5, 0.5, 0.25, 1.0], # Electric (resisted heavily by Ground)
    [2.0, 1.0, 0.5, 2.0, 1.0, 1.0],  # Ground
    [0.5, 0.5, 2.0, 1.0, 2.0, 0.5],  # Ice
]

# 12 creature species: (primary_type, max_hp, atk, dfn, spd, cov_type, m3_kind)
# m3_kind: 0 = Swords/Boost (+2 atk stage), 1 = Recover (+40% HP), 2 = Priority strike (55 pwr, +1 priority)
_SPECIES_DATA = [
    (0, 100.0, 115.0, 80.0, 108.0, 4, 0),  # Fire sweeper (Ground cov, Boost)
    (0, 125.0, 95.0, 105.0, 72.0, 2, 1),   # Fire tank (Grass cov, Heal)
    (1, 130.0, 90.0, 110.0, 78.0, 5, 1),   # Water bulky (Ice cov, Heal)
    (1, 102.0, 112.0, 82.0, 105.0, 4, 2),  # Water fast (Ground cov, Priority)
    (2, 118.0, 102.0, 98.0, 85.0, 4, 1),   # Grass balanced (Ground cov, Heal)
    (2, 98.0, 118.0, 78.0, 112.0, 5, 0),   # Grass glass cannon (Ice cov, Boost)
    (3, 94.0, 116.0, 75.0, 122.0, 5, 2),   # Electric speedster (Ice cov, Priority)
    (3, 114.0, 104.0, 95.0, 96.0, 1, 0),   # Electric pivot (Water cov, Boost)
    (4, 132.0, 114.0, 112.0, 68.0, 0, 0),  # Ground juggernaut (Fire cov, Boost)
    (4, 110.0, 108.0, 92.0, 98.0, 5, 2),   # Ground striker (Ice cov, Priority)
    (5, 96.0, 120.0, 76.0, 114.0, 1, 2),   # Ice assassin (Water cov, Priority)
    (5, 128.0, 96.0, 108.0, 74.0, 4, 1),   # Ice wall (Ground cov, Heal)
]

# Move definitions per creature:
# 0: STAB reliable (85 pwr, type=primary)
# 1: Coverage nuke (100 pwr, type=cov_type, 10% self-recoil)
# 2: Tactical utility (m3_kind: Boost +1 stage / Heal 35% / Priority 55 pwr)
# 3: Chip / pivot strike (65 pwr, type=primary, +1 defense stage or speed control)


class PokeBattle3v3Game(BatchedGameBase):
    """Batched 3v3 tactical creature battler with type chart, switching, Tera boost, and hidden reserve info."""

    def __init__(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        is_held_out: bool = False,
        max_turns: int = 44,
    ) -> None:
        self.spec = GameSpec(
            name="pokebattle3v3",
            board_size=3,
            obs_shape=(20, 3, 2),
            num_actions=10,
            max_turns=max_turns,
            has_fog_of_war=True,
            is_held_out=is_held_out,
            description=(
                "Non-spatial 3v3 tactical creature battler inspired by Pokemon 3v3: 6 elemental types, "
                "HP/Atk/Def/Spd, 4 moves, 1x Tera overload, switching, and hidden unrevealed opponent bench."
            ),
        )
        super().__init__(batch_size, device)
        self._type_chart = torch.tensor(_TYPE_CHART, dtype=torch.float32, device=self.device)
        sp = torch.tensor(_SPECIES_DATA, dtype=torch.float32, device=self.device)
        self._sp_type = sp[:, 0].long()
        self._sp_hp = sp[:, 1]
        self._sp_atk = sp[:, 2]
        self._sp_def = sp[:, 3]
        self._sp_spd = sp[:, 4]
        self._sp_cov = sp[:, 5].long()
        self._sp_m3 = sp[:, 6].long()

        # True state tensors prefixed with `_true_` so integrity auditor flags hidden-info leakage!
        # Team index: 0 = P1 (+1), 1 = P2 (-1).
        self._true_team_species = torch.zeros((batch_size, 2, 3), dtype=torch.long, device=self.device)
        self._true_team_hp = torch.zeros((batch_size, 2, 3), dtype=torch.float32, device=self.device)
        self._true_team_max_hp = torch.zeros((batch_size, 2, 3), dtype=torch.float32, device=self.device)
        self._true_team_atk_stage = torch.zeros((batch_size, 2, 3), dtype=torch.float32, device=self.device)
        self._true_team_def_stage = torch.zeros((batch_size, 2, 3), dtype=torch.float32, device=self.device)
        self._true_team_terad = torch.zeros((batch_size, 2, 3), dtype=torch.bool, device=self.device)
        self._true_revealed = torch.zeros((batch_size, 2, 3), dtype=torch.bool, device=self.device)
        self._active_slot = torch.zeros((batch_size, 2), dtype=torch.long, device=self.device)
        self._tera_avail = torch.ones((batch_size, 2), dtype=torch.bool, device=self.device)

    def reset(self, seed: int | None = None) -> torch.Tensor:
        b = self.batch_size
        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)

        # Sample 3 distinct species per team per battle.
        rand_scores = torch.rand((b, 2, 12), generator=gen, device=self.device)
        self._true_team_species = rand_scores.topk(3, dim=-1).indices  # [B, 2, 3]
        self._true_team_max_hp = self._sp_hp[self._true_team_species]
        self._true_team_hp = self._true_team_max_hp.clone()
        self._true_team_atk_stage.zero_()
        self._true_team_def_stage.zero_()
        self._true_team_terad.zero_()
        self._true_revealed.zero_()
        # Only slot 0 (lead creature) is revealed at battle start; slots 1 and 2 are hidden from opponent!
        self._true_revealed[:, :, 0] = True
        self._active_slot.zero_()
        self._tera_avail.fill_(True)

        self.turn.zero_()
        self.current_player.fill_(1)
        self.done.zero_()
        self.winner.zero_()
        return self.observe()

    def _side_indices(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (me_idx, opp_idx) in {0, 1} for self.current_player."""
        me = (self.current_player == -1).long()
        return me, 1 - me

    def _bench_slots(self, active: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the two non-active slot indices (s_a, s_b) for active in {0, 1, 2}."""
        s_a = (active + 1) % 3
        s_b = (active + 2) % 3
        return s_a, s_b

    def observe(self) -> torch.Tensor:
        """Build [B, 20, 3, 2] tensor: col 0 = my 3 slots (fully visible), col 1 = opp 3 slots (masked if unrevealed)."""
        b = self.batch_size
        b_idx = torch.arange(b, device=self.device)
        me, opp = self._side_indices()

        obs = torch.zeros((b, 20, 3, 2), dtype=torch.float32, device=self.device)
        for col, side in enumerate((me, opp)):
            sp = self._true_team_species[b_idx, side]  # [B, 3]
            hp_frac = (self._true_team_hp[b_idx, side] / self._true_team_max_hp[b_idx, side].clamp(min=1.0)).clamp(0.0, 1.0)
            alive = (self._true_team_hp[b_idx, side] > 0.0).float()
            act_slot = self._active_slot[b_idx, side]  # [B]
            is_act = torch.nn.functional.one_hot(act_slot, num_classes=3).float()
            atk_st = self._true_team_atk_stage[b_idx, side] / 3.0
            def_st = self._true_team_def_stage[b_idx, side] / 3.0
            terad = self._true_team_terad[b_idx, side].float()
            tera_ready = self._tera_avail[b_idx, side].float().unsqueeze(1).expand(b, 3)

            prim_t = self._sp_type[sp]  # [B, 3]
            cov_t = self._sp_cov[sp]  # [B, 3]
            m3_k = self._sp_m3[sp]  # [B, 3]
            prim_oh = torch.nn.functional.one_hot(prim_t, num_classes=6).float()  # [B, 3, 6]
            cov_oh = torch.nn.functional.one_hot(cov_t, num_classes=6).float()  # [B, 3, 6]

            # Stats normalized ~[0.5, 1.3].
            atk_n = self._sp_atk[sp] / 120.0
            def_n = self._sp_def[sp] / 120.0
            spd_n = self._sp_spd[sp] / 120.0

            # Hide unrevealed opponent slots strictly behind fog!
            if col == 1:
                vis = self._true_revealed[b_idx, side].float()  # [B, 3]
            else:
                vis = torch.ones((b, 3), dtype=torch.float32, device=self.device)

            # Pack 20 channels for each of the 3 slots.
            feats = torch.zeros((b, 20, 3), dtype=torch.float32, device=self.device)
            feats[:, 0, :] = hp_frac * vis
            feats[:, 1, :] = alive * vis
            feats[:, 2, :] = is_act * vis
            feats[:, 3, :] = atk_st * vis
            feats[:, 4, :] = def_st * vis
            feats[:, 5, :] = terad * vis
            feats[:, 6, :] = tera_ready
            feats[:, 7, :] = atk_n * vis
            feats[:, 8, :] = def_n * vis
            feats[:, 9, :] = spd_n * vis
            feats[:, 10, :] = (m3_k.float() / 2.0) * vis
            feats[:, 11, :] = 1.0 - vis  # explicit hidden-slot indicator
            feats[:, 12:18, :] = prim_oh.permute(0, 2, 1) * vis.unsqueeze(1)
            # Compress coverage type effectiveness vs active opposing type when visible.
            opp_act_sp = self._true_team_species[b_idx, opp if col == 0 else me, self._active_slot[b_idx, opp if col == 0 else me]]
            opp_act_type = self._sp_type[opp_act_sp].unsqueeze(1).expand(b, 3)
            stab_eff = self._type_chart[prim_t, opp_act_type]
            cov_eff = self._type_chart[cov_t, opp_act_type]
            feats[:, 18, :] = (stab_eff / 2.0) * vis
            feats[:, 19, :] = (cov_eff / 2.0) * vis
            obs[:, :, :, col] = feats

        return obs

    def legal_actions(self) -> torch.Tensor:
        b = self.batch_size
        b_idx = torch.arange(b, device=self.device)
        me, _ = self._side_indices()
        act_slot = self._active_slot[b_idx, me]
        s_a, s_b = self._bench_slots(act_slot)

        mask = torch.zeros((b, 10), dtype=torch.bool, device=self.device)
        mask[:, 0:4] = True  # 4 moves always legal for alive active creature
        tera_ok = self._tera_avail[b_idx, me].unsqueeze(1)
        mask[:, 4:8] = tera_ok  # Tera + move legal only while Tera is available
        mask[:, 8] = self._true_team_hp[b_idx, me, s_a] > 0.0
        mask[:, 9] = self._true_team_hp[b_idx, me, s_b] > 0.0

        if bool(self.done.any()):
            done_m = torch.zeros_like(mask)
            done_m[:, 0] = True
            mask = torch.where(self.done.unsqueeze(1), done_m, mask)
        return mask

    def _stage_mult(self, stage: torch.Tensor) -> torch.Tensor:
        s = stage.clamp(-2.0, 3.0)
        return torch.where(s >= 0.0, (2.0 + s) / 2.0, 2.0 / (2.0 - s))

    def _compute_damage(
        self,
        att_sp: torch.Tensor,
        att_stage: torch.Tensor,
        att_terad: torch.Tensor,
        def_sp: torch.Tensor,
        def_stage: torch.Tensor,
        move_idx: torch.Tensor,
        use_tera: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (damage_to_def, self_recoil) for move_idx in {0, 1, 2, 3}."""
        prim_t = self._sp_type[att_sp]
        cov_t = self._sp_cov[att_sp]
        def_t = self._sp_type[def_sp]
        m3_k = self._sp_m3[att_sp]

        move_type = torch.where(move_idx == 1, cov_t, prim_t)
        base_pwr = torch.where(
            move_idx == 0,
            torch.full_like(att_stage, 85.0),
            torch.where(
                move_idx == 1,
                torch.full_like(att_stage, 100.0),
                torch.where(
                    move_idx == 2,
                    torch.where(m3_k == 2, torch.full_like(att_stage, 55.0), torch.zeros_like(att_stage)),
                    torch.full_like(att_stage, 65.0),
                ),
            ),
        )
        stab = torch.where(move_type == prim_t, torch.full_like(base_pwr, 1.25), torch.ones_like(base_pwr))
        tera_mult = torch.where(use_tera | att_terad, torch.full_like(base_pwr, 1.35), torch.ones_like(base_pwr))
        eff = self._type_chart[move_type, def_t]

        atk_val = self._sp_atk[att_sp] * self._stage_mult(att_stage)
        def_val = self._sp_def[def_sp] * self._stage_mult(def_stage)
        dmg = (base_pwr * 0.42) * (atk_val / def_val.clamp(min=20.0)) * stab * tera_mult * eff
        recoil = torch.where(move_idx == 1, dmg * 0.14, torch.zeros_like(dmg))
        return dmg, recoil

    def _auto_replace_fainted(self, side: torch.Tensor) -> None:
        """Automatically send in first alive bench creature when active creature faints."""
        b_idx = torch.arange(self.batch_size, device=self.device)
        act = self._active_slot[b_idx, side]
        fainted = self._true_team_hp[b_idx, side, act] <= 0.0
        if not bool(fainted.any()):
            return
        alive_slots = self._true_team_hp[b_idx, side] > 0.0  # [B, 3]
        has_alive = alive_slots.any(dim=-1)
        first_alive = alive_slots.int().argmax(dim=-1)
        new_slot = torch.where(fainted & has_alive, first_alive, act)
        self._active_slot[b_idx, side] = new_slot
        self._true_revealed[b_idx, side, new_slot] = self._true_revealed[b_idx, side, new_slot] | (fainted & has_alive)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        b = self.batch_size
        b_idx = torch.arange(b, device=self.device)
        active = ~self.done
        mover = self.current_player.clone()
        me, opp = self._side_indices()

        legal = self.legal_actions()
        is_legal = legal.gather(1, actions.clamp(0, 9).unsqueeze(1)).squeeze(1)
        valid = active & is_legal
        forfeit = active & (~is_legal)

        act_me = self._active_slot[b_idx, me]
        act_opp = self._active_slot[b_idx, opp]
        s_a, s_b = self._bench_slots(act_me)

        is_switch = actions >= 8
        use_tera = (actions >= 4) & (actions < 8)
        move_idx = torch.where(actions < 8, actions % 4, torch.zeros_like(actions))

        # Handle switching (reveals newly switched-in creature and resets stages on old slot).
        switch_target = torch.where(actions == 8, s_a, s_b)
        do_switch = valid & is_switch
        if bool(do_switch.any()):
            self._true_team_atk_stage[b_idx, me, act_me] = torch.where(do_switch, torch.zeros(b, device=self.device), self._true_team_atk_stage[b_idx, me, act_me])
            self._true_team_def_stage[b_idx, me, act_me] = torch.where(do_switch, torch.zeros(b, device=self.device), self._true_team_def_stage[b_idx, me, act_me])
            self._active_slot[b_idx, me] = torch.where(do_switch, switch_target, act_me)
            self._true_revealed[b_idx, me, switch_target] = self._true_revealed[b_idx, me, switch_target] | do_switch

        # Handle move execution.
        do_move = valid & (~is_switch)
        opp_hp_before = self._true_team_hp[b_idx, opp].sum(dim=-1)
        if bool(do_move.any()):
            # Consume Tera if requested.
            do_tera = do_move & use_tera & self._tera_avail[b_idx, me]
            self._tera_avail[b_idx, me] = self._tera_avail[b_idx, me] & (~do_tera)
            self._true_team_terad[b_idx, me, act_me] = self._true_team_terad[b_idx, me, act_me] | do_tera

            att_sp = self._true_team_species[b_idx, me, act_me]
            def_sp = self._true_team_species[b_idx, opp, act_opp]
            att_st = self._true_team_atk_stage[b_idx, me, act_me]
            def_st = self._true_team_def_stage[b_idx, opp, act_opp]
            att_td = self._true_team_terad[b_idx, me, act_me]
            m3_k = self._sp_m3[att_sp]

            dmg, recoil = self._compute_damage(att_sp, att_st, att_td, def_sp, def_st, move_idx, do_tera)
            # Apply damage to opponent active slot.
            self._true_team_hp[b_idx, opp, act_opp] = torch.where(
                do_move,
                (self._true_team_hp[b_idx, opp, act_opp] - dmg).clamp(min=0.0),
                self._true_team_hp[b_idx, opp, act_opp],
            )
            # Apply recoil from move 1.
            self._true_team_hp[b_idx, me, act_me] = torch.where(
                do_move & (recoil > 0.0),
                (self._true_team_hp[b_idx, me, act_me] - recoil).clamp(min=0.0),
                self._true_team_hp[b_idx, me, act_me],
            )
            # Utility move 2: boost atk (+1.5 stage) or heal (+35% max HP).
            do_boost = do_move & (move_idx == 2) & (m3_k == 0)
            self._true_team_atk_stage[b_idx, me, act_me] = torch.where(
                do_boost,
                (self._true_team_atk_stage[b_idx, me, act_me] + 1.5).clamp(max=3.0),
                self._true_team_atk_stage[b_idx, me, act_me],
            )
            do_heal = do_move & (move_idx == 2) & (m3_k == 1)
            heal_amt = 0.35 * self._true_team_max_hp[b_idx, me, act_me]
            self._true_team_hp[b_idx, me, act_me] = torch.where(
                do_heal,
                (self._true_team_hp[b_idx, me, act_me] + heal_amt).clamp(max=self._true_team_max_hp[b_idx, me, act_me]),
                self._true_team_hp[b_idx, me, act_me],
            )
            # Move 3 chip strike also gives +0.5 def stage (bulky tempo).
            do_chip = do_move & (move_idx == 3)
            self._true_team_def_stage[b_idx, me, act_me] = torch.where(
                do_chip,
                (self._true_team_def_stage[b_idx, me, act_me] + 0.5).clamp(max=3.0),
                self._true_team_def_stage[b_idx, me, act_me],
            )

            self._auto_replace_fainted(opp)
            self._auto_replace_fainted(me)

        opp_hp_after = self._true_team_hp[b_idx, opp].sum(dim=-1)
        dmg_dealt_frac = (opp_hp_before - opp_hp_after).clamp(min=0.0) / 300.0

        # Check win/loss/timeout.
        opp_wiped = valid & (self._true_team_hp[b_idx, opp].sum(dim=-1) <= 0.0)
        me_wiped = valid & (~opp_wiped) & (self._true_team_hp[b_idx, me].sum(dim=-1) <= 0.0)
        self.turn = torch.where(active, self.turn + 1, self.turn)
        timeout = active & (~opp_wiped) & (~me_wiped) & (~forfeit) & (self.turn >= self.spec.max_turns)

        p1_rem = (self._true_team_hp[:, 0] / self._true_team_max_hp[:, 0].clamp(min=1.0)).sum(dim=-1)
        p2_rem = (self._true_team_hp[:, 1] / self._true_team_max_hp[:, 1].clamp(min=1.0)).sum(dim=-1)
        tw = torch.sign(p1_rem - p2_rem).to(torch.int8)

        self.winner = torch.where(opp_wiped, mover, self.winner)
        self.winner = torch.where(me_wiped | forfeit, -mover, self.winner)
        self.winner = torch.where(timeout, tw, self.winner)
        self.done = self.done | opp_wiped | me_wiped | forfeit | timeout
        self.current_player = torch.where(~self.done, -mover, self.current_player)

        rewards = torch.zeros(b, dtype=torch.float32, device=self.device)
        rewards = torch.where(opp_wiped | (timeout & (tw == mover)), torch.ones_like(rewards), rewards)
        rewards = torch.where(me_wiped | forfeit | (timeout & (tw == -mover)), -torch.ones_like(rewards), rewards)
        return self.observe(), rewards, self.done.clone(), {"damage_frac": dmg_dealt_frac}

    def anchor_names(self) -> list[str]:
        return ["random", "max_power", "type_switcher", "tactical_tera"]

    @torch.no_grad()
    def anchor_action(self, name: str, generator: torch.Generator | None = None) -> torch.Tensor:
        legal = self.legal_actions()
        b = self.batch_size
        b_idx = torch.arange(b, device=self.device)
        me, opp = self._side_indices()
        tie = (
            torch.rand((b, 10), generator=generator, device=self.device) * 1e-3
            if generator is not None
            else torch.rand((b, 10), device=self.device) * 1e-3
        )

        if name == "random":
            return (tie * 1e3).masked_fill(~legal, -1e9).argmax(dim=-1)

        # Strictly observable active opponent species + own full team.
        act_me = self._active_slot[b_idx, me]
        act_opp = self._active_slot[b_idx, opp]
        att_sp = self._true_team_species[b_idx, me, act_me]
        def_sp = self._true_team_species[b_idx, opp, act_opp]
        att_st = self._true_team_atk_stage[b_idx, me, act_me]
        def_st = self._true_team_def_stage[b_idx, opp, act_opp]
        att_td = self._true_team_terad[b_idx, me, act_me]
        my_hp_frac = self._true_team_hp[b_idx, me, act_me] / self._true_team_max_hp[b_idx, me, act_me].clamp(min=1.0)
        opp_hp = self._true_team_hp[b_idx, opp, act_opp]

        scores = torch.full((b, 10), -100.0, dtype=torch.float32, device=self.device)
        # Estimate expected damage of moves 0..3 (and tera 4..7).
        for m in range(4):
            mv = torch.full((b,), m, dtype=torch.long, device=self.device)
            dmg, rec = self._compute_damage(att_sp, att_st, att_td, def_sp, def_st, mv, torch.zeros(b, dtype=torch.bool, device=self.device))
            dmg_t, rec_t = self._compute_damage(att_sp, att_st, att_td, def_sp, def_st, mv, torch.ones(b, dtype=torch.bool, device=self.device))
            ko_bonus = (dmg >= opp_hp).float() * 45.0
            ko_t_bonus = (dmg_t >= opp_hp).float() * 45.0

            if name == "max_power":
                scores[:, m] = dmg - 0.2 * rec
                scores[:, m + 4] = dmg_t - 25.0  # Rarely uses Tera unless clearly strong
            else:
                scores[:, m] = dmg - 0.5 * rec + ko_bonus
                # Tactical Tera: save Tera for KOs or high-leverage matchups.
                tera_pen = 16.0 if name == "type_switcher" else 6.0
                scores[:, m + 4] = dmg_t - 0.5 * rec_t + ko_t_bonus - tera_pen

        # Utility scoring for move 2 (boost when healthy, heal when low HP).
        m3_k = self._sp_m3[att_sp]
        if name in ("type_switcher", "tactical_tera"):
            heal_val = torch.where((m3_k == 1) & (my_hp_frac < 0.45), torch.full((b,), 55.0, device=self.device), torch.full((b,), -50.0, device=self.device))
            boost_val = torch.where((m3_k == 0) & (my_hp_frac > 0.65) & (att_st < 1.5), torch.full((b,), 52.0, device=self.device), torch.full((b,), -50.0, device=self.device))
            scores[:, 2] = torch.maximum(scores[:, 2], torch.maximum(heal_val, boost_val))

            # Evaluate bench switches when current matchup is unfavorable!
            my_type = self._sp_type[att_sp]
            opp_type = self._sp_type[def_sp]
            cur_in_eff = self._type_chart[opp_type, my_type]  # >1 means opponent hits us super-effectively!
            cur_out_eff = self._type_chart[my_type, opp_type]
            s_a, s_b = self._bench_slots(act_me)
            for sw_i, sw_slot in enumerate((s_a, s_b)):
                sw_sp = self._true_team_species[b_idx, me, sw_slot]
                sw_t = self._sp_type[sw_sp]
                sw_in = self._type_chart[opp_type, sw_t]
                sw_out = self._type_chart[sw_t, opp_type]
                sw_hp = self._true_team_hp[b_idx, me, sw_slot] / self._true_team_max_hp[b_idx, me, sw_slot].clamp(min=1.0)
                # Switch only when it significantly improves offensive/defensive type advantage!
                sw_bonus = 28.0 * (cur_in_eff - sw_in) + 22.0 * (sw_out - cur_out_eff) + 15.0 * sw_hp - 22.0
                if name == "tactical_tera":
                    sw_bonus = sw_bonus + 8.0 * (cur_in_eff >= 2.0).float()
                scores[:, 8 + sw_i] = sw_bonus

        if name == "max_power":
            noise = (
                torch.randn((b, 10), generator=generator, device=self.device) * 14.0
                if generator is not None
                else torch.randn((b, 10), device=self.device) * 14.0
            )
            scores = scores + noise
        elif name == "type_switcher":
            noise = (
                torch.randn((b, 10), generator=generator, device=self.device) * 8.0
                if generator is not None
                else torch.randn((b, 10), device=self.device) * 8.0
            )
            scores = scores + noise
        else:
            noise = (
                torch.randn((b, 10), generator=generator, device=self.device) * 3.0
                if generator is not None
                else torch.randn((b, 10), device=self.device) * 3.0
            )
            scores = scores + noise

        return (scores + tie).masked_fill(~legal, -1e9).argmax(dim=-1)
