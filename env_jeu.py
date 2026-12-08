"""Environnement 1v1 YBot haute vitesse : Obs 115D pré-allouée, 92 actions (+stalls), TICK_SKIP=6 & Drills.

Optimisations CPU pour approcher 25 000 - 30 000 SPS :
  - `MonObservation` remplit directement un buffer `np.empty(115, float32)` sans `np.concatenate` ni copies inutiles.
  - Symétrie stricte Bleu/Orange + 4 roues (`wheels_with_contact`), `jump_time`, `flip_time`, `flip_torque`,
    vitesse angulaire locale `[pitch, yaw, roll]`, `previous_action` (8D), distances murs/plafond et 34 pads.
  - `MonSpawn` non progressif : 65 % matchs/kickoffs/milieux 1v1 + 35 % drills mécaniques complets
    (Wall-to-Air, Ceiling Reset, Mid-Air Flip Reset, Backboard/Save) dès le step 0.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rlgym.api import AgentID, ObsBuilder, RLGym, StateMutator
from rlgym.rocket_league import common_values
from rlgym.rocket_league.action_parsers import RepeatAction
from rlgym.rocket_league.api import Car, GameState
from rlgym.rocket_league.done_conditions import (
    AnyCondition,
    GoalCondition,
    NoTouchTimeoutCondition,
    TimeoutCondition,
)
from rlgym.rocket_league.sim import RocketSimEngine
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence
from rlgym_tools.rocket_league.action_parsers.advanced_lookup_table_action import (
    AdvancedLookupTableAction,
)

import config
from adversaire_nexto import OFFSET_ACTIONS_NEXTO, TABLE_ACTIONS_NEXTO
from recompenses import GOAL_TARGET_Y, GOAL_TARGET_Z, MaRecompense

TAILLE_OBSERVATION = 115
TABLE_ACTIONS_92 = AdvancedLookupTableAction(include_stalls=True)._lookup_table.astype(np.float32)
NB_ACTIONS = int(TABLE_ACTIONS_92.shape[0])  # 92 actions (90 classiques + 2 stalls freestyle)

INV_SIDE_X = 1.0 / float(common_values.SIDE_WALL_X)
INV_BACK_Y = 1.0 / float(common_values.BACK_NET_Y)
INV_BACK_WALL_Y = 1.0 / float(common_values.BACK_WALL_Y)
INV_CEIL_Z = 1.0 / float(common_values.CEILING_Z)
INV_BALL_VEL = 1.0 / float(common_values.BALL_MAX_SPEED)
INV_CAR_VEL = 1.0 / float(common_values.CAR_MAX_SPEED)
INV_ANG_VEL = 1.0 / float(common_values.CAR_MAX_ANG_VEL)
INV_PAD = 1.0 / float(common_values.BIG_PAD_RECHARGE_SECONDS)
INV_DJ = 1.0 / float(common_values.DOUBLEJUMP_MAX_DELAY)
INV_JUMP = 1.0 / float(common_values.JUMP_MAX_TIME)
INV_FLIP = 1.0 / float(common_values.FLIP_TORQUE_TIME)


class ParseurActionsAvecMemoire(RepeatAction):
    """Parseur 92 actions (+ stalls) répétées sur `TICK_SKIP=6` avec mémoire de la dernière action."""

    def __init__(self, repeats: int = config.TICK_SKIP) -> None:
        super().__init__(AdvancedLookupTableAction(include_stalls=True), repeats=repeats)

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        super().reset(agents, initial_state, shared_info)
        shared_info["prev_actions"] = {ag: np.zeros(8, dtype=np.float32) for ag in agents}

    def parse_actions(
        self,
        actions: Dict[AgentID, Any],
        state: GameState,
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, np.ndarray]:
        prev = shared_info.setdefault("prev_actions", {})
        out: Dict[AgentID, np.ndarray] = {}
        standard_actions: Dict[AgentID, Any] = {}

        for ag, raw_act in actions.items():
            idx = int(np.asarray(raw_act).reshape(-1)[0])
            if idx >= OFFSET_ACTIONS_NEXTO:
                # Action issue directement de la table exacte 90 actions de Nexto (100..189)
                n_idx = min(len(TABLE_ACTIONS_NEXTO) - 1, max(0, idx - OFFSET_ACTIONS_NEXTO))
                ctrl = TABLE_ACTIONS_NEXTO[n_idx]
                out[ag] = np.repeat(ctrl[None, :], self.repeats, axis=0)
                prev[ag] = ctrl.copy()
            else:
                standard_actions[ag] = raw_act

        if standard_actions:
            repeated = super().parse_actions(standard_actions, state, shared_info)
            for ag, mat in repeated.items():
                out[ag] = mat
                prev[ag] = np.asarray(mat[-1], dtype=np.float32)

        return out


class MonObservation(ObsBuilder[AgentID, np.ndarray, GameState, Tuple[str, int]]):
    """Observation 115D strictement symétrique Bleu/Orange — écriture directe dans un buffer plat."""

    def get_obs_space(self, agent: AgentID) -> Tuple[str, int]:
        return "real", TAILLE_OBSERVATION

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        pass

    def build_obs(
        self,
        agents: List[AgentID],
        state: GameState,
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, np.ndarray]:
        prev_actions = shared_info.get("prev_actions", {})
        cars_items = list(state.cars.items())
        obs: Dict[AgentID, np.ndarray] = {}

        for ag in agents:
            car = state.cars[ag]
            inverted = car.team_num == common_values.ORANGE_TEAM
            ball = state.inverted_ball if inverted else state.ball
            pads = state.inverted_boost_pad_timers if inverted else state.boost_pad_timers
            phys = car.inverted_physics if inverted else car.physics

            enemy: Optional[Car] = None
            for other_id, other_car in cars_items:
                if other_id != ag:
                    enemy = other_car
                    break

            v = np.zeros(TAILLE_OBSERVATION, dtype=np.float32)

            # [0..8] Balle : pos(3), vel(3), ang_vel(3)
            bp = ball.position
            bv = ball.linear_velocity
            ba = ball.angular_velocity
            v[0], v[1], v[2] = bp[0] * INV_SIDE_X, bp[1] * INV_BACK_Y, bp[2] * INV_CEIL_Z
            v[3], v[4], v[5] = bv[0] * INV_BALL_VEL, bv[1] * INV_BALL_VEL, bv[2] * INV_BALL_VEL
            v[6], v[7], v[8] = ba[0] * INV_ANG_VEL, ba[1] * INV_ANG_VEL, ba[2] * INV_ANG_VEL

            # [9..43] Ma voiture (35 floats)
            cp = phys.position
            fwd = phys.forward
            right = phys.right
            up = phys.up
            cv = phys.linear_velocity
            ca = phys.angular_velocity

            v[9], v[10], v[11] = cp[0] * INV_SIDE_X, cp[1] * INV_BACK_Y, cp[2] * INV_CEIL_Z
            v[12], v[13], v[14] = fwd[0], fwd[1], fwd[2]
            v[15], v[16], v[17] = up[0], up[1], up[2]
            v[18], v[19], v[20] = cv[0] * INV_CAR_VEL, cv[1] * INV_CAR_VEL, cv[2] * INV_CAR_VEL
            v[21], v[22], v[23] = ca[0] * INV_ANG_VEL, ca[1] * INV_ANG_VEL, ca[2] * INV_ANG_VEL

            # Vitesse angulaire locale [pitch, yaw, roll]
            v[24] = (ca[0] * right[0] + ca[1] * right[1] + ca[2] * right[2]) * INV_ANG_VEL
            v[25] = (ca[0] * up[0] + ca[1] * up[1] + ca[2] * up[2]) * INV_ANG_VEL
            v[26] = (ca[0] * fwd[0] + ca[1] * fwd[1] + ca[2] * fwd[2]) * INV_ANG_VEL

            # États voiture (8)
            v[27] = car.boost_amount * 0.01
            v[28] = 1.0 if car.on_ground else 0.0
            v[29] = 1.0 if car.has_flip else 0.0
            v[30] = 1.0 if car.has_jumped else 0.0
            v[31] = 1.0 if car.is_jumping else 0.0
            v[32] = 1.0 if car.is_flipping else 0.0
            v[33] = min(1.0, car.air_time_since_jump * INV_DJ)
            v[34] = 1.0 if car.is_demoed else 0.0

            # 4 roues individuelles (4) + timers saut/flip (2) + flip_torque (3)
            wc = car.wheels_with_contact
            v[35] = 1.0 if wc[0] else 0.0
            v[36] = 1.0 if wc[1] else 0.0
            v[37] = 1.0 if wc[2] else 0.0
            v[38] = 1.0 if wc[3] else 0.0
            v[39] = min(1.0, car.jump_time * INV_JUMP)
            v[40] = min(1.0, car.flip_time * INV_FLIP)
            ft = car.flip_torque
            if ft is not None:
                v[41], v[42], v[43] = ft[0], ft[1], ft[2]

            # [44..51] Dernière action (8)
            pa = prev_actions.get(ag)
            if pa is not None:
                v[44:52] = pa

            # [52..70] Adversaire (19)
            if enemy is not None:
                ep = enemy.inverted_physics if inverted else enemy.physics
                ecp = ep.position
                efwd = ep.forward
                eup = ep.up
                ecv = ep.linear_velocity
                eca = ep.angular_velocity
                v[52], v[53], v[54] = ecp[0] * INV_SIDE_X, ecp[1] * INV_BACK_Y, ecp[2] * INV_CEIL_Z
                v[55], v[56], v[57] = efwd[0], efwd[1], efwd[2]
                v[58], v[59], v[60] = eup[0], eup[1], eup[2]
                v[61], v[62], v[63] = ecv[0] * INV_CAR_VEL, ecv[1] * INV_CAR_VEL, ecv[2] * INV_CAR_VEL
                v[64], v[65], v[66] = eca[0] * INV_ANG_VEL, eca[1] * INV_ANG_VEL, eca[2] * INV_ANG_VEL
                v[67] = enemy.boost_amount * 0.01
                v[68] = 1.0 if enemy.on_ground else 0.0
                v[69] = 1.0 if enemy.has_flip else 0.0
                v[70] = 1.0 if enemy.is_demoed else 0.0

            # [71..80] Géométrie & surfaces (10)
            dx = float(bp[0] - cp[0])
            dy = float(bp[1] - cp[1])
            dz = float(bp[2] - cp[2])
            v[71], v[72], v[73] = dx * INV_SIDE_X, dy * INV_BACK_Y, dz * INV_CEIL_Z

            d_norm = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d_norm > 1e-6:
                ux, uy, uz = dx / d_norm, dy / d_norm, dz / d_norm
                v[74] = ux * fwd[0] + uy * fwd[1] + uz * fwd[2]
                v[75] = ux * right[0] + uy * right[1] + uz * right[2]

            gx = -float(bp[0])
            gy = GOAL_TARGET_Y - float(bp[1])
            gz = GOAL_TARGET_Z - float(bp[2])
            g_norm = math.sqrt(gx * gx + gy * gy + gz * gz)
            if g_norm > 1e-6:
                v[76] = (gx * fwd[0] + gy * fwd[1] + gz * fwd[2]) / g_norm

            v[77] = max(0.0, 1.0 - abs(float(cp[0])) * INV_SIDE_X)
            v[78] = max(0.0, 1.0 - abs(float(cp[1])) * INV_BACK_WALL_Y)
            v[79] = max(0.0, 1.0 - float(cp[2]) * INV_CEIL_Z)
            v[80] = dz * INV_CEIL_Z

            # [81..114] 34 pads de boost
            v[81:115] = pads * INV_PAD

            obs[ag] = v

        return obs


class MonSpawn(StateMutator[GameState]):
    """Spawns 1v1 complets dès le step 0 : 65 % matchs/kickoffs/milieux + 35 % drills mécaniques ciblés."""

    def __init__(self) -> None:
        self._kickoff = KickoffMutator()
        self._rng = np.random.default_rng()

    def _placer_voiture(
        self,
        car: Car,
        pos: np.ndarray,
        vel: np.ndarray,
        euler: np.ndarray,
        boost: float,
        en_air: bool = False,
        deja_saute: bool = False,
        flip_consomme: bool = False,
    ) -> None:
        car.physics.position = pos.astype(np.float32)
        car.physics.linear_velocity = vel.astype(np.float32)
        car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
        car.physics.euler_angles = euler.astype(np.float32)
        car.boost_amount = float(boost)
        car.wheels_with_contact = (False, False, False, False) if en_air else (True, True, True, True)
        car.has_jumped = deja_saute
        car.has_flipped = flip_consomme
        car.has_double_jumped = False
        car.air_time_since_jump = 1.3 if flip_consomme else (0.3 if deja_saute else 0.0)

    def _appliquer_drill(self, state: GameState, kind: str) -> None:
        rng = self._rng
        s = 1.0 if rng.random() < 0.5 else -1.0
        side = 1.0 if rng.random() < 0.5 else -1.0
        cars = list(state.cars.values())
        attaquant = [c for c in cars if (c.team_num == common_values.BLUE_TEAM) == (s > 0)][0]
        defenseur = [c for c in cars if c is not attaquant][0]

        if kind == "wall_air":
            bx = side * float(rng.uniform(3720.0, 3960.0))
            by = s * float(rng.uniform(-400.0, 1800.0))
            bz = float(rng.uniform(420.0, 960.0))
            bvel = np.array(
                [-side * float(rng.uniform(140.0, 380.0)), s * float(rng.uniform(620.0, 1080.0)), float(rng.uniform(380.0, 720.0))],
                dtype=np.float32,
            )
            state.ball.position = np.array([bx, by, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            cpos = np.array([bx - side * 120.0, by - s * 220.0, max(220.0, bz - 190.0)], dtype=np.float32)
            cvel = bvel * 0.92 + np.array([0.0, 0.0, 80.0], dtype=np.float32)
            yaw = float(math.atan2(bvel[1], bvel[0]))
            self._placer_voiture(attaquant, cpos, cvel, np.array([0.45, yaw, 0.0]), boost=float(rng.uniform(80.0, 100.0)), en_air=True, deja_saute=True)

            dpos = np.array([float(rng.uniform(-1200.0, 1200.0)), s * float(rng.uniform(3600.0, 4700.0)), 17.0], dtype=np.float32)
            dyaw = float(math.atan2(by - dpos[1], bx - dpos[0]))
            self._placer_voiture(defenseur, dpos, np.zeros(3), np.array([0.0, dyaw, 0.0]), boost=float(rng.uniform(50.0, 100.0)))

        elif kind == "ceiling_reset":
            # Setup Ceiling Shot : balle haute sous le plafond, attaquant arrivant vers le plafond / en descente
            bx = float(rng.uniform(-2200.0, 2200.0))
            by = s * float(rng.uniform(0.0, 2000.0))
            bz = float(rng.uniform(1100.0, 1620.0))
            bvel = np.array([float(rng.uniform(-220.0, 220.0)), s * float(rng.uniform(650.0, 1150.0)), float(rng.uniform(-120.0, 220.0))], dtype=np.float32)
            state.ball.position = np.array([bx, by, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            cpos = np.array([bx, by - s * 260.0, float(common_values.CEILING_Z) - 35.0], dtype=np.float32)
            cvel = np.array([bvel[0], bvel[1], 40.0], dtype=np.float32)
            yaw = float(math.atan2(bvel[1], bvel[0]))
            # Voiture inversée près du plafond pour déclencher / exploiter un ceiling reset
            self._placer_voiture(attaquant, cpos, cvel, np.array([0.0, yaw, math.pi]), boost=float(rng.uniform(75.0, 100.0)), en_air=True, deja_saute=True, flip_consomme=True)

            dpos = np.array([float(rng.uniform(-1100.0, 1100.0)), s * float(rng.uniform(3800.0, 4800.0)), 17.0], dtype=np.float32)
            dyaw = float(math.atan2(by - dpos[1], bx - dpos[0]))
            self._placer_voiture(defenseur, dpos, np.zeros(3), np.array([0.0, dyaw, 0.0]), boost=float(rng.uniform(50.0, 100.0)))

        elif kind == "ball_reset":
            # Setup Mid-Air Flip Reset sur la balle
            bx = float(rng.uniform(-1800.0, 1800.0))
            by = s * float(rng.uniform(300.0, 2400.0))
            bz = float(rng.uniform(700.0, 1220.0))
            bvel = np.array([float(rng.uniform(-240.0, 240.0)), s * float(rng.uniform(650.0, 1150.0)), float(rng.uniform(100.0, 380.0))], dtype=np.float32)
            state.ball.position = np.array([bx, by, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            cpos = np.array([bx - float(rng.uniform(-130.0, 130.0)), by - s * float(rng.uniform(170.0, 300.0)), bz - float(rng.uniform(150.0, 230.0))], dtype=np.float32)
            cvel = bvel + np.array([0.0, s * 120.0, 140.0], dtype=np.float32)
            yaw = float(math.atan2(by - cpos[1], bx - cpos[0]))
            roll = math.pi if rng.random() < 0.6 else float(rng.uniform(-0.6, 0.6))
            self._placer_voiture(attaquant, cpos, cvel, np.array([0.35, yaw, roll]), boost=float(rng.uniform(80.0, 100.0)), en_air=True, deja_saute=True, flip_consomme=True)

            dpos = np.array([float(rng.uniform(-1100.0, 1100.0)), s * float(rng.uniform(3900.0, 4850.0)), 17.0], dtype=np.float32)
            dyaw = float(math.atan2(by - dpos[1], bx - dpos[0]))
            self._placer_voiture(defenseur, dpos, np.zeros(3), np.array([0.0, dyaw, 0.0]), boost=float(rng.uniform(45.0, 100.0)))

        else:
            # Setup Save / Contre-attaque & Tir puissant
            bx = float(rng.uniform(-1400.0, 1400.0))
            by = s * float(rng.uniform(1400.0, 3200.0))
            bz = float(rng.uniform(250.0, 950.0))
            bvel = np.array([-bx * 0.4, s * float(rng.uniform(1200.0, 2200.0)), float(rng.uniform(-100.0, 320.0))], dtype=np.float32)
            state.ball.position = np.array([bx, by, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            apos = np.array([bx * 0.7, by - s * float(rng.uniform(900.0, 1500.0)), 17.0], dtype=np.float32)
            ayaw = float(math.atan2(by - apos[1], bx - apos[0]))
            self._placer_voiture(attaquant, apos, np.array([math.cos(ayaw) * 1400.0, math.sin(ayaw) * 1400.0, 0.0]), np.array([0.0, ayaw, 0.0]), boost=float(rng.uniform(70.0, 100.0)))

            dpos = np.array([float(rng.uniform(-900.0, 900.0)), s * float(rng.uniform(4200.0, 4950.0)), 17.0], dtype=np.float32)
            dyaw = float(math.atan2(by - dpos[1], bx - dpos[0]))
            self._placer_voiture(defenseur, dpos, np.zeros(3), np.array([0.0, dyaw, 0.0]), boost=float(rng.uniform(60.0, 100.0)))

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        r = self._rng.random()
        if r < 0.45:
            self._kickoff.apply(state, shared_info)
            return

        if r < 0.65:
            # Milieu de terrain 1v1 symétrique
            rng = self._rng
            bx = float(rng.uniform(-2200.0, 2200.0))
            bz = float(rng.uniform(93.15, 650.0))
            bvel = np.array([float(rng.uniform(-650.0, 650.0)), 0.0, float(rng.uniform(0.0, 350.0)) if bz > 120 else 0.0], dtype=np.float32)
            state.ball.position = np.array([bx, 0.0, bz], dtype=np.float32)
            state.ball.linear_velocity = bvel
            state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

            dist_y = float(rng.uniform(1400.0, 3400.0))
            off_x = float(rng.uniform(-1500.0, 1500.0))
            boost = float(rng.uniform(45.0, 100.0))
            for car in state.cars.values():
                if car.team_num == common_values.BLUE_TEAM:
                    cx, cy = float(np.clip(bx + off_x, -3400.0, 3400.0)), -dist_y
                else:
                    cx, cy = float(np.clip(bx - off_x, -3400.0, 3400.0)), dist_y
                yaw = float(math.atan2(-cy, bx - cx))
                self._placer_voiture(car, np.array([cx, cy, 17.0]), np.zeros(3), np.array([0.0, yaw, 0.0]), boost=boost)
            return

        # 35 % drills mécaniques (wall-air, ceiling reset, ball flip reset, save/shot)
        kind = str(self._rng.choice(["wall_air", "ceiling_reset", "ball_reset", "save_shot"], p=[0.30, 0.25, 0.25, 0.20]))
        self._appliquer_drill(state, kind)


def creer_environnement(render: bool = False) -> RLGym:
    """Assemble l'arène RocketSim 1v1 YBot (TICK_SKIP=6 / 20 Hz, 115D obs, 92 actions + stalls)."""
    renderer = None
    if render:
        from rlgym.rocket_league.rlviser.rlviser_renderer import RLViserRenderer

        renderer = RLViserRenderer(tick_rate=120.0 / config.TICK_SKIP)

    return RLGym(
        state_mutator=MutatorSequence(
            FixedTeamSizeMutator(blue_size=1, orange_size=1),
            MonSpawn(),
        ),
        obs_builder=MonObservation(),
        action_parser=ParseurActionsAvecMemoire(repeats=config.TICK_SKIP),
        reward_fn=MaRecompense(),
        termination_cond=GoalCondition(),
        truncation_cond=AnyCondition(
            NoTouchTimeoutCondition(timeout_seconds=config.TIMEOUT_SANS_TOUCHE_SEC),
            TimeoutCondition(timeout_seconds=config.TIMEOUT_MATCH_SEC),
        ),
        transition_engine=RocketSimEngine(rlbot_delay=True),
        renderer=renderer,
    )
