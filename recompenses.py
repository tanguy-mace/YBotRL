"""Système de récompense minimaliste et anti-reward-hacking pour YBotRL v1.1.1.

Principes stricts :
  1. Récompense principale (persiste TOUJOURS) :
       - Marquer un but (+30.0) / Encaisser un but (-30.0).
  2. Seules récompenses auxiliaires (AUCUNE direction imposée sur la balle) :
       - `toucher_balle`        : contact balle (+1.0, cooldown 0.15 s) — auto-supprimée si reward hacking.
       - `vitesse_touche_balle` : impulsion réelle imprimée à la balle `||v_after - v_before|| / 2400`
                                  (jusqu'à +2.0, cooldown 0.15 s) — impossible à farmer par micro-touches,
                                  et également soumise à l'auto-pruning.
       - `vitesse_deplacement`  : vitesse générale 3D centrée `0.30 * (v_car / v_max - 0.45) * dt`
                                  (pénalise l'immobilité, encourage jeu rapide/flips/aériens, plafonnée
                                  bien sous la valeur d'un but même sur 70 s + auto-pruning).
       - `vitesse_vers_balle`   : vitesse signée vers la balle `0.25 * (v_vers_balle / v_max) * dt`
                                  (intégrale nulle sur tout mouvement circulaire -> empêche de tourner
                                  en rond loin de la balle pour farmer la vitesse + auto-pruning).
  3. Synchronisation zéro-coût de `exports/reward_state.json` dans `reset()` (max 1×/3 s via `st_mtime`).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from rlgym.api import AgentID, RewardFunction
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import GameState

import config

BACK_WALL_Y = float(common_values.BACK_WALL_Y)
CAR_MAX_SPEED = float(common_values.CAR_MAX_SPEED)
GOAL_TARGET_Y = BACK_WALL_Y
GOAL_TARGET_Z = float(common_values.GOAL_HEIGHT) * 0.45


@dataclass
class EtatJoueurYBot:
    """Mémoire physique minimale par agent (pur scalaires Python, 0 allocation numpy)."""

    cd_touche: float = 0.0
    prev_ball_vx: float = 0.0
    prev_ball_vy: float = 0.0
    prev_ball_vz: float = 0.0


class MaRecompense(RewardFunction[AgentID, GameState, float]):
    """Récompense minimaliste YBotRL v1.1.1 : But ±30, touche pure, vitesse d'impact & vitesse générale."""

    def __init__(
        self,
        dt_step: float = config.TICK_SKIP / float(common_values.TICKS_PER_SECOND),
        enregistrer_details: bool = False,
    ) -> None:
        self.dt = float(dt_step)
        self._etats: Dict[AgentID, EtatJoueurYBot] = {}
        self._actives: Dict[str, bool] = {k: True for k in config.COMPOSANTES_AUTO_PRUNING}
        self._etat_mtime: float = 0.0
        self._dernier_check_etat: float = 0.0
        self._enregistrer_details: bool = bool(enregistrer_details)
        self.cumuls_episode: Dict[AgentID, Dict[str, float]] = {}

    def appliquer_actives(self, actives: Optional[Dict[str, bool]]) -> None:
        """Applique explicitement un dictionnaire d'activations (évaluation et tests unitaires)."""
        if not actives:
            return
        for k in self._actives:
            if k in actives:
                self._actives[k] = bool(actives[k])

    def _synchroniser_actives(self, forcer: bool = False) -> None:
        """Lit `exports/reward_state.json` dans `reset()` (max 1×/3 s + test `st_mtime`, 0 impact SPS)."""
        if not any(self._actives.values()):
            return
        now = time.monotonic()
        if not forcer and (now - self._dernier_check_etat < 3.0):
            return
        self._dernier_check_etat = now
        p = config.CHEMIN_ETAT_RECOMPENSES
        try:
            st_file = p.stat()
        except OSError:
            return
        if not forcer and st_file.st_mtime <= self._etat_mtime:
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            self._etat_mtime = st_file.st_mtime
            actives = data.get("actives")
            if isinstance(actives, dict):
                for k in self._actives:
                    if actives.get(k) is False:
                        self._actives[k] = False
        except Exception:
            pass

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        self._synchroniser_actives()
        self._etats = {}
        if self._enregistrer_details:
            self.cumuls_episode = {
                ag: {k: 0.0 for k in config.COMPOSANTES_AUTO_PRUNING} for ag in agents
            }
        else:
            self.cumuls_episode = {}

        for ag in agents:
            car = initial_state.cars[ag]
            is_orange = car.team_num == common_values.ORANGE_TEAM
            ball = initial_state.inverted_ball if is_orange else initial_state.ball
            self._etats[ag] = EtatJoueurYBot(
                cd_touche=0.0,
                prev_ball_vx=float(ball.linear_velocity[0]),
                prev_ball_vy=float(ball.linear_velocity[1]),
                prev_ball_vz=float(ball.linear_velocity[2]),
            )

    def get_rewards(
        self,
        agents: List[AgentID],
        state: GameState,
        is_terminated: Dict[AgentID, bool],
        is_truncated: Dict[AgentID, bool],
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, float]:
        dt = self.dt
        W = config.RECOMPENSES
        act = self._actives
        track_det = self._enregistrer_details
        rewards: Dict[AgentID, float] = {}

        act_touche = act["toucher_balle"]
        act_vit_touche = act["vitesse_touche_balle"]
        act_vit_dep = act["vitesse_deplacement"]
        act_vit_balle = act["vitesse_vers_balle"]

        inv_car_max = 1.0 / CAR_MAX_SPEED
        inv_dv_ref = 1.0 / config.DELTA_V_TOUCHE_REF_UU
        v_neutre = config.VITESSE_NEUTRE_RATIO
        w_dep_dt = W["vitesse_deplacement_par_sec"] * dt
        w_vb_dt = W["vitesse_vers_balle_par_sec"] * dt

        for ag in agents:
            car = state.cars[ag]
            st = self._etats.get(ag)
            if st is None:
                st = EtatJoueurYBot()
                self._etats[ag] = st
            det = (
                self.cumuls_episode.setdefault(ag, {k: 0.0 for k in config.COMPOSANTES_AUTO_PRUNING})
                if track_det
                else None
            )

            is_orange = car.team_num == common_values.ORANGE_TEAM
            ball = state.inverted_ball if is_orange else state.ball
            phys = car.inverted_physics if is_orange else car.physics

            bx = float(ball.position[0])
            by = float(ball.position[1])
            bz = float(ball.position[2])
            bvx = float(ball.linear_velocity[0])
            bvy = float(ball.linear_velocity[1])
            bvz = float(ball.linear_velocity[2])

            cx = float(phys.position[0])
            cy = float(phys.position[1])
            cz = float(phys.position[2])
            cvx = float(phys.linear_velocity[0])
            cvy = float(phys.linear_velocity[1])
            cvz = float(phys.linear_velocity[2])

            if st.cd_touche > 0.0:
                st.cd_touche = max(0.0, st.cd_touche - dt)

            r = 0.0

            # -----------------------------------------------------------------
            # 1. VITESSE GÉNÉRALE DE DÉPLACEMENT (centrée, anti-stalling)
            # -----------------------------------------------------------------
            if act_vit_dep and not car.is_demoed:
                car_speed = math.sqrt(cvx * cvx + cvy * cvy + cvz * cvz)
                v_ratio = min(1.0, car_speed * inv_car_max)
                val = w_dep_dt * (v_ratio - v_neutre)
                r += val
                if det is not None:
                    det["vitesse_deplacement"] += val

            # -----------------------------------------------------------------
            # 2. VITESSE SIGNÉE VERS LA BALLE (somme nulle sur trajectoire fermée)
            # -----------------------------------------------------------------
            if act_vit_balle and not car.is_demoed:
                dx = bx - cx
                dy = by - cy
                dz = bz - cz
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist > 1e-4:
                    v_toward = ((cvx * dx + cvy * dy + cvz * dz) / dist) * inv_car_max
                    val = w_vb_dt * v_toward
                    r += val
                    if det is not None:
                        det["vitesse_vers_balle"] += val

            # -----------------------------------------------------------------
            # 3. TOUCHER LA BALLE (sans direction) & IMPULSION DE VITESSE AU CONTACT
            # -----------------------------------------------------------------
            if car.ball_touches > 0 and st.cd_touche <= 0.0:
                st.cd_touche = config.COOLDOWN_TOUCHE_SEC

                if act_touche:
                    val = W["toucher_balle"]
                    r += val
                    if det is not None:
                        det["toucher_balle"] += val

                if act_vit_touche:
                    # Impulsion réelle ||v_ball(t) - v_ball(t-1)|| -> 0 sur micro-effleurement,
                    # max sur un vrai tir / dégagement / défi puissant (sans imposer de direction).
                    dvx = bvx - st.prev_ball_vx
                    dvy = bvy - st.prev_ball_vy
                    dvz = bvz - st.prev_ball_vz
                    delta_v = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
                    puissance = min(1.0, delta_v * inv_dv_ref)
                    val = W["vitesse_touche_balle"] * puissance
                    r += val
                    if det is not None:
                        det["vitesse_touche_balle"] += val

            # -----------------------------------------------------------------
            # 4. BUT MARQUÉ (+30.0) / BUT ENCAISSÉ (-30.0) — PERSISTENT TOUJOURS
            # -----------------------------------------------------------------
            if state.goal_scored:
                if state.scoring_team == car.team_num:
                    r += W["marquer"]
                else:
                    r += W["encaisser"]

            # Mémoire vitesse balle pour le calcul d'impulsion au tick suivant
            st.prev_ball_vx = bvx
            st.prev_ball_vy = bvy
            st.prev_ball_vz = bvz

            rewards[ag] = float(r)

        return rewards
