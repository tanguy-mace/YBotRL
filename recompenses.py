"""Système de récompense évolutif par auto-suppression anti-reward-hacking (YBotRL).

Principe :
  - Toutes les récompenses démarrent actives dès le step 0 (touches, tirs vers la cage,
    saves, temps en l'air, ceiling reset, ball flip reset, utilisation du flip, wavedash,
    approche et boost).
  - Si l'une de ces récompenses dépasse la valeur d'un but (`RECOMPENSES["marquer"] = 30.0`)
    dans au moins 30 % des épisodes-agents évalués, `entrainer.py` la désactive définitivement
    dans `exports/reward_state.json`.
  - Chaque worker synchronise cet état au plus 1 fois / 3 s (via `st_mtime`, 0 impact SPS).
  - À terme, seuls le but (`marquer` / `encaisser` + `vitesse_but_max`) et les mécaniques qui
    ne dégénèrent jamais en reward-hacking persistent.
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
SIDE_WALL_X = float(common_values.SIDE_WALL_X)
CEILING_Z = float(common_values.CEILING_Z)
GOAL_HALF_W = float(common_values.GOAL_CENTER_TO_POST) + 350.0
CAR_MAX_SPEED = float(common_values.CAR_MAX_SPEED)
GOAL_TARGET_Y = BACK_WALL_Y
GOAL_TARGET_Z = float(common_values.GOAL_HEIGHT) * 0.45


@dataclass
class EtatJoueurYBot:
    """Mémoire physique légère par agent (zéro allocation numpy dans la boucle)."""

    prev_has_flip: bool = True
    prev_has_jumped: bool = False
    prev_on_ground: bool = True
    prev_is_flipping: bool = False
    prev_is_demoed: bool = False
    prev_boost: float = 33.3
    prev_speed_h: float = 0.0
    prev_ball_vy: float = 0.0
    prev_ball_x: float = 0.0
    prev_ball_y: float = 0.0

    # Timers & cooldowns
    cd_touche: float = 0.0
    cd_save: float = 0.0
    cd_reset_plafond: float = 0.0
    cd_reset_balle: float = 0.0
    cd_wavedash: float = 0.0

    # Suivi mécanique en cours
    temps_depuis_touche: float = 999.0
    temps_depuis_flip: float = 999.0
    temps_air_balle: float = 0.0
    air_bonus_deja_verse: float = 0.0
    reset_en_attente_sec: float = 0.0
    flip_post_reset_en_cours_sec: float = 0.0


class MaRecompense(RewardFunction[AgentID, GameState, float]):
    """Récompense évolutive YBotRL : auto-pruning par composante, pur scalaire Python (haut SPS)."""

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
        """Applique explicitement un dictionnaire d'activations (utile en évaluation et tests)."""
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
            phys = car.inverted_physics if is_orange else car.physics
            vx, vy = float(phys.linear_velocity[0]), float(phys.linear_velocity[1])
            self._etats[ag] = EtatJoueurYBot(
                prev_has_flip=bool(car.has_flip),
                prev_has_jumped=bool(car.has_jumped),
                prev_on_ground=bool(car.on_ground),
                prev_is_flipping=bool(car.is_flipping),
                prev_is_demoed=bool(car.is_demoed),
                prev_boost=float(car.boost_amount),
                prev_speed_h=math.hypot(vx, vy),
                prev_ball_vy=float(ball.linear_velocity[1]),
                prev_ball_x=float(ball.position[0]),
                prev_ball_y=float(ball.position[1]),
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

        # Accès locaux ultra-rapides aux booléens d'activation
        act_approcher = act["approcher_balle"]
        act_boost = act["boost_ramasse"]
        act_touche = act["toucher_balle"]
        act_vers_cage = act["toucher_vers_cage"]
        act_save = act["arret_tir"]
        act_air = act["temps_air"]
        act_ceil = act["reset_plafond"]
        act_ball_r = act["reset_balle"]
        act_use_r = act["utiliser_flip_reset"]
        act_wd = act["wave_dash"]

        # Si un seul joueur touche la balle, réinitialise le suivi aérien offensif de l'adversaire
        toucheur_unique = None
        nb_t = 0
        for ag in agents:
            if state.cars[ag].ball_touches > 0:
                toucheur_unique = ag
                nb_t += 1
        if nb_t == 1:
            for ag in agents:
                if ag != toucheur_unique and ag in self._etats:
                    e = self._etats[ag]
                    e.temps_air_balle = 0.0
                    e.air_bonus_deja_verse = 0.0

        for ag in agents:
            car = state.cars[ag]
            st = self._etats.get(ag)
            if st is None:
                st = EtatJoueurYBot()
                self._etats[ag] = st
            det = self.cumuls_episode.setdefault(ag, {k: 0.0 for k in config.COMPOSANTES_AUTO_PRUNING}) if track_det else None

            is_orange = car.team_num == common_values.ORANGE_TEAM
            ball = state.inverted_ball if is_orange else state.ball
            phys = car.inverted_physics if is_orange else car.physics

            bx = float(ball.position[0])
            by = float(ball.position[1])
            bz = float(ball.position[2])
            bvx = float(ball.linear_velocity[0])
            bvy = float(ball.linear_velocity[1])
            bvz = float(ball.linear_velocity[2])
            ball_speed = math.sqrt(bvx * bvx + bvy * bvy + bvz * bvz)

            cx = float(phys.position[0])
            cy = float(phys.position[1])
            cz = float(phys.position[2])
            cvx = float(phys.linear_velocity[0])
            cvy = float(phys.linear_velocity[1])
            cvz = float(phys.linear_velocity[2])
            speed_h = math.hypot(cvx, cvy)

            dx = bx - cx
            dy = by - cy
            dz = bz - cz
            dist_balle = math.sqrt(dx * dx + dy * dy + dz * dz)

            # Avance timers & cooldowns
            if st.cd_touche > 0.0:
                st.cd_touche = max(0.0, st.cd_touche - dt)
            if st.cd_save > 0.0:
                st.cd_save = max(0.0, st.cd_save - dt)
            if st.cd_reset_plafond > 0.0:
                st.cd_reset_plafond = max(0.0, st.cd_reset_plafond - dt)
            if st.cd_reset_balle > 0.0:
                st.cd_reset_balle = max(0.0, st.cd_reset_balle - dt)
            if st.cd_wavedash > 0.0:
                st.cd_wavedash = max(0.0, st.cd_wavedash - dt)
            st.temps_depuis_touche += dt
            st.temps_depuis_flip += dt
            if st.reset_en_attente_sec > 0.0:
                st.reset_en_attente_sec = max(0.0, st.reset_en_attente_sec - dt)
            if st.flip_post_reset_en_cours_sec > 0.0:
                st.flip_post_reset_en_cours_sec = max(0.0, st.flip_post_reset_en_cours_sec - dt)

            on_ground = bool(car.on_ground)
            has_flip = bool(car.has_flip)
            has_jumped = bool(car.has_jumped)
            is_flipping = bool(car.is_flipping)
            is_demoed = bool(car.is_demoed)
            n_wheels = (
                (1 if car.wheels_with_contact[0] else 0)
                + (1 if car.wheels_with_contact[1] else 0)
                + (1 if car.wheels_with_contact[2] else 0)
                + (1 if car.wheels_with_contact[3] else 0)
            )
            a_touche = car.ball_touches > 0

            if is_flipping or (st.prev_has_flip and not has_flip and not on_ground):
                st.temps_depuis_flip = 0.0

            r = 0.0

            # -----------------------------------------------------------------
            # 0. Micro-guides de base (approche balle + boost ramassé hors démo)
            # -----------------------------------------------------------------
            vit_vers_balle = 0.0
            if dist_balle > 1e-4:
                vit_vers_balle = ((cvx * dx + cvy * dy + cvz * dz) / dist_balle) / CAR_MAX_SPEED
                if act_approcher:
                    val = W["approcher_balle"] * vit_vers_balle
                    r += val
                    if det is not None:
                        det["approcher_balle"] += val

            cur_boost = float(car.boost_amount)
            gain_boost = cur_boost - st.prev_boost
            if act_boost and (not is_demoed) and (not st.prev_is_demoed) and gain_boost > 1e-4:
                val = W["boost_ramasse"] * (gain_boost * 0.01)
                r += val
                if det is not None:
                    det["boost_ramasse"] += val

            # -----------------------------------------------------------------
            # 1. TOUCHER LA BALLE (+1.0), TOUCHER VERS CAGE (+2.0) & SAVE (+3.0)
            # -----------------------------------------------------------------
            if a_touche:
                st.temps_depuis_touche = 0.0
                if st.cd_touche <= 0.0:
                    st.cd_touche = config.COOLDOWN_TOUCHE_SEC
                    if act_touche:
                        val = W["toucher_balle"]
                        r += val
                        if det is not None:
                            det["toucher_balle"] += val

                    if act_vers_cage:
                        gx = -bx
                        gy = GOAL_TARGET_Y - by
                        gz = GOAL_TARGET_Z - bz
                        gnorm = math.sqrt(gx * gx + gy * gy + gz * gz)
                        if ball_speed > 120.0 and gnorm > 1e-4:
                            align_cage = (bvx * gx + bvy * gy + bvz * gz) / (ball_speed * gnorm)
                            if align_cage > 0.0:
                                puissance = min(1.0, ball_speed / 2500.0)
                                val = W["toucher_vers_cage"] * align_cage * (0.40 + 0.60 * puissance)
                                r += val
                                if det is not None:
                                    det["toucher_vers_cage"] += val

                # Arrêt défensif (Save)
                if (
                    st.cd_save <= 0.0
                    and by < -2200.0
                    and abs(bx) < GOAL_HALF_W + 900.0
                    and st.prev_ball_vy < -380.0
                    and bvy > 80.0
                ):
                    st.cd_save = config.COOLDOWN_SAVE_SEC
                    if act_save:
                        val = W["arret_tir"]
                        r += val
                        if det is not None:
                            det["arret_tir"] += val

            elif st.temps_depuis_touche > config.FENETRE_ACTION_OFFENSIVE_SEC:
                st.temps_air_balle = 0.0
                st.air_bonus_deja_verse = 0.0

            # -----------------------------------------------------------------
            # 2. TEMPS PASSÉ DANS LES AIRS (jusqu'à +4.5 lié à la balle)
            # -----------------------------------------------------------------
            voiture_en_air = (not on_ground) and (cz >= config.HAUTEUR_AIR_VOITURE_UU)
            balle_en_air = bz >= config.HAUTEUR_AIR_BALLE_UU

            if act_air and voiture_en_air and balle_en_air and dist_balle <= config.DIST_AIR_BALLE_UU:
                prev_t = st.temps_air_balle
                st.temps_air_balle = min(config.FENETRE_AIR_MAX_SEC, st.temps_air_balle + dt)
                if st.temps_air_balle > prev_t:
                    val = W["temps_air_shaping_par_sec"] * dt
                    r += val
                    if det is not None:
                        det["temps_air"] += val

            if act_air and a_touche and voiture_en_air and balle_en_air and st.temps_air_balle > 0.15:
                cible_touche = (W["temps_air_max"] * 0.55) * (st.temps_air_balle / config.FENETRE_AIR_MAX_SEC)
                if cible_touche > st.air_bonus_deja_verse:
                    val = cible_touche - st.air_bonus_deja_verse
                    r += val
                    st.air_bonus_deja_verse = cible_touche
                    if det is not None:
                        det["temps_air"] += val

            # -----------------------------------------------------------------
            # 3. RESET PLAFOND (+2.0), RESET BALLE (+5.0) & FLIP POST-RESET (+4.0)
            # -----------------------------------------------------------------
            regain_flip = (not st.prev_has_flip and has_flip) or (st.prev_has_jumped and not has_jumped and n_wheels >= 3)

            au_plafond = cz >= (CEILING_Z - 160.0) and float(phys.up[2]) < -0.5 and n_wheels >= 3
            if (
                au_plafond
                and st.cd_reset_plafond <= 0.0
                and dist_balle <= config.DIST_RESET_PLAFOND_BALLE_UU
                and (regain_flip or (not st.prev_on_ground and on_ground))
            ):
                st.cd_reset_plafond = config.COOLDOWN_RESET_PLAFOND_SEC
                st.reset_en_attente_sec = config.FENETRE_UTILISATION_RESET_SEC
                if act_ceil:
                    val = W["reset_plafond"]
                    r += val
                    if det is not None:
                        det["reset_plafond"] += val

            en_air_libre = (
                cz > 160.0
                and cz < (CEILING_Z - 160.0)
                and abs(cx) < (SIDE_WALL_X - 240.0)
                and abs(cy) < (BACK_WALL_Y - 240.0)
            )
            if (
                en_air_libre
                and n_wheels >= 4
                and dist_balle < 265.0
                and regain_flip
                and st.cd_reset_balle <= 0.0
            ):
                st.cd_reset_balle = config.COOLDOWN_RESET_BALLE_SEC
                st.reset_en_attente_sec = config.FENETRE_UTILISATION_RESET_SEC
                st.temps_depuis_touche = 0.0
                if act_ball_r:
                    val = W["reset_balle"]
                    r += val
                    if det is not None:
                        det["reset_balle"] += val

            vient_de_flipper = (is_flipping and not st.prev_is_flipping) or (
                st.prev_has_flip and not has_flip and not on_ground
            )
            if st.reset_en_attente_sec > 0.0 and vient_de_flipper:
                st.reset_en_attente_sec = 0.0
                st.flip_post_reset_en_cours_sec = 0.35

            if st.flip_post_reset_en_cours_sec > 0.0 and a_touche:
                st.flip_post_reset_en_cours_sec = 0.0
                if act_use_r:
                    val = W["utiliser_flip_reset"]
                    r += val
                    if det is not None:
                        det["utiliser_flip_reset"] += val

            if on_ground and cz < 80.0:
                st.reset_en_attente_sec = 0.0
                st.flip_post_reset_en_cours_sec = 0.0

            # -----------------------------------------------------------------
            # 4. WAVE DASH (+3.0)
            # -----------------------------------------------------------------
            if (
                st.cd_wavedash <= 0.0
                and (not st.prev_on_ground)
                and on_ground
                and cz < 65.0
                and n_wheels >= 3
                and st.temps_depuis_flip <= config.FENETRE_WAVEDASH_FLIP_SEC
            ):
                delta_v = speed_h - st.prev_speed_h
                if delta_v > 180.0 and (vit_vers_balle > -0.05 or speed_h > 950.0):
                    st.cd_wavedash = config.COOLDOWN_WAVEDASH_SEC
                    if act_wd:
                        val = W["wave_dash"]
                        r += val
                        if det is not None:
                            det["wave_dash"] += val

            # -----------------------------------------------------------------
            # 5. MARQUER (+30.0) / ENCAISSER (-30.0) + VITESSE BUT (+6.0) — PERSISTENT TOUJOURS
            # -----------------------------------------------------------------
            if state.goal_scored:
                if state.scoring_team == car.team_num:
                    r += W["marquer"]
                    r += W["vitesse_but_max"] * min(1.0, ball_speed / config.VITESSE_BUT_REF_UU)
                    if act_air and st.temps_air_balle > 0.15:
                        cible_but = W["temps_air_max"] * (st.temps_air_balle / config.FENETRE_AIR_MAX_SEC)
                        if cible_but > st.air_bonus_deja_verse:
                            val = cible_but - st.air_bonus_deja_verse
                            r += val
                            if det is not None:
                                det["temps_air"] += val
                else:
                    r += W["encaisser"]

            # Mise à jour état précédent
            st.prev_has_flip = has_flip
            st.prev_has_jumped = has_jumped
            st.prev_on_ground = on_ground
            st.prev_is_flipping = is_flipping
            st.prev_is_demoed = is_demoed
            st.prev_boost = cur_boost
            st.prev_speed_h = speed_h
            st.prev_ball_vy = bvy
            st.prev_ball_x = bx
            st.prev_ball_y = by

            rewards[ag] = float(r)

        return rewards
