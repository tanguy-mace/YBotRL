"""Système de récompense complet et NON PROGRESSIF pour YBot (100 % actif dès le step 0).

Ratios cibles avec garde-fous anti-reward-hacking :
  - toucher la balle                       : +1.0 (cooldown 0.12 s anti-pinch)
  - toucher vers les buts adverses         : jusqu'à +2.0 supplémentaires (alignement + puissance)
  - marquer / encaisser                    : +10.0 / -10.0
  - arrêter un tir (save)                  : +3.0 (cooldown 1.0 s)
  - vitesse de la balle sur but            : jusqu'à +6.0 (normalisé sur 126 km/h)
  - temps passé en l'air proche de la balle: jusqu'à +4.5 (versé sur touche aérienne / but + micro-guide 0.15/s)
  - reset sur le plafond                   : +2.0 (3+ roues au plafond, voiture inversée, cooldown 2.5 s)
  - reset sur la balle                     : +5.0 (4 roues sur la balle en plein air, cooldown 0.6 s)
  - utiliser son flip après un reset       : +4.0 (flip consommé en touchant la balle après reset plafond ou balle)
  - wave dash utile                        : +3.0 (atterrissage post-flip avec +Δv > 180 uu/s vers le jeu, cooldown 2.0 s)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
from rlgym.api import AgentID, RewardFunction
from rlgym.rocket_league import common_values
from rlgym.rocket_league.api import Car, GameState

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

    # Timers & cooldowns anti-farm
    cd_touche: float = 0.0
    cd_renvoi_camp: float = 0.0
    cd_save: float = 0.0
    cd_reset_plafond: float = 0.0
    cd_reset_balle: float = 0.0
    cd_wavedash: float = 0.0

    # Suivi mécanique en cours
    balle_vers_adversaire_sec: float = 0.0
    temps_depuis_touche: float = 999.0
    temps_depuis_flip: float = 999.0
    temps_air_balle: float = 0.0
    air_bonus_deja_verse: float = 0.0
    reset_en_attente_sec: float = 0.0
    flip_post_reset_en_cours_sec: float = 0.0


class MaRecompense(RewardFunction[AgentID, GameState, float]):
    """Récompense complète non progressive YBot — optimisée en pur scalaire Python pour haut SPS."""

    def __init__(self, dt_step: float = config.TICK_SKIP / float(common_values.TICKS_PER_SECOND)) -> None:
        self.dt = float(dt_step)
        self._etats: Dict[AgentID, EtatJoueurYBot] = {}

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        self._etats = {}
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
                balle_vers_adversaire_sec=config.FENETRE_BALLE_VERS_ADVERSAIRE_SEC if float(ball.linear_velocity[1]) > 100.0 else 0.0,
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
        rewards: Dict[AgentID, float] = {}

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
            if st.cd_renvoi_camp > 0.0:
                st.cd_renvoi_camp = max(0.0, st.cd_renvoi_camp - dt)
            if st.cd_save > 0.0:
                st.cd_save = max(0.0, st.cd_save - dt)
            if st.cd_reset_plafond > 0.0:
                st.cd_reset_plafond = max(0.0, st.cd_reset_plafond - dt)
            if st.cd_reset_balle > 0.0:
                st.cd_reset_balle = max(0.0, st.cd_reset_balle - dt)
            if st.cd_wavedash > 0.0:
                st.cd_wavedash = max(0.0, st.cd_wavedash - dt)
            if st.balle_vers_adversaire_sec > 0.0:
                st.balle_vers_adversaire_sec = max(0.0, st.balle_vers_adversaire_sec - dt)
            if st.prev_ball_vy > 100.0:
                st.balle_vers_adversaire_sec = config.FENETRE_BALLE_VERS_ADVERSAIRE_SEC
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
                r += W["approcher_balle"] * vit_vers_balle

            cur_boost = float(car.boost_amount)
            gain_boost = cur_boost - st.prev_boost
            if (not is_demoed) and (not st.prev_is_demoed) and gain_boost > 1e-4:
                r += W["boost_ramasse"] * (gain_boost * 0.01)

            # -----------------------------------------------------------------
            # 1. TOUCHER LA BALLE (+1.0), TOUCHER VERS LA CAGE ADVERSE (+2.0),
            #    PÉNALITÉ RENVOI VERS SON PROPRE CAMP (-3.0) & SAVE (+3.0)
            # -----------------------------------------------------------------
            if a_touche:
                st.temps_depuis_touche = 0.0
                renvoi_vers_soi = (st.balle_vers_adversaire_sec > 0.0) and (bvy < -100.0)

                if renvoi_vers_soi:
                    # La balle allait vers le camp adverse et le joueur la renvoie vers son propre camp :
                    # aucune prime de touche + pénalité proportionnelle à la force du renvoi vers son camp !
                    st.balle_vers_adversaire_sec = 0.0
                    if st.cd_renvoi_camp <= 0.0:
                        st.cd_renvoi_camp = config.COOLDOWN_RENVOI_CAMP_SEC
                        intensite = 0.50 + 0.50 * min(1.0, abs(bvy) / 2000.0)
                        r += W["renvoi_propre_camp"] * intensite
                elif st.cd_touche <= 0.0:
                    st.cd_touche = config.COOLDOWN_TOUCHE_SEC
                    r += W["toucher_balle"]

                    # Direction vers la cage adverse (canonique : Y = +BACK_WALL_Y)
                    gx = -bx
                    gy = GOAL_TARGET_Y - by
                    gz = GOAL_TARGET_Z - bz
                    gnorm = math.sqrt(gx * gx + gy * gy + gz * gz)
                    if ball_speed > 120.0 and gnorm > 1e-4:
                        align_cage = (bvx * gx + bvy * gy + bvz * gz) / (ball_speed * gnorm)
                        if align_cage > 0.0:
                            puissance = min(1.0, ball_speed / 2500.0)
                            r += W["toucher_vers_cage"] * align_cage * (0.40 + 0.60 * puissance)

                # Arrêt défensif (Save) : balle dangereuse devant notre cage (-Y) repoussée
                if (
                    st.cd_save <= 0.0
                    and by < -2200.0
                    and abs(bx) < GOAL_HALF_W + 900.0
                    and st.prev_ball_vy < -380.0
                    and bvy > 80.0
                ):
                    st.cd_save = config.COOLDOWN_SAVE_SEC
                    r += W["arret_tir"]

            elif st.temps_depuis_touche > config.FENETRE_ACTION_OFFENSIVE_SEC:
                st.temps_air_balle = 0.0
                st.air_bonus_deja_verse = 0.0

            # -----------------------------------------------------------------
            # 2. TEMPS PASSÉ DANS LES AIRS (jusqu'à +4.5 lié à la balle)
            # -----------------------------------------------------------------
            voiture_en_air = (not on_ground) and (cz >= config.HAUTEUR_AIR_VOITURE_UU)
            balle_en_air = bz >= config.HAUTEUR_AIR_BALLE_UU

            if voiture_en_air and balle_en_air and dist_balle <= config.DIST_AIR_BALLE_UU:
                prev_t = st.temps_air_balle
                st.temps_air_balle = min(config.FENETRE_AIR_MAX_SEC, st.temps_air_balle + dt)
                if st.temps_air_balle > prev_t:
                    # Micro-shaping continu léger pour encourager à décoller vers la balle
                    r += W["temps_air_shaping_par_sec"] * dt

            # Lors d'une touche aérienne, on verse la part déjà méritée (jusqu'à 55 % du plafond, le reste sur but !)
            if a_touche and voiture_en_air and balle_en_air and st.temps_air_balle > 0.15:
                cible_touche = (W["temps_air_max"] * 0.55) * (st.temps_air_balle / config.FENETRE_AIR_MAX_SEC)
                if cible_touche > st.air_bonus_deja_verse:
                    r += cible_touche - st.air_bonus_deja_verse
                    st.air_bonus_deja_verse = cible_touche

            # -----------------------------------------------------------------
            # 3. RESET SUR LE PLAFOND (+2.0) & RESET SUR LA BALLE (+5.0)
            #    & UTILISER SON FLIP APRÈS UN RESET (+4.0)
            # -----------------------------------------------------------------
            regain_flip = (not st.prev_has_flip and has_flip) or (st.prev_has_jumped and not has_jumped and n_wheels >= 3)

            # 3a. Ceiling Reset (+2.0) : 3+ roues au plafond, voiture sur le dos, balle dans un rayon jouable
            au_plafond = cz >= (CEILING_Z - 160.0) and float(phys.up[2]) < -0.5 and n_wheels >= 3
            if (
                au_plafond
                and st.cd_reset_plafond <= 0.0
                and dist_balle <= config.DIST_RESET_PLAFOND_BALLE_UU
                and (regain_flip or (not st.prev_on_ground and on_ground))
            ):
                st.cd_reset_plafond = config.COOLDOWN_RESET_PLAFOND_SEC
                st.reset_en_attente_sec = config.FENETRE_UTILISATION_RESET_SEC
                r += W["reset_plafond"]

            # 3b. Ball Flip Reset (+5.0) : en plein air hors sol/murs/plafond, 4 roues sur la balle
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
                r += W["reset_balle"]

            # 3c. Utiliser son flip après un reset (+4.0) :
            # Déclenche une fenêtre de 0.35 s dès que le flip est lancé après un reset -> payé si contact balle !
            vient_de_flipper = (is_flipping and not st.prev_is_flipping) or (
                st.prev_has_flip and not has_flip and not on_ground
            )
            if st.reset_en_attente_sec > 0.0 and vient_de_flipper:
                st.reset_en_attente_sec = 0.0
                st.flip_post_reset_en_cours_sec = 0.35

            if st.flip_post_reset_en_cours_sec > 0.0 and a_touche:
                st.flip_post_reset_en_cours_sec = 0.0
                r += W["utiliser_flip_reset"]

            # Si on retombe au sol sans utiliser le reset, on annule l'attente
            if on_ground and cz < 80.0:
                st.reset_en_attente_sec = 0.0
                st.flip_post_reset_en_cours_sec = 0.0

            # -----------------------------------------------------------------
            # 4. WAVE DASH (+3.0) : atterrissage post-flip au sol avec vrai gain de vitesse utile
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
                    r += W["wave_dash"]

            # -----------------------------------------------------------------
            # 5. MARQUER (+10.0) / ENCAISSER (-10.0) + VITESSE BUT (+6.0) + AIR TIME RESTANT
            # -----------------------------------------------------------------
            if state.goal_scored:
                if state.scoring_team == car.team_num:
                    r += W["marquer"]
                    r += W["vitesse_but_max"] * min(1.0, ball_speed / config.VITESSE_BUT_REF_UU)
                    if st.temps_air_balle > 0.15:
                        cible_but = W["temps_air_max"] * (st.temps_air_balle / config.FENETRE_AIR_MAX_SEC)
                        if cible_but > st.air_bonus_deja_verse:
                            r += cible_but - st.air_bonus_deja_verse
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
