"""Système de récompense YBotRL v2.0.1 — Classique ciblé et blindé anti-reward-hacking.

Récompenses exactes de la v2.0.1 :
  - Positives :
      1. `marquer` (+30.0, persiste TOUJOURS) : but marqué.
      2. `toucher_balle` (+1.0, cooldown 0.15 s) : contact balle pur, auto-supprimée définitivement
         dès que son cumul dépasse un but dans >= 30 % des cas (`reward_state.json`).
      3. `arreter_but` (+5.0, anti-reward-hacking strict + auto-pruning) :
           * Dernier toucheur avant l'arrêt = ADVERSAIRE uniquement (empêche les auto-passes devant sa cage).
           * Trajectoire géométrique précédente réellement cadrée dans SA propre cage en < 2.5 s.
           * Dégagement effectif après contact (`bvy > +150 uu/s` ou sortie franche du cadre).
           * Cooldown strict `3.0 s` + plafond `2` saves max par épisode (`<= +10.0 << +30.0`).
  - Négatives (persistent TOUJOURS) :
      4. `encaisser` (-30.0) : but encaissé.
      5. `tir_cadre_rate` (-3.0, cooldown 2.5 s) : l'agent effectue un tir cadré vers la cage adverse
         (hors 50/50 simultané) mais la balle ne rentre pas (arrêtée, repoussée par le poteau/barre,
         ou fenêtre de 3.5 s expirée sans but).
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

BACK_WALL_Y = float(common_values.BACK_WALL_Y)           # 5120 uu
GOAL_HALF_W = float(common_values.GOAL_CENTER_TO_POST)   # 893 uu
GOAL_HEIGHT = float(common_values.GOAL_HEIGHT)           # 642.775 uu
GOAL_TARGET_Y = BACK_WALL_Y
GOAL_TARGET_Z = GOAL_HEIGHT * 0.45
GRAVITE_Z = 650.0  # uu/s² (gravité Rocket League)


def _trajectoire_cadree_vers_y(
    bx: float,
    by: float,
    bz: float,
    bvx: float,
    bvy: float,
    bvz: float,
    cible_y: float,
    marge_x: float,
    marge_z: float,
    t_max: float,
) -> bool:
    """Teste géométriquement si la trajectoire balistique de la balle croise le cadre en `y = cible_y`."""
    dy = cible_y - by
    # Vérifie que la balle avance bien vers la cible (même signe que dy)
    if dy > 0.0:
        if bvy <= 450.0:
            return False
    else:
        if bvy >= -450.0:
            return False

    t = dy / bvy
    if t <= 0.0 or t > t_max:
        return False

    x_imp = bx + bvx * t
    if abs(x_imp) > (GOAL_HALF_W + marge_x):
        return False

    # Estimation balistique verticale (avec rebond plancher z >= 93 uu)
    z_imp = bz + bvz * t - 0.5 * GRAVITE_Z * t * t
    if z_imp < 93.0:
        z_imp = 93.0
    return z_imp <= (GOAL_HEIGHT + marge_z)


@dataclass
class EtatJoueurYBot:
    """Mémoire physique minimale par agent pour saves anti-hacking et tirs cadrés ratés."""

    cd_touche: float = 0.0
    cd_save: float = 0.0
    cd_tir_rate: float = 0.0
    saves_episode: int = 0

    prev_ball_x: float = 0.0
    prev_ball_y: float = 0.0
    prev_ball_z: float = 93.15
    prev_ball_vx: float = 0.0
    prev_ball_vy: float = 0.0
    prev_ball_vz: float = 0.0

    # Suivi d'un tir cadré en cours vers la cage adverse
    tir_cadre_actif: bool = False
    tir_cadre_timer: float = 0.0


class MaRecompense(RewardFunction[AgentID, GameState, float]):
    """Récompense YBotRL v2.0.1 : But ±30, touche auto-pruned, save anti-hacking & tir cadré raté (-3)."""

    def __init__(
        self,
        dt_step: float = config.TICK_SKIP / float(common_values.TICKS_PER_SECOND),
        enregistrer_details: bool = False,
    ) -> None:
        self.dt = float(dt_step)
        self._etats: Dict[AgentID, EtatJoueurYBot] = {}
        self._actives: Dict[str, bool] = {k: True for k in config.COMPOSANTES_AUTO_PRUNING}
        self._dernier_toucheur_equipe: Optional[int] = None
        self._etat_mtime: float = 0.0
        self._dernier_check_etat: float = 0.0
        self._enregistrer_details: bool = bool(enregistrer_details)
        self.cumuls_episode: Dict[AgentID, Dict[str, float]] = {}
        self.compteurs_episode: Dict[AgentID, Dict[str, int]] = {}

    def appliquer_actives(self, actives: Optional[Dict[str, bool]]) -> None:
        """Applique explicitement un dictionnaire d'activations (évaluation et tests)."""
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
        self._dernier_toucheur_equipe = None

        if self._enregistrer_details:
            self.cumuls_episode = {
                ag: {k: 0.0 for k in config.COMPOSANTES_AUTO_PRUNING} for ag in agents
            }
            self.compteurs_episode = {
                ag: {"saves": 0, "tirs_cadres_rates": 0} for ag in agents
            }
        else:
            self.cumuls_episode = {}
            self.compteurs_episode = {}

        # Détecte si le spawn est un drill défensif (balle lancée à grande vitesse vers une cage)
        # afin qu'un vrai save dès le début d'un drill soit attribué à un tir adverse.
        bvy0 = float(initial_state.ball.linear_velocity[1])
        if bvy0 > 700.0:
            self._dernier_toucheur_equipe = common_values.BLUE_TEAM
        elif bvy0 < -700.0:
            self._dernier_toucheur_equipe = common_values.ORANGE_TEAM

        for ag in agents:
            car = initial_state.cars[ag]
            is_orange = car.team_num == common_values.ORANGE_TEAM
            ball = initial_state.inverted_ball if is_orange else initial_state.ball
            self._etats[ag] = EtatJoueurYBot(
                prev_ball_x=float(ball.position[0]),
                prev_ball_y=float(ball.position[1]),
                prev_ball_z=float(ball.position[2]),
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
        act_save = act["arreter_but"]

        # Compte les joueurs ayant touché la balle sur ce tick (distingue 50/50 simultané vs touche franche)
        toucheurs = [ag for ag in agents if state.cars[ag].ball_touches > 0]
        nb_toucheurs = len(toucheurs)
        equipe_toucheur_avant = self._dernier_toucheur_equipe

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
            cnt = (
                self.compteurs_episode.setdefault(ag, {"saves": 0, "tirs_cadres_rates": 0})
                if track_det
                else None
            )

            is_orange = car.team_num == common_values.ORANGE_TEAM
            ball = state.inverted_ball if is_orange else state.ball

            bx = float(ball.position[0])
            by = float(ball.position[1])
            bz = float(ball.position[2])
            bvx = float(ball.linear_velocity[0])
            bvy = float(ball.linear_velocity[1])
            bvz = float(ball.linear_velocity[2])
            ball_speed = math.sqrt(bvx * bvx + bvy * bvy + bvz * bvz)

            if st.cd_touche > 0.0:
                st.cd_touche = max(0.0, st.cd_touche - dt)
            if st.cd_save > 0.0:
                st.cd_save = max(0.0, st.cd_save - dt)
            if st.cd_tir_rate > 0.0:
                st.cd_tir_rate = max(0.0, st.cd_tir_rate - dt)

            a_touche = car.ball_touches > 0
            adv_a_touche = any((other != ag) and (state.cars[other].ball_touches > 0) for other in agents)

            r = 0.0

            # -----------------------------------------------------------------
            # 1. TOUCHER LA BALLE (+1.0, auto-pruned dès reward hacking)
            # -----------------------------------------------------------------
            if a_touche and st.cd_touche <= 0.0:
                st.cd_touche = config.COOLDOWN_TOUCHE_SEC
                if act_touche:
                    val = W["toucher_balle"]
                    r += val
                    if det is not None:
                        det["toucher_balle"] += val

            # -----------------------------------------------------------------
            # 2. ARRÊTER UN BUT (+5.0, quadruple verrou anti-reward-hacking)
            # -----------------------------------------------------------------
            if (
                a_touche
                and not state.goal_scored
                and st.cd_save <= 0.0
                and st.saves_episode < config.MAX_SAVES_PAR_EPISODE
                # Verrou 1 : la menace doit venir d'une touche ADVERSE (zéro auto-passe devant sa cage !)
                and equipe_toucheur_avant is not None
                and equipe_toucheur_avant != car.team_num
                # Verrou 2 : balle dans la zone défensive ET trajectoire précédente cadrée vers notre cage (-Y)
                and st.prev_ball_y < -1800.0
                and _trajectoire_cadree_vers_y(
                    st.prev_ball_x,
                    st.prev_ball_y,
                    st.prev_ball_z,
                    st.prev_ball_vx,
                    st.prev_ball_vy,
                    st.prev_ball_vz,
                    cible_y=-BACK_WALL_Y,
                    marge_x=config.MARGE_CADRE_SAVE_X_UU,
                    marge_z=config.MARGE_CADRE_SAVE_Z_UU,
                    t_max=2.5,
                )
            ):
                # Verrou 3 : dégagement effectif (ne se dirige plus vers notre cage)
                toujours_dangereux = _trajectoire_cadree_vers_y(
                    bx,
                    by,
                    bz,
                    bvx,
                    bvy,
                    bvz,
                    cible_y=-BACK_WALL_Y,
                    marge_x=config.MARGE_CADRE_SAVE_X_UU + 350.0,
                    marge_z=config.MARGE_CADRE_SAVE_Z_UU + 250.0,
                    t_max=3.0,
                )
                if (bvy > 150.0) or (not toujours_dangereux):
                    st.cd_save = config.COOLDOWN_SAVE_SEC
                    st.saves_episode += 1
                    if cnt is not None:
                        cnt["saves"] += 1
                    if act_save:
                        val = W["arreter_but"]
                        r += val
                        if det is not None:
                            det["arreter_but"] += val

            # -----------------------------------------------------------------
            # 3. TIR CADRÉ SANS MARQUER (-3.0, récompense négative permanente)
            # -----------------------------------------------------------------
            # Résolution d'un tir cadré précédemment armé par cet agent
            if st.tir_cadre_actif:
                st.tir_cadre_timer += dt
                if state.goal_scored:
                    if state.scoring_team == car.team_num:
                        # Tir cadré converti en but -> aucune pénalité !
                        st.tir_cadre_actif = False
                        st.tir_cadre_timer = 0.0
                    else:
                        # Contre-attaque éclair / but adverse après un tir raté
                        st.tir_cadre_actif = False
                        st.tir_cadre_timer = 0.0
                        if st.cd_tir_rate <= 0.0:
                            r += W["tir_cadre_rate"]
                            st.cd_tir_rate = config.COOLDOWN_TIR_RATE_SEC
                            if cnt is not None:
                                cnt["tirs_cadres_rates"] += 1
                else:
                    # Le tir a échoué si : arrêté par l'adversaire, rebond arrière (poteau/barre : bvy <= 50),
                    # ou expiration de la fenêtre sans entrer dans le but.
                    echec_tir = (
                        adv_a_touche
                        or (bvy <= 50.0)
                        or (st.tir_cadre_timer >= config.FENETRE_TIR_CADRE_SEC)
                    )
                    if echec_tir:
                        st.tir_cadre_actif = False
                        st.tir_cadre_timer = 0.0
                        if st.cd_tir_rate <= 0.0:
                            r += W["tir_cadre_rate"]
                            st.cd_tir_rate = config.COOLDOWN_TIR_RATE_SEC
                            if cnt is not None:
                                cnt["tirs_cadres_rates"] += 1

            # Armement d'un nouveau tir cadré (touche franche unique, hors 50/50 simultané)
            if (
                a_touche
                and nb_toucheurs == 1
                and not state.goal_scored
                and not st.tir_cadre_actif
                and by > -2000.0
                and ball_speed > 650.0
                and _trajectoire_cadree_vers_y(
                    bx,
                    by,
                    bz,
                    bvx,
                    bvy,
                    bvz,
                    cible_y=BACK_WALL_Y,
                    marge_x=config.MARGE_CADRE_TIR_X_UU,
                    marge_z=config.MARGE_CADRE_TIR_Z_UU,
                    t_max=config.FENETRE_TIR_CADRE_SEC,
                )
            ):
                st.tir_cadre_actif = True
                st.tir_cadre_timer = 0.0

            # -----------------------------------------------------------------
            # 4. BUT MARQUÉ (+30.0) / BUT ENCAISSÉ (-30.0) — PERSISTENT TOUJOURS
            # -----------------------------------------------------------------
            if state.goal_scored:
                if state.scoring_team == car.team_num:
                    r += W["marquer"]
                else:
                    r += W["encaisser"]

            # Mémoire état balle pour le tick suivant
            st.prev_ball_x = bx
            st.prev_ball_y = by
            st.prev_ball_z = bz
            st.prev_ball_vx = bvx
            st.prev_ball_vy = bvy
            st.prev_ball_vz = bvz

            rewards[ag] = float(r)

        # Mise à jour de la dernière équipe ayant touché la balle (si touche franche unique)
        if nb_toucheurs == 1:
            self._dernier_toucheur_equipe = state.cars[toucheurs[0]].team_num

        return rewards
