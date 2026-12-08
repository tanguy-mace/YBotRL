"""Entraînement Double Modèle en 2 Phases — YBotRL v2.0.1 (Prédicteur T+1..10s + Décision PPO).

Fonctionnement :
  - **Modèle 1 (`PredicteurTrajectoire`)** : entraîné EN PERMANENCE sur chaque batch de trajectoires PPO
    via `ProcesseurTrajectoiresV2` (sous-classe propre de `GAETrajectoryProcessor`), avec split 90/10
    par trajectoire sans fuite temporelle. Prédit balle (x, y, z) + adversaire (x, y, z) à +1s .. +10s.
  - **Phase 1** : le Modèle 2 (décisionnel) reçoit `[obs_115, zeros(60)]` (zéro impact des prédictions)
    et s'entraîne avec les récompenses classiques anti-hacking (`marquer +30`, `encaisser -30`,
    `toucher_balle +1` auto-pruned, `arreter_but +5` anti-self-pass, `tir_cadre_rate -3`).
  - **Passage automatique en Phase 2** : dès que le Modèle 1 atteint son taux de réussite cible
    dans la marge d'erreur physique (sur validation hors échantillon, confirmé de façon stable),
    `ContexteDeuxPhases.phase` bascule à `2` : les décisions et la fonction de valeur reçoivent
    désormais `[obs_115, predicteur(obs_115)]`, tandis que le Modèle 1 continue de s'entraîner en continu.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import shutil
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import numpy as np
import torch
from pydantic import JsonValue
from rlgym_learn import (
    BaseConfigModel,
    LearningCoordinator,
    LearningCoordinatorConfigModel,
    ProcessConfigModel,
    SerdeTypesModel,
)
from rlgym_learn.pyany_serde import PyAnySerdeType
from rlgym_learn_algos.ppo import (
    ActorCritic,
    ExperienceBufferConfigModel,
    GAETrajectoryProcessor,
    GAETrajectoryProcessorConfigModel,
    NumpyExperienceBuffer,
    PPOAgentController,
    PPOAgentControllerConfigModel,
    PPOAgentControllerData,
    PPOLearnerConfigModel,
    PPOMetricsLogger,
    SeparateActorCritic,
    log_actor_critic_parameter_counts,
)
from torch import device as _device
from torch import dtype as _dtype
from torch.optim import Adam, Optimizer
from torch.utils.tensorboard import SummaryWriter

import config
from adversaire_nexto import ControleurContreNexto, NextoAdversaire
from env_jeu import NB_ACTIONS, TAILLE_OBSERVATION, creer_environnement
from modele import (
    ContexteDeuxPhases,
    charger_modele,
    choisir_action,
    creer_resnet_actor_critic,
    sauvegarder_modele,
)
from predicteur import (
    EntraineurPredicteur,
    MetriquesPredicteur,
    PredicteurTrajectoire,
    ecrire_etat_phase,
)

torch.set_float32_matmul_precision("high")


def _anneal_cosinus(debut: float, fin: float, prog: float) -> float:
    p = min(1.0, max(0.0, prog))
    return fin + 0.5 * (debut - fin) * (1.0 + math.cos(math.pi * p))


def _ecrire_etat_recompenses(
    actives: Dict[str, bool],
    supprimees: Dict[str, Dict[str, Any]],
    timesteps: int = 0,
) -> None:
    """Écrit atomiquement la table des récompenses actives/supprimées dans `exports/reward_state.json`."""
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    tmp = config.CHEMIN_ETAT_RECOMPENSES.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {
                "version": config.VERSION_YBOT,
                "seuil_but": abs(float(config.RECOMPENSES["marquer"])),
                "seuil_cas_pct": float(config.SEUIL_PRUNING_CAS_PCT),
                "actives": {k: bool(actives.get(k, True)) for k in config.COMPOSANTES_AUTO_PRUNING},
                "supprimees": supprimees,
                "timesteps": int(timesteps),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp.replace(config.CHEMIN_ETAT_RECOMPENSES)


def verifier_et_elaguer_recompenses(
    actives: Dict[str, bool],
    depassement_but_pct: Dict[str, float],
    cumul_moyen: Dict[str, float],
    seuil_cas_pct: float = config.SEUIL_PRUNING_CAS_PCT,
) -> List[Tuple[str, float, float]]:
    """Supprime définitivement toute composante qui dépasse le but dans >= `seuil_cas_pct` % des cas."""
    nouvelles: List[Tuple[str, float, float]] = []
    for comp in config.COMPOSANTES_AUTO_PRUNING:
        if not actives.get(comp, True):
            continue
        pct = float(depassement_but_pct.get(comp, 0.0))
        if pct >= seuil_cas_pct:
            actives[comp] = False
            nouvelles.append((comp, pct, float(cumul_moyen.get(comp, 0.0))))
    return nouvelles


def trouver_dernier_checkpoint() -> str | None:
    """Retourne le dossier du checkpoint PPO le plus avancé (contenant `ppo_agent.json`)."""
    if not config.DOSSIER_CHECKPOINTS.exists():
        return None
    meilleur_dir: str | None = None
    meilleur_score: Tuple[int, float] = (-1, -1.0)
    for meta_path in config.DOSSIER_CHECKPOINTS.rglob("ppo_agent.json"):
        ckpt_dir = meta_path.parent
        if not (ckpt_dir / "ppo_learner").is_dir():
            continue
        ts = 0
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            ts = int(data.get("cumulative_timesteps", 0))
        except Exception:
            pass
        score = (ts, meta_path.stat().st_mtime)
        if score > meilleur_score:
            meilleur_score = score
            meilleur_dir = str(ckpt_dir)
    return meilleur_dir


def reinitialiser_artefacts_zero() -> None:
    """Purge tous les anciens modèles, historiques et checkpoints pour garantir un départ 100 % vierge."""
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    for motif in ("*.pt", "*.pt.tmp", "*.json", "*.json.tmp"):
        for f in config.DOSSIER_EXPORTS.glob(motif):
            try:
                f.unlink()
            except OSError:
                pass
    if config.DOSSIER_CHECKPOINTS.exists():
        for enfant in config.DOSSIER_CHECKPOINTS.iterdir():
            try:
                if enfant.is_dir():
                    shutil.rmtree(enfant)
                else:
                    enfant.unlink()
            except OSError:
                pass
    config.CHEMIN_HISTORIQUE.write_text("[]", encoding="utf-8")
    actives_init = {k: True for k in config.COMPOSANTES_AUTO_PRUNING}
    _ecrire_etat_recompenses(actives=actives_init, supprimees={}, timesteps=0)
    ecrire_etat_phase(phase=1, metriques=MetriquesPredicteur(phase_active=1), timesteps=0)


class ProcesseurTrajectoiresV2(GAETrajectoryProcessor):
    """Hook non intrusif sur `GAETrajectoryProcessor` pour entraîner le Modèle 1 sur chaque batch de trajectoires."""

    def __init__(self, on_trajectories: Callable[[List[Any]], None]) -> None:
        super().__init__()
        self._on_trajectories = on_trajectories

    def process_trajectories(self, trajectories: List[Any]):
        self._on_trajectories(trajectories)
        return super().process_trajectories(trajectories)


@torch.no_grad()
def evaluer_self_play(
    chemin_modele: str,
    nb_episodes: int = 20,
    actives: Dict[str, bool] | None = None,
    adversaire: str = config.ADVERSAIRE_DEFAUT,
) -> Dict[str, Any]:
    """Évalue YBot (1v1 CPU) en self-play ou contre Nexto (`beta=1.0`) et détecte tout reward hacking."""
    modele, _ = charger_modele(chemin_modele, device="cpu")
    nexto_eval: Optional[NextoAdversaire] = None
    if adversaire == "nexto":
        nexto_eval = NextoAdversaire(device="cpu", beta=config.NEXTO_BETA_EVAL)

    env = creer_environnement(render=False)
    env.reward_fn._enregistrer_details = True
    if actives is not None:
        env.reward_fn.appliquer_actives(actives)

    seuil_but = abs(float(config.RECOMPENSES["marquer"]))
    buts = 0
    buts_encaisses = 0
    ep_avec_touche = 0
    vitesses_buts: List[float] = []
    steps_totaux = 0
    steps_air = 0
    saves = 0
    tirs_cadres_rates = 0

    nb_agent_eps = 0
    depassements: Dict[str, int] = {k: 0 for k in config.COMPOSANTES_AUTO_PRUNING}
    sommes_comp: Dict[str, float] = {k: 0.0 for k in config.COMPOSANTES_AUTO_PRUNING}

    try:
        max_steps = int(config.EVAL_DUREE_MAX_EPISODE_SEC * (120.0 / config.TICK_SKIP))
        for ep_idx in range(nb_episodes):
            obs = env.reset()
            agents = sorted(obs.keys())
            a_touche_ep = False

            if nexto_eval is not None and len(agents) >= 2:
                ybot_id = agents[ep_idx % len(agents)]
                eval_agents = [ybot_id]
            else:
                ybot_id = None
                eval_agents = agents

            for _ in range(max_steps):
                if nexto_eval is not None and ybot_id is not None:
                    actions: Dict[str, np.ndarray] = {}
                    for ag in agents:
                        if ag == ybot_id:
                            actions[ag] = choisir_action(modele, obs[ag], deterministe=False)
                        else:
                            actions[ag] = nexto_eval.choisir_actions_batch([obs[ag]], beta=config.NEXTO_BETA_EVAL)[0]
                else:
                    actions = {ag: choisir_action(modele, obs[ag], deterministe=False) for ag in agents}

                obs, _, term, trunc = env.step(actions)
                st = env.state
                for ag in eval_agents:
                    car = st.cars[ag]
                    steps_totaux += 1
                    if car.ball_touches > 0:
                        a_touche_ep = True
                    if not car.on_ground and float(car.physics.position[2]) >= config.HAUTEUR_AIR_VOITURE_UU:
                        steps_air += 1
                if any(term.values()) or any(trunc.values()):
                    if st.goal_scored:
                        if ybot_id is not None:
                            if st.scoring_team == st.cars[ybot_id].team_num:
                                buts += 1
                                vitesses_buts.append(float(np.linalg.norm(st.ball.linear_velocity)) * 0.036)
                            else:
                                buts_encaisses += 1
                        else:
                            buts += 1
                            vitesses_buts.append(float(np.linalg.norm(st.ball.linear_velocity)) * 0.036)
                    break

            for ag in eval_agents:
                nb_agent_eps += 1
                cumuls = env.reward_fn.cumuls_episode.get(ag, {})
                for comp in config.COMPOSANTES_AUTO_PRUNING:
                    val = float(cumuls.get(comp, 0.0))
                    sommes_comp[comp] += val
                    if val > seuil_but:
                        depassements[comp] += 1
                cnt = env.reward_fn.compteurs_episode.get(ag, {})
                saves += int(cnt.get("saves", 0))
                tirs_cadres_rates += int(cnt.get("tirs_cadres_rates", 0))

            if a_touche_ep:
                ep_avec_touche += 1
    finally:
        env.close()

    denom = max(1, nb_agent_eps)
    return {
        "taux_buts_pct": round(100.0 * buts / max(1, nb_episodes), 1),
        "taux_encaisses_pct": round(100.0 * buts_encaisses / max(1, nb_episodes), 1),
        "taux_touches_pct": round(100.0 * ep_avec_touche / max(1, nb_episodes), 1),
        "vitesse_tir_moy_kmh": round(float(np.mean(vitesses_buts)) if vitesses_buts else 0.0, 1),
        "air_time_pct": round(100.0 * steps_air / max(1, steps_totaux), 1),
        "saves": float(saves),
        "tirs_cadres_rates": float(tirs_cadres_rates),
        "depassement_but_pct": {
            k: round(100.0 * depassements[k] / denom, 1) for k in config.COMPOSANTES_AUTO_PRUNING
        },
        "cumul_moyen_composantes": {
            k: round(sommes_comp[k] / denom, 2) for k in config.COMPOSANTES_AUTO_PRUNING
        },
    }


class SuiviYBot(PPOMetricsLogger):
    """Logger double modèle v2.0.1 : schedule cosinus, suivi Prédicteur + Phase 1/2, auto-pruning & exports."""

    def __init__(
        self,
        duree_minutes: float,
        run_name: str,
        contexte_phase: ContexteDeuxPhases,
        entraineur_pred: EntraineurPredicteur,
        reprendre: bool = False,
        adversaire: str = config.ADVERSAIRE_DEFAUT,
    ) -> None:
        super().__init__()
        self.duree_sec = max(6.0, duree_minutes * 60.0)
        self.t_debut = time.monotonic()
        self.t_dernier_export = self.t_debut
        self._premier_export_fait = False
        self.contexte_phase = contexte_phase
        self.entraineur_pred = entraineur_pred
        self.adversaire = adversaire
        self.recompenses_actives: Dict[str, bool] = {k: True for k in config.COMPOSANTES_AUTO_PRUNING}
        self.recompenses_supprimees: Dict[str, Dict[str, Any]] = {}
        self.derniers_steps = 0
        self.coordinator: LearningCoordinator | None = None
        self.controller_ref: PPOAgentController | None = None
        self.actor_ref: Any = None
        self.historique: List[dict[str, Any]] = []
        if reprendre:
            if config.CHEMIN_ETAT_RECOMPENSES.exists():
                try:
                    rs = json.loads(config.CHEMIN_ETAT_RECOMPENSES.read_text(encoding="utf-8"))
                    act = rs.get("actives")
                    if isinstance(act, dict):
                        for k in self.recompenses_actives:
                            if k in act:
                                self.recompenses_actives[k] = bool(act[k])
                    sup = rs.get("supprimees")
                    if isinstance(sup, dict):
                        self.recompenses_supprimees = dict(sup)
                    self.derniers_steps = int(rs.get("timesteps", 0))
                except Exception:
                    pass
            if config.CHEMIN_HISTORIQUE.exists():
                try:
                    hist = json.loads(config.CHEMIN_HISTORIQUE.read_text(encoding="utf-8"))
                    if isinstance(hist, list):
                        self.historique = hist
                except Exception:
                    pass
        self._writer = SummaryWriter(log_dir=str(config.DOSSIER_LOGS / run_name))

    def _appliquer_schedule(self, prog: float) -> Tuple[float, float]:
        lr = _anneal_cosinus(config.LR_DEBUT, config.LR_FIN, prog)
        ent = _anneal_cosinus(config.ENTROPY_DEBUT, config.ENTROPY_FIN, prog)
        if self.controller_ref is not None and hasattr(self.controller_ref, "learner"):
            learner = self.controller_ref.learner
            learner.config.ent_coef = ent
            for opt in learner.optimizers:
                for pg in opt.param_groups:
                    pg["lr"] = lr
        return lr, ent

    def exporter(self, etiquette: str, nb_eval: int = 20) -> None:
        if self.actor_ref is None:
            return
        ecoule_min = (time.monotonic() - self.t_debut) / 60.0
        mp = self.entraineur_pred.dernieres_metriques
        phase_cur = self.contexte_phase.phase

        sauvegarder_modele(
            self.actor_ref,
            chemin=config.CHEMIN_MODELE,
            infos={
                "version": config.VERSION_YBOT,
                "etiquette": etiquette,
                "phase": phase_cur,
                "timesteps": self.derniers_steps,
                "minutes_ecoulees": round(ecoule_min, 2),
            },
            predicteur=self.entraineur_pred.modele,
            phase=phase_cur,
        )
        self.entraineur_pred.sauvegarder_etat(timesteps=self.derniers_steps)
        ecrire_etat_phase(phase=phase_cur, metriques=mp, timesteps=self.derniers_steps)

        stats = evaluer_self_play(
            str(config.CHEMIN_MODELE),
            nb_episodes=nb_eval,
            actives=self.recompenses_actives,
            adversaire=self.adversaire,
        )

        # Auto-suppression de toute récompense qui dépasse le but (>= 30 % des cas)
        nouvelles = verifier_et_elaguer_recompenses(
            actives=self.recompenses_actives,
            depassement_but_pct=stats["depassement_but_pct"],
            cumul_moyen=stats["cumul_moyen_composantes"],
            seuil_cas_pct=config.SEUIL_PRUNING_CAS_PCT,
        )
        if nouvelles:
            seuil_but = abs(float(config.RECOMPENSES["marquer"]))
            for comp, pct, moy in nouvelles:
                self.recompenses_supprimees[comp] = {
                    "taux_depassement_pct": pct,
                    "cumul_moyen": moy,
                    "seuil_but": seuil_but,
                    "timesteps": self.derniers_steps,
                    "minutes_ecoulees": round(ecoule_min, 2),
                }
                print(
                    f"\n=== AUTO-PRUNING ANTI-FARM : '{comp}' SUPPRIMÉE DÉFINITIVEMENT "
                    f"(dépasse le but {seuil_but:.0f} dans {pct:.1f} % des cas >= {config.SEUIL_PRUNING_CAS_PCT:.0f} %, "
                    f"moy={moy:.1f} à {self.derniers_steps:,} steps) ===",
                    flush=True,
                )
            _ecrire_etat_recompenses(
                actives=self.recompenses_actives,
                supprimees=self.recompenses_supprimees,
                timesteps=self.derniers_steps,
            )

        nb_actives = sum(1 for v in self.recompenses_actives.values() if v)
        infos = {
            "version": config.VERSION_YBOT,
            "etiquette": etiquette,
            "phase": phase_cur,
            "timesteps": self.derniers_steps,
            "minutes_ecoulees": round(ecoule_min, 2),
            "pred_reussite_pct": mp.taux_reussite_pct,
            "pred_err_1s_uu": mp.err_1s_uu,
            "pred_err_5s_uu": mp.err_5s_uu,
            "pred_err_10s_uu": mp.err_10s_uu,
            "pred_loss_val": mp.loss_val,
            "recompenses_actives": dict(self.recompenses_actives),
            "recompenses_supprimees": list(self.recompenses_supprimees.keys()),
            **stats,
        }
        sauvegarder_modele(
            self.actor_ref,
            chemin=config.CHEMIN_MODELE,
            infos=infos,
            predicteur=self.entraineur_pred.modele,
            phase=phase_cur,
        )

        self.historique.append(infos)
        config.CHEMIN_HISTORIQUE.write_text(json.dumps(self.historique, indent=2), encoding="utf-8")

        self._writer.add_scalar("Eval/Taux_Buts_Pct", stats["taux_buts_pct"], self.derniers_steps)
        self._writer.add_scalar("Eval/Vitesse_But_Kmh", stats["vitesse_tir_moy_kmh"], self.derniers_steps)
        self._writer.add_scalar("Eval/Air_Time_Pct", stats["air_time_pct"], self.derniers_steps)
        self._writer.add_scalar("Eval/Saves", stats["saves"], self.derniers_steps)
        self._writer.add_scalar("Eval/Tirs_Cadres_Rates", stats["tirs_cadres_rates"], self.derniers_steps)
        self._writer.add_scalar("Eval/NbRecompensesActives", float(nb_actives), self.derniers_steps)
        self._writer.add_scalar("Phase/Active", float(phase_cur), self.derniers_steps)
        self._writer.add_scalar("Predicteur/Reussite_Pct", mp.taux_reussite_pct, self.derniers_steps)
        self._writer.add_scalar("Predicteur/Err_1s_UU", mp.err_1s_uu, self.derniers_steps)
        self._writer.add_scalar("Predicteur/Err_5s_UU", mp.err_5s_uu, self.derniers_steps)
        self._writer.add_scalar("Predicteur/Err_10s_UU", mp.err_10s_uu, self.derniers_steps)
        for comp in config.COMPOSANTES_AUTO_PRUNING:
            self._writer.add_scalar(f"RewardActive/{comp}", 1.0 if self.recompenses_actives[comp] else 0.0, self.derniers_steps)
            self._writer.add_scalar(f"RewardOverGoalPct/{comp}", float(stats["depassement_but_pct"].get(comp, 0.0)), self.derniers_steps)
        self._writer.flush()

        pruned_txt = ",".join(self.recompenses_supprimees.keys()) if self.recompenses_supprimees else "aucune"
        enc_txt = f" | Encaissés: {stats['taux_encaisses_pct']:.1f}%" if self.adversaire == "nexto" else ""
        print(
            f"\n>>> [{etiquette} | {ecoule_min:.1f} min | {self.derniers_steps:,} steps] "
            f"Buts: {stats['taux_buts_pct']:.1f}% | Touches: {stats['taux_touches_pct']:.1f}% | "
            f"Tir moy: {stats['vitesse_tir_moy_kmh']:.1f} km/h{enc_txt} | Phase: {phase_cur} | "
            f"Pred: {mp.taux_reussite_pct:.1f}% (1s={mp.err_1s_uu:.0f}uu, 5s={mp.err_5s_uu:.0f}uu, 10s={mp.err_10s_uu:.0f}uu) | "
            f"Saves: {int(stats['saves'])} | TirsRatés: {int(stats['tirs_cadres_rates'])} | "
            f"RewActives: {nb_actives}/{len(config.COMPOSANTES_AUTO_PRUNING)} (suppr: {pruned_txt})",
            flush=True,
        )

    def collect_agent_metrics(self, data: PPOAgentControllerData[Any]) -> None:
        super().collect_agent_metrics(data)
        self.derniers_steps = int(data.cumulative_timesteps)

    def report_metrics(self) -> None:
        metrics = self.get_metrics()
        ecoule = time.monotonic() - self.t_debut
        restant = max(0.0, self.duree_sec - ecoule)
        prog = min(1.0, max(0.0, ecoule / self.duree_sec))
        lr_cur, ent_cur = self._appliquer_schedule(prog)
        mp = self.entraineur_pred.dernieres_metriques

        for groupe, contenu in metrics.items():
            if isinstance(contenu, dict):
                for cle, val in contenu.items():
                    if isinstance(val, (int, float, np.number)):
                        self._writer.add_scalar(f"{groupe}/{cle}", float(val), self.derniers_steps)
        self._writer.add_scalar("Schedule/LR", lr_cur, self.derniers_steps)
        self._writer.add_scalar("Schedule/EntropyCoef", ent_cur, self.derniers_steps)
        self._writer.add_scalar("Predicteur/Loss_Train", mp.loss_train, self.derniers_steps)
        self._writer.add_scalar("Predicteur/Loss_Val", mp.loss_val, self.derniers_steps)
        self._writer.add_scalar("Predicteur/Reussite_Pct", mp.taux_reussite_pct, self.derniers_steps)
        self._writer.add_scalar("Phase/Active", float(self.contexte_phase.phase), self.derniers_steps)
        self._writer.flush()

        timing = metrics.get("Timing", {})
        ppo = metrics.get("PPO Metrics", {})
        sps = float(timing.get("Overall Steps per Second", 0.0))
        ret_ep = float(ppo.get("Average Undiscounted Episodic Return", 0.0))
        ent = float(ppo.get("Actor Entropy", 0.0))

        print(
            f"[{ecoule / 60.0:5.1f}/{self.duree_sec / 60.0:.1f} min | {prog * 100:4.1f}% | reste {restant / 60.0:4.1f}m] "
            f"steps={self.derniers_steps:>10,} | SPS={sps:>7,.0f} | return_ep={ret_ep:>7.2f} | "
            f"entropie={ent:.2f} | P{self.contexte_phase.phase} | "
            f"pred={mp.taux_reussite_pct:4.1f}% (1s:{mp.err_1s_uu:4.0f}uu)",
            flush=True,
        )

        delai_export_sec = 60.0 if not self._premier_export_fait else config.EXPORT_TOUTES_LES_MINUTES * 60.0
        if time.monotonic() - self.t_dernier_export >= delai_export_sec:
            self.t_dernier_export = time.monotonic()
            self._premier_export_fait = True
            self.exporter("Checkpoint", nb_eval=20)

        if ecoule >= self.duree_sec and self.coordinator is not None:
            print(f"\nDurée cible ({self.duree_sec / 60.0:.1f} min) atteinte — arrêt propre...", flush=True)
            self.coordinator.config.base_config.timestep_limit = self.coordinator.cumulative_timesteps

    def close(self) -> None:
        self._writer.close()


def entrainer(
    nb_arenes: int,
    duree_minutes: float,
    run_name: str,
    reprendre: bool = False,
    adversaire: str = config.ADVERSAIRE_DEFAUT,
    phase_forcee: int | None = None,
) -> None:
    """Lance YBot v2.0.1 (Prédicteur T+1..10s permanent + Décision PPO en 2 phases, contre Nexto ou Self-Play)."""
    ckpt_load: str | None = None
    if reprendre:
        ckpt_load = trouver_dernier_checkpoint()
        if ckpt_load is None:
            print("[AVERTISSEMENT] --reprendre demandé mais aucun checkpoint trouvé -> départ de zéro.", flush=True)
            reprendre = False
            reinitialiser_artefacts_zero()
        else:
            print(f"[REPRISE] Chargement du checkpoint PPO : {ckpt_load}", flush=True)
    else:
        reinitialiser_artefacts_zero()

    seed = int(time.time_ns() % (2**31 - 1))
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    # --- Modèle 1 : Prédicteur de trajectoires futures (T+1s .. T+10s) ---
    predicteur = PredicteurTrajectoire(
        taille_entree=TAILLE_OBSERVATION,
        nb_checkpoints=config.NB_CHECKPOINTS_PRED,
        dim=config.PRED_DIM,
        nb_blocs=config.PRED_BLOCS,
    ).to(device)
    entraineur_pred = EntraineurPredicteur(modele=predicteur, device=device, phase_initiale=1)
    if reprendre and entraineur_pred.charger_etat():
        print(
            f"[REPRISE] Prédicteur restauré (phase={entraineur_pred.phase}, maj={entraineur_pred.nb_mises_a_jour})",
            flush=True,
        )

    if phase_forcee is not None and phase_forcee != entraineur_pred.phase:
        ancienne = entraineur_pred.phase
        entraineur_pred.phase = int(phase_forcee)
        print(
            f"[PHASE {phase_forcee}] Bascule explicite Phase {ancienne} -> Phase {phase_forcee} "
            f"(poids & optimiseur du prédicteur conservés, maj={entraineur_pred.nb_mises_a_jour})",
            flush=True,
        )

    contexte_phase = ContexteDeuxPhases(predicteur=predicteur, phase=entraineur_pred.phase)
    suivi = SuiviYBot(
        duree_minutes=duree_minutes,
        run_name=run_name,
        contexte_phase=contexte_phase,
        entraineur_pred=entraineur_pred,
        reprendre=reprendre,
        adversaire=adversaire,
    )
    if phase_forcee is not None:
        entraineur_pred.sauvegarder_etat(timesteps=suivi.derniers_steps)
        ecrire_etat_phase(
            phase=contexte_phase.phase,
            metriques=MetriquesPredicteur(phase_active=contexte_phase.phase),
            timesteps=suivi.derniers_steps,
        )

    def on_trajectories(trajectoires: List[Any]) -> None:
        """Exécuté à chaque itération PPO : entraîne le Modèle 1 en permanence et vérifie la bascule Phase 1 -> 2."""
        ts_cur = int(suivi.controller_ref.cumulative_timesteps) if suivi.controller_ref is not None else suivi.derniers_steps
        mp = entraineur_pred.entrainer_sur_trajectoires(trajectoires, timesteps_actuels=ts_cur)
        if mp.bascule_phase2 and contexte_phase.phase < 2:
            contexte_phase.phase = 2
            ecrire_etat_phase(phase=2, metriques=mp, timesteps=ts_cur)
            entraineur_pred.sauvegarder_etat(timesteps=ts_cur)
            print(
                f"\n================================================================================\n"
                f"=== PASSAGE AUTOMATIQUE EN PHASE 2 à {ts_cur:,} steps ! ===\n"
                f"  Prédicteur validé : réussite={mp.taux_reussite_pct:.1f}% (>= {config.PRED_SEUIL_REUSSITE_PCT:.0f}%), "
                f"err_1s={mp.err_1s_uu:.0f} uu, err_5s={mp.err_5s_uu:.0f} uu, err_10s={mp.err_10s_uu:.0f} uu.\n"
                f"  Le modèle décisionnel (Actor + Critic) intègre désormais les prévisions T+1..10s\n"
                f"  en plus des 115 données du jeu, tandis que le prédicteur continue de s'entraîner.\n"
                f"================================================================================\n",
                flush=True,
            )

    def creer_reseaux(
        obs_space: tuple[str, int],
        action_space: tuple[str, int],
        dtype: _dtype,
        dev: _device,
        agent_controller: str | None,
    ) -> ActorCritic[str, np.ndarray, np.ndarray]:
        actor, critic = creer_resnet_actor_critic(
            obs_space[1],
            action_space[1],
            dtype,
            dev,
            contexte=contexte_phase,
            taille_prediction=config.TAILLE_PREDICTION,
        )
        suivi.actor_ref = actor
        if not reprendre:
            sauvegarder_modele(
                actor,
                chemin=config.CHEMIN_MODELE,
                infos={"version": config.VERSION_YBOT, "etiquette": "Départ zéro (Phase 1)", "phase": 1, "timesteps": 0, "minutes_ecoulees": 0.0},
                predicteur=predicteur,
                phase=1,
            )
        log_actor_critic_parameter_counts(actor, critic, agent_controller)
        return SeparateActorCritic(actor, critic)

    def creer_optimiseurs(
        actor_critic: ActorCritic[str, np.ndarray, np.ndarray],
        kwargs_opt: dict[str, dict[str, JsonValue]],
        agent_controller: str | None,
    ) -> list[Optimizer]:
        ac = cast(SeparateActorCritic[str, np.ndarray, np.ndarray], actor_critic)
        return [
            Adam(ac.actor.parameters(), **kwargs_opt["actor"]),  # type: ignore[arg-type]
            Adam(ac.critic.parameters(), **kwargs_opt["critic"]),  # type: ignore[arg-type]
        ]

    cfg_learn = LearningCoordinatorConfigModel(
        base_config=BaseConfigModel(
            serde_types=SerdeTypesModel(
                agent_id_serde_type=PyAnySerdeType.STRING(),
                action_serde_type=PyAnySerdeType.NUMPY(np.int64),
                obs_serde_type=PyAnySerdeType.NUMPY(np.float32),
                reward_serde_type=PyAnySerdeType.FLOAT(),
                obs_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
                action_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
            ),
            random_seed=seed,
            timestep_limit=1_000_000_000_000,
        ),
        process_config=ProcessConfigModel(
            n_proc=nb_arenes,
            min_frac_process_responses_per_collection=0.45,
        ),
        agent_controller_config=PPOAgentControllerConfigModel(
            run_name=run_name,
            run_suffix="",
            random_seed=seed,
            timesteps_per_iteration=config.TIMESTEPS_PAR_ITERATION,
            save_every_ts=config.SAVE_CHECKPOINT_EVERY_TS,
            checkpoint_load_folder=ckpt_load,
            learner_config=PPOLearnerConfigModel(
                n_epochs=config.EPOCHS_PPO,
                batch_size=config.BATCH_SIZE,
                n_minibatches=config.NB_MINIBATCHES,
                ent_coef=config.ENTROPY_DEBUT,
                cudnn_benchmark_mode=True,
                optimizer_named_parameter_group_kwargs={
                    "actor": {"lr": config.LR_DEBUT},
                    "critic": {"lr": config.LR_DEBUT},
                },
                device=device_str,  # type: ignore[arg-type]
            ),
            experience_buffer_config=ExperienceBufferConfigModel(
                max_size=config.TAILLE_BUFFER,
                trajectory_processor_config=GAETrajectoryProcessorConfigModel(
                    gamma=config.GAE_GAMMA,
                    lmbda=config.GAE_LAMBDA,
                    reward_clip=config.REWARD_CLIP,
                ),
                device="cpu",  # type: ignore[arg-type]
            ),
        ),
        agent_controller_save_folder=str(config.DOSSIER_CHECKPOINTS),
    )

    n_pred_params = sum(p.numel() for p in predicteur.parameters())
    mode_txt = f"reprise checkpoint {ckpt_load}" if reprendre else "départ garanti de zéro"
    adv_txt = f"Nexto GPU batché (beta={config.NEXTO_BETA_TRAIN}, Bleu/Orange alternés)" if adversaire == "nexto" else "Self-Play 1v1"
    print(
        f"=== YBot v{config.VERSION_YBOT} | Double Modèle 2 Phases vs {adv_txt} (TICK_SKIP={config.TICK_SKIP}) ===\n"
        f"  Durée       : {duree_minutes / 60.0:.2f} h ({duree_minutes:.1f} min) | Phase initiale : {contexte_phase.phase}\n"
        f"  Arènes      : {nb_arenes} matchs 1v1 ({nb_arenes * 2} voitures) | Device : {device_str}\n"
        f"  Adversaire  : {adv_txt}\n"
        f"  Modèle 1    : Prédicteur 115D -> 60D (10×1s balle+adv, {n_pred_params:,} params, entraînement PERMANENT)\n"
        f"  Modèle 2    : Décision 175D (115D + 60D neutre en P1 / prédictions en P2) -> {NB_ACTIONS} actions\n"
        f"  Bascule P2  : réussite >= {config.PRED_SEUIL_REUSSITE_PCT:.0f}% & err_1s <= {config.PRED_SEUIL_ERR_1S_MAX_UU:.0f} uu "
        f"({config.PRED_VALIDATIONS_CONSECUTIVES}× consécutives après {config.PRED_MIN_STEPS_PHASE1:,} steps)\n"
        f"  Récompenses : But ±30 | Save +5 (anti-self-pass, max 2/ép) | Touche +1 (auto-pruned) | Tir cadré raté -3\n"
        f"  Export 3D   : {config.CHEMIN_MODELE} ({mode_txt})\n",
        flush=True,
    )

    ppo_controller = PPOAgentController(
        actor_critic_factory=creer_reseaux,
        optimizers_factory=creer_optimiseurs,
        experience_buffer=NumpyExperienceBuffer(ProcesseurTrajectoiresV2(on_trajectories)),
        metrics_logger=suivi,
        obs_standardizer=None,
    )
    suivi.controller_ref = ppo_controller

    if adversaire == "nexto":
        nexto_adv = NextoAdversaire(device=device, beta=config.NEXTO_BETA_TRAIN)
        agent_controller: Any = ControleurContreNexto(ppo_controller=ppo_controller, nexto=nexto_adv)
    else:
        agent_controller = ppo_controller

    coordinator = LearningCoordinator(
        creer_environnement,
        agent_controller=agent_controller,
        config=cfg_learn,
    )
    suivi.coordinator = coordinator

    try:
        coordinator.start()
    finally:
        suivi.exporter("FIN DE SESSION", nb_eval=16)
        suivi.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YBot v2.0.1 — Double Modèle 2 Phases (Prédicteur T+1..10s + Décision PPO)")
    parser.add_argument("--n-proc", type=int, default=config.NB_ARENES_DEFAUT, help="Cœurs CPU alloués (x2.0 en arènes, max 32)")
    parser.add_argument("--exact-proc", action="store_true", help="Utilise --n-proc comme nombre exact d'arènes")
    parser.add_argument("--minutes", type=float, default=config.DUREE_MINUTES_DEFAUT, help="Durée totale en minutes")
    parser.add_argument("--heures", type=float, default=None, help="Durée totale en heures (remplace --minutes)")
    parser.add_argument("--run-name", type=str, default="ybot_v2", help="Nom de la session")
    parser.add_argument("--reprendre", action="store_true", help="Reprend depuis le dernier checkpoint PPO + Prédicteur")
    parser.add_argument("--adversaire", choices=["nexto", "self_play"], default=config.ADVERSAIRE_DEFAUT, help="Adversaire : nexto (défaut) ou self_play")
    parser.add_argument("--phase", type=int, choices=[1, 2], default=None, help="Force la phase initiale (1 ou 2) ; par défaut auto / restaurée")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    duree_minutes = args.heures * 60.0 if args.heures is not None else args.minutes
    nb_arenes = args.n_proc if args.exact_proc else min(config.MAX_ARENES, max(args.n_proc, int(round(args.n_proc * config.MULTIPLICATEUR_ARENES))))
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    entrainer(
        nb_arenes=nb_arenes,
        duree_minutes=duree_minutes,
        run_name=args.run_name,
        reprendre=args.reprendre,
        adversaire=args.adversaire,
        phase_forcee=args.phase,
    )


if __name__ == "__main__":
    main()
