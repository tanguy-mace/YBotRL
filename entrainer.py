"""Entraînement PPO 1v1 Self-Play Haute Vitesse pour YBot (~1 M params total, TICK_SKIP=6, 20 Hz).

Optimisations de débit pour viser 25 000 - 30 000 SPS sur Ryzen 7 5700X + RTX 5060 Blackwell :
  - ResNet-MLP compact (~1,02 M paramètres AU TOTAL : 525k Actor + 494k Critic, dim=336 aligné 16).
  - Tensor Cores BF16 + TF32 (`torch.set_float32_matmul_precision("high")`) + logits directs.
  - Inférence 100 % batchée en 1 seul appel GPU par step (`PPOAgentController` natif, `min_frac=0.70`).
  - Purge automatique + export immédiat du modèle vierge (step 0) -> vrai départ de zéro garanti.
  - Compatible RL Forge (`--n-proc`, `--minutes`, `--run-name`) & sessions multi-jours (`timestep_limit=1T`).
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
from typing import Any, Dict, List, Tuple, cast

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
from env_jeu import NB_ACTIONS, TAILLE_OBSERVATION, creer_environnement
from modele import (
    charger_modele,
    choisir_action,
    creer_resnet_actor_critic,
    sauvegarder_modele,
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
    """Supprime définitivement toute composante qui dépasse le but dans >= `seuil_cas_pct` % des cas.

    Modifie `actives` en place et retourne la liste des nouvelles composantes supprimées :
    `[(nom_composante, taux_depassement_pct, cumul_moyen), ...]`.
    """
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
    """Retourne le dossier du checkpoint PPO le plus avancé (celui contenant `ppo_agent.json`)."""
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


@torch.no_grad()
def evaluer_self_play(
    chemin_modele: str,
    nb_episodes: int = 20,
    actives: Dict[str, bool] | None = None,
) -> Dict[str, Any]:
    """Évalue le modèle en 1v1 sur CPU (0 Mo VRAM) et détecte chaque récompense qui dépasse un but."""
    modele, _ = charger_modele(chemin_modele, device="cpu")
    env = creer_environnement(render=False)
    env.reward_fn._enregistrer_details = True
    if actives is not None:
        env.reward_fn.appliquer_actives(actives)

    seuil_but = abs(float(config.RECOMPENSES["marquer"]))
    buts = 0
    ep_avec_touche = 0
    vitesses_buts: List[float] = []
    vitesses_touches: List[float] = []
    somme_vit_voiture_kmh = 0.0
    steps_totaux = 0
    steps_air = 0

    nb_agent_eps = 0
    depassements: Dict[str, int] = {k: 0 for k in config.COMPOSANTES_AUTO_PRUNING}
    sommes_comp: Dict[str, float] = {k: 0.0 for k in config.COMPOSANTES_AUTO_PRUNING}

    try:
        max_steps = int(config.EVAL_DUREE_MAX_EPISODE_SEC * (120.0 / config.TICK_SKIP))
        for _ in range(nb_episodes):
            obs = env.reset()
            agents = sorted(obs.keys())
            a_touche_ep = False
            prev_bvel = np.asarray(env.state.ball.linear_velocity, dtype=np.float32).copy()
            for _ in range(max_steps):
                # Politique stochastique = comportement réel collecté par PPO (détecte fidèlement le farming)
                actions = {ag: choisir_action(modele, obs[ag], deterministe=False) for ag in agents}
                obs, _, term, trunc = env.step(actions)
                st = env.state
                cur_bvel = np.asarray(st.ball.linear_velocity, dtype=np.float32)
                delta_b_kmh = float(np.linalg.norm(cur_bvel - prev_bvel)) * 0.036
                prev_bvel = cur_bvel.copy()
                for ag in agents:
                    car = st.cars[ag]
                    steps_totaux += 1
                    somme_vit_voiture_kmh += float(np.linalg.norm(car.physics.linear_velocity)) * 0.036
                    if car.ball_touches > 0:
                        a_touche_ep = True
                        vitesses_touches.append(delta_b_kmh)
                    if not car.on_ground and float(car.physics.position[2]) >= config.HAUTEUR_AIR_VOITURE_UU:
                        steps_air += 1
                if any(term.values()) or any(trunc.values()):
                    if st.goal_scored:
                        buts += 1
                        vitesses_buts.append(float(np.linalg.norm(st.ball.linear_velocity)) * 0.036)
                    break

            # Bilan par agent-épisode pour chaque composante active : dépasse-t-elle la valeur d'un but ?
            for ag in agents:
                nb_agent_eps += 1
                cumuls = env.reward_fn.cumuls_episode.get(ag, {})
                for comp in config.COMPOSANTES_AUTO_PRUNING:
                    val = float(cumuls.get(comp, 0.0))
                    sommes_comp[comp] += val
                    if val > seuil_but:
                        depassements[comp] += 1

            if a_touche_ep:
                ep_avec_touche += 1
    finally:
        env.close()

    denom = max(1, nb_agent_eps)
    return {
        "taux_buts_pct": round(100.0 * buts / max(1, nb_episodes), 1),
        "taux_touches_pct": round(100.0 * ep_avec_touche / max(1, nb_episodes), 1),
        "vitesse_tir_moy_kmh": round(float(np.mean(vitesses_buts)) if vitesses_buts else 0.0, 1),
        "vitesse_touche_moy_kmh": round(float(np.mean(vitesses_touches)) if vitesses_touches else 0.0, 1),
        "vitesse_voiture_moy_kmh": round(somme_vit_voiture_kmh / max(1, steps_totaux), 1),
        "air_time_pct": round(100.0 * steps_air / max(1, steps_totaux), 1),
        "depassement_but_pct": {
            k: round(100.0 * depassements[k] / denom, 1) for k in config.COMPOSANTES_AUTO_PRUNING
        },
        "cumul_moyen_composantes": {
            k: round(sommes_comp[k] / denom, 2) for k in config.COMPOSANTES_AUTO_PRUNING
        },
    }


class SuiviYBot(PPOMetricsLogger):
    """Logger PPO haute performance : schedule cosinus, auto-pruning anti-reward-hacking & exports live."""

    def __init__(self, duree_minutes: float, run_name: str, reprendre: bool = False) -> None:
        super().__init__()
        self.duree_sec = max(6.0, duree_minutes * 60.0)
        self.t_debut = time.monotonic()
        self.t_dernier_export = self.t_debut
        self._premier_export_fait = False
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
        sauvegarder_modele(
            self.actor_ref,
            chemin=config.CHEMIN_MODELE,
            infos={"etiquette": etiquette, "timesteps": self.derniers_steps, "minutes_ecoulees": round(ecoule_min, 2)},
        )
        stats = evaluer_self_play(
            str(config.CHEMIN_MODELE),
            nb_episodes=nb_eval,
            actives=self.recompenses_actives,
        )

        # Auto-suppression de toute récompense qui dépasse le but (>= 30 % des épisodes-agents)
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
            "etiquette": etiquette,
            "timesteps": self.derniers_steps,
            "minutes_ecoulees": round(ecoule_min, 2),
            "recompenses_actives": dict(self.recompenses_actives),
            "recompenses_supprimees": list(self.recompenses_supprimees.keys()),
            **stats,
        }
        sauvegarder_modele(self.actor_ref, chemin=config.CHEMIN_MODELE, infos=infos)

        self.historique.append(infos)
        config.CHEMIN_HISTORIQUE.write_text(json.dumps(self.historique, indent=2), encoding="utf-8")

        self._writer.add_scalar("Eval/Taux_Buts_Pct", stats["taux_buts_pct"], self.derniers_steps)
        self._writer.add_scalar("Eval/Vitesse_But_Kmh", stats["vitesse_tir_moy_kmh"], self.derniers_steps)
        self._writer.add_scalar("Eval/Vitesse_Touche_Kmh", stats["vitesse_touche_moy_kmh"], self.derniers_steps)
        self._writer.add_scalar("Eval/Vitesse_Voiture_Kmh", stats["vitesse_voiture_moy_kmh"], self.derniers_steps)
        self._writer.add_scalar("Eval/Air_Time_Pct", stats["air_time_pct"], self.derniers_steps)
        self._writer.add_scalar("Eval/NbRecompensesActives", float(nb_actives), self.derniers_steps)
        for comp in config.COMPOSANTES_AUTO_PRUNING:
            self._writer.add_scalar(f"RewardActive/{comp}", 1.0 if self.recompenses_actives[comp] else 0.0, self.derniers_steps)
            self._writer.add_scalar(f"RewardOverGoalPct/{comp}", float(stats["depassement_but_pct"].get(comp, 0.0)), self.derniers_steps)
        self._writer.flush()

        pruned_txt = ",".join(self.recompenses_supprimees.keys()) if self.recompenses_supprimees else "aucune"
        print(
            f"\n>>> [{etiquette} | {ecoule_min:.1f} min | {self.derniers_steps:,} steps] "
            f"Buts: {stats['taux_buts_pct']:.1f}% | Touches: {stats['taux_touches_pct']:.1f}% | "
            f"Tir moy: {stats['vitesse_tir_moy_kmh']:.1f} km/h | Impulsion: {stats['vitesse_touche_moy_kmh']:.1f} km/h | "
            f"VitCar: {stats['vitesse_voiture_moy_kmh']:.1f} km/h | Air: {stats['air_time_pct']:.1f}% | "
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

        for groupe, contenu in metrics.items():
            if isinstance(contenu, dict):
                for cle, val in contenu.items():
                    if isinstance(val, (int, float, np.number)):
                        self._writer.add_scalar(f"{groupe}/{cle}", float(val), self.derniers_steps)
        self._writer.add_scalar("Schedule/LR", lr_cur, self.derniers_steps)
        self._writer.add_scalar("Schedule/EntropyCoef", ent_cur, self.derniers_steps)
        self._writer.flush()

        timing = metrics.get("Timing", {})
        ppo = metrics.get("PPO Metrics", {})
        sps = float(timing.get("Overall Steps per Second", 0.0))
        ret_ep = float(ppo.get("Average Undiscounted Episodic Return", 0.0))
        ent = float(ppo.get("Actor Entropy", 0.0))

        print(
            f"[{ecoule / 60.0:5.1f}/{self.duree_sec / 60.0:.1f} min | {prog * 100:4.1f}% | reste {restant / 60.0:4.1f}m] "
            f"steps={self.derniers_steps:>10,} | SPS={sps:>7,.0f} | return_ep={ret_ep:>7.2f} | "
            f"entropie={ent:.2f} | lr={lr_cur:.1e}",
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


def entrainer(nb_arenes: int, duree_minutes: float, run_name: str, reprendre: bool = False) -> None:
    """Lance YBot (de zéro par défaut, ou reprise exacte du dernier checkpoint avec `--reprendre`)."""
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
    suivi = SuiviYBot(duree_minutes=duree_minutes, run_name=run_name, reprendre=reprendre)

    def creer_reseaux(
        obs_space: tuple[str, int],
        action_space: tuple[str, int],
        dtype: _dtype,
        device: _device,
        agent_controller: str | None,
    ) -> ActorCritic[str, np.ndarray, np.ndarray]:
        actor, critic = creer_resnet_actor_critic(obs_space[1], action_space[1], dtype, device)
        suivi.actor_ref = actor
        if not reprendre:
            # Export immédiat du modèle vierge (step 0) uniquement lors d'un vrai départ de zéro
            sauvegarder_modele(
                actor,
                chemin=config.CHEMIN_MODELE,
                infos={"etiquette": "Départ zéro (step 0)", "timesteps": 0, "minutes_ecoulees": 0.0},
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

    mode_txt = f"reprise checkpoint {ckpt_load}" if reprendre else "départ garanti de zéro"
    print(
        f"=== YBot v1.1.1 | 1v1 Self-Play Minimaliste Anti-Hacking (~1 M params, TICK_SKIP={config.TICK_SKIP} / {120 // config.TICK_SKIP} Hz) ===\n"
        f"  Durée      : {duree_minutes / 60.0:.2f} h ({duree_minutes:.1f} min)\n"
        f"  Arènes     : {nb_arenes} matchs 1v1 ({nb_arenes * 2} voitures) | Device : {device_str} (BF16={config.USE_BF16_AMP})\n"
        f"  Réseau     : ResNet-MLP {TAILLE_OBSERVATION}D -> {config.RESNET_BLOCS}×Bloc({config.RESNET_DIM}) (~1.02 M params total) -> {NB_ACTIONS} actions\n"
        f"  PPO / GAE  : gamma={config.GAE_GAMMA}, batch={config.BATCH_SIZE:,}, epochs={config.EPOCHS_PPO}, minibatches={config.NB_MINIBATCHES}\n"
        f"  Récompenses: But ±30 (persiste toujours) + touche pure (+1, auto-pruned) + impulsion contact (<=+2) + vitesse centrée & vers balle\n"
        f"  Export 3D  : {config.CHEMIN_MODELE} ({mode_txt})\n",
        flush=True,
    )

    controller = PPOAgentController(
        actor_critic_factory=creer_reseaux,
        optimizers_factory=creer_optimiseurs,
        experience_buffer=NumpyExperienceBuffer(GAETrajectoryProcessor()),
        metrics_logger=suivi,
        obs_standardizer=None,
    )
    suivi.controller_ref = controller

    coordinator = LearningCoordinator(
        creer_environnement,
        agent_controller=controller,
        config=cfg_learn,
    )
    suivi.coordinator = coordinator

    try:
        coordinator.start()
    finally:
        suivi.exporter("FIN DE SESSION", nb_eval=16)
        suivi.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YBot — 1v1 Freestyle Haute Vitesse (~1 M params, TICK_SKIP=6)")
    parser.add_argument("--n-proc", type=int, default=config.NB_ARENES_DEFAUT, help="Cœurs CPU alloués (multipliés x2.0 en arènes, max 32)")
    parser.add_argument("--exact-proc", action="store_true", help="Utilise --n-proc comme nombre exact d'arènes sans multiplicateur")
    parser.add_argument("--minutes", type=float, default=config.DUREE_MINUTES_DEFAUT, help="Durée totale en minutes")
    parser.add_argument("--heures", type=float, default=None, help="Durée totale en heures (remplace --minutes)")
    parser.add_argument("--run-name", type=str, default="ybot_1v1", help="Nom de la session")
    parser.add_argument("--reprendre", action="store_true", help="Reprend depuis le dernier checkpoint PPO sans purger")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    duree_minutes = args.heures * 60.0 if args.heures is not None else args.minutes
    nb_arenes = args.n_proc if args.exact_proc else min(config.MAX_ARENES, max(args.n_proc, int(round(args.n_proc * config.MULTIPLICATEUR_ARENES))))
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    entrainer(nb_arenes=nb_arenes, duree_minutes=duree_minutes, run_name=args.run_name, reprendre=args.reprendre)


if __name__ == "__main__":
    main()
