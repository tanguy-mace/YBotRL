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


def _ecrire_etat_recompenses(toucher_balle_actif: bool, taux_buts_pct: float = 0.0, timesteps: int = 0) -> None:
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    tmp = config.CHEMIN_ETAT_RECOMPENSES.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {
                "toucher_balle_actif": bool(toucher_balle_actif),
                "taux_buts_declencheur_pct": round(float(taux_buts_pct), 1),
                "timesteps": int(timesteps),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp.replace(config.CHEMIN_ETAT_RECOMPENSES)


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
    _ecrire_etat_recompenses(toucher_balle_actif=True, taux_buts_pct=0.0, timesteps=0)


@torch.no_grad()
def evaluer_self_play(chemin_modele: str, nb_episodes: int = 12) -> Dict[str, float]:
    """Évalue rapidement le modèle en 1v1 sur CPU (0 Mo VRAM) et suit buts, air-time et mécaniques."""
    modele, _ = charger_modele(chemin_modele, device="cpu")
    env = creer_environnement(render=False)

    buts = 0
    ep_avec_touche = 0
    vitesses_buts: List[float] = []
    steps_totaux = 0
    steps_air = 0
    wavedashes = 0
    ceil_resets = 0
    ball_resets = 0
    saves = 0

    try:
        for _ in range(nb_episodes):
            obs = env.reset()
            agents = sorted(obs.keys())
            a_touche_ep = False
            max_steps = int(12.0 * (120.0 / config.TICK_SKIP))
            for _ in range(max_steps):
                actions = {ag: choisir_action(modele, obs[ag], deterministe=True) for ag in agents}
                obs, rews, term, trunc = env.step(actions)
                st = env.state
                for ag in agents:
                    car = st.cars[ag]
                    steps_totaux += 1
                    if car.ball_touches > 0:
                        a_touche_ep = True
                    if not car.on_ground and float(car.physics.position[2]) >= config.HAUTEUR_AIR_VOITURE_UU:
                        steps_air += 1
                    # Compte les événements majeurs via l'état interne de MaRecompense
                    r_val = float(rews.get(ag, 0.0))
                    if not st.goal_scored:
                        e = env.reward_fn._etats.get(ag)
                        if e is not None:
                            if e.cd_wavedash >= config.COOLDOWN_WAVEDASH_SEC - 1e-3:
                                wavedashes += 1
                            if e.cd_reset_plafond >= config.COOLDOWN_RESET_PLAFOND_SEC - 1e-3:
                                ceil_resets += 1
                            if e.cd_reset_balle >= config.COOLDOWN_RESET_BALLE_SEC - 1e-3:
                                ball_resets += 1
                            if e.cd_save >= config.COOLDOWN_SAVE_SEC - 1e-3:
                                saves += 1
                        _ = r_val
                if any(term.values()) or any(trunc.values()):
                    if st.goal_scored:
                        buts += 1
                        vitesses_buts.append(float(np.linalg.norm(st.ball.linear_velocity)) * 0.036)
                    break
            if a_touche_ep:
                ep_avec_touche += 1
    finally:
        env.close()

    return {
        "taux_buts_pct": round(100.0 * buts / max(1, nb_episodes), 1),
        "taux_touches_pct": round(100.0 * ep_avec_touche / max(1, nb_episodes), 1),
        "vitesse_tir_moy_kmh": round(float(np.mean(vitesses_buts)) if vitesses_buts else 0.0, 1),
        "air_time_pct": round(100.0 * steps_air / max(1, steps_totaux), 1),
        "wavedashes": float(wavedashes),
        "ceil_resets": float(ceil_resets),
        "ball_resets": float(ball_resets),
        "saves": float(saves),
    }


class SuiviYBot(PPOMetricsLogger):
    """Logger PPO haute performance : schedule cosinus LR/Entropie, exports live et arrêt propre."""

    def __init__(self, duree_minutes: float, run_name: str) -> None:
        super().__init__()
        self.duree_sec = max(6.0, duree_minutes * 60.0)
        self.t_debut = time.monotonic()
        self.t_dernier_export = self.t_debut
        self._premier_export_fait = False
        self.toucher_balle_actif = True
        self.derniers_steps = 0
        self.coordinator: LearningCoordinator | None = None
        self.controller_ref: PPOAgentController | None = None
        self.actor_ref: Any = None
        self.historique: List[dict[str, Any]] = []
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

    def exporter(self, etiquette: str, nb_eval: int = 12) -> None:
        if self.actor_ref is None:
            return
        ecoule_min = (time.monotonic() - self.t_debut) / 60.0
        sauvegarder_modele(
            self.actor_ref,
            chemin=config.CHEMIN_MODELE,
            infos={"etiquette": etiquette, "timesteps": self.derniers_steps, "minutes_ecoulees": round(ecoule_min, 2)},
        )
        stats = evaluer_self_play(str(config.CHEMIN_MODELE), nb_episodes=nb_eval)

        # Coupe définitivement `toucher_balle` dès que le taux de buts atteint 30 % (avec de vraies touches >= 50 %)
        if (
            self.toucher_balle_actif
            and stats["taux_buts_pct"] >= config.SEUIL_DESACTIVATION_TOUCHE_BUT_PCT
            and stats["taux_touches_pct"] >= 50.0
        ):
            self.toucher_balle_actif = False
            _ecrire_etat_recompenses(
                toucher_balle_actif=False,
                taux_buts_pct=stats["taux_buts_pct"],
                timesteps=self.derniers_steps,
            )
            print(
                f"\n=== SEUIL {config.SEUIL_DESACTIVATION_TOUCHE_BUT_PCT:.0f} % BUTS ATTEINT "
                f"({stats['taux_buts_pct']:.1f} % à {self.derniers_steps:,} steps) -> "
                f"DÉSACTIVATION DÉFINITIVE DE toucher_balle (+1.0) ===",
                flush=True,
            )

        infos = {
            "etiquette": etiquette,
            "timesteps": self.derniers_steps,
            "minutes_ecoulees": round(ecoule_min, 2),
            "toucher_balle_actif": self.toucher_balle_actif,
            **stats,
        }
        sauvegarder_modele(self.actor_ref, chemin=config.CHEMIN_MODELE, infos=infos)

        self.historique.append(infos)
        config.CHEMIN_HISTORIQUE.write_text(json.dumps(self.historique, indent=2), encoding="utf-8")

        self._writer.add_scalar("Eval/Taux_Buts_Pct", stats["taux_buts_pct"], self.derniers_steps)
        self._writer.add_scalar("Eval/Vitesse_But_Kmh", stats["vitesse_tir_moy_kmh"], self.derniers_steps)
        self._writer.add_scalar("Eval/Air_Time_Pct", stats["air_time_pct"], self.derniers_steps)
        self._writer.add_scalar("Eval/WaveDash", stats["wavedashes"], self.derniers_steps)
        self._writer.add_scalar("Eval/CeilReset", stats["ceil_resets"], self.derniers_steps)
        self._writer.add_scalar("Eval/BallReset", stats["ball_resets"], self.derniers_steps)
        self._writer.add_scalar("Eval/ToucherBalleActif", 1.0 if self.toucher_balle_actif else 0.0, self.derniers_steps)
        self._writer.flush()

        touche_tag = "Touche=ON" if self.toucher_balle_actif else "Touche=OFF"
        print(
            f"\n>>> [{etiquette} | {ecoule_min:.1f} min | {self.derniers_steps:,} steps] "
            f"Buts: {stats['taux_buts_pct']:.1f}% | Touches: {stats['taux_touches_pct']:.1f}% | "
            f"Tir moy: {stats['vitesse_tir_moy_kmh']:.1f} km/h | Air: {stats['air_time_pct']:.1f}% | "
            f"WaveDash: {int(stats['wavedashes'])} | CeilR: {int(stats['ceil_resets'])} | "
            f"BallR: {int(stats['ball_resets'])} | Save: {int(stats['saves'])} | {touche_tag}",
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


def entrainer(nb_arenes: int, duree_minutes: float, run_name: str) -> None:
    """Lance YBot de zéro (ResNet ~1 M params total, TICK_SKIP=6, récompenses complètes dès step 0)."""
    reinitialiser_artefacts_zero()

    seed = int(time.time_ns() % (2**31 - 1))
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    suivi = SuiviYBot(duree_minutes=duree_minutes, run_name=run_name)

    def creer_reseaux(
        obs_space: tuple[str, int],
        action_space: tuple[str, int],
        dtype: _dtype,
        device: _device,
        agent_controller: str | None,
    ) -> ActorCritic[str, np.ndarray, np.ndarray]:
        actor, critic = creer_resnet_actor_critic(obs_space[1], action_space[1], dtype, device)
        suivi.actor_ref = actor
        # Export immédiat du modèle vierge (step 0) -> le viewer 3D et Play 1v1 voient tout de suite le départ à zéro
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
            checkpoint_load_folder=None,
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

    print(
        f"=== YBot | 1v1 Self-Play Haute Vitesse (~1 M params, TICK_SKIP={config.TICK_SKIP} / {120 // config.TICK_SKIP} Hz) ===\n"
        f"  Durée      : {duree_minutes / 60.0:.2f} h ({duree_minutes:.1f} min)\n"
        f"  Arènes     : {nb_arenes} matchs 1v1 ({nb_arenes * 2} voitures) | Device : {device_str} (BF16={config.USE_BF16_AMP})\n"
        f"  Réseau     : ResNet-MLP {TAILLE_OBSERVATION}D -> {config.RESNET_BLOCS}×Bloc({config.RESNET_DIM}) (~1.02 M params total) -> {NB_ACTIONS} actions\n"
        f"  PPO / GAE  : gamma={config.GAE_GAMMA}, batch={config.BATCH_SIZE:,}, epochs={config.EPOCHS_PPO}, minibatches={config.NB_MINIBATCHES}\n"
        f"  Récompenses: But=±30, VitBut<=6, Touche=1 (coupée >=30% buts), VersCage=2, Save=3, WaveDash=3, CeilR=2, BallR=5, UseReset=4, Air<=4.5\n"
        f"  Export 3D  : {config.CHEMIN_MODELE} (départ garanti de zéro)\n",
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    duree_minutes = args.heures * 60.0 if args.heures is not None else args.minutes
    nb_arenes = args.n_proc if args.exact_proc else min(config.MAX_ARENES, max(args.n_proc, int(round(args.n_proc * config.MULTIPLICATEUR_ARENES))))
    config.DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    entrainer(nb_arenes=nb_arenes, duree_minutes=duree_minutes, run_name=args.run_name)


if __name__ == "__main__":
    main()
