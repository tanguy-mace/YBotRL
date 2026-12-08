"""Tests unitaires YBot v2.0.1 : Double Modèle 2 Phases, Prédicteur T+1..10s, neutralité Phase 1, récompenses & rétrocompat."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from rlgym.rocket_league import common_values

import config
from entrainer import verifier_et_elaguer_recompenses
from env_jeu import NB_ACTIONS, TAILLE_OBSERVATION, MonSpawn, creer_environnement
from modele import (
    ContexteDeuxPhases,
    MonModele,
    charger_modele,
    choisir_action,
    creer_resnet_actor_critic,
    sauvegarder_modele,
)
from predicteur import (
    INDICES_CIBLES_OBS,
    EntraineurPredicteur,
    PredicteurTrajectoire,
    extraire_dataset_trajectoires,
)
from recompenses import MaRecompense


def _invalider_caches(st) -> None:
    st._inverted_ball = None
    st._inverted_boost_pad_timers = None
    for c in st.cars.values():
        c._inverted_physics = None


def _reset_base(env):
    env.reset()
    st = env.state
    agents = sorted(st.cars.keys())
    blue_id = [a for a in agents if st.cars[a].team_num == common_values.BLUE_TEAM][0]
    orange_id = [a for a in agents if st.cars[a].team_num == common_values.ORANGE_TEAM][0]
    return st, agents, blue_id, orange_id


@dataclass
class _FausseTraj:
    obs_list: List[np.ndarray]
    final_obs: Optional[np.ndarray] = None


def test_phase1_zero_impact_et_bascule_phase2(tmp_path):
    """Vérifie :
    1. En Phase 1, changer les poids du prédicteur n'a STRICTEMENT AUCUN impact sur la sortie Actor/Critic (diff == 0).
    2. Les poids du prédicteur sont isolés des paramètres de l'Actor/Critic (optimiseur PPO séparé).
    3. En Phase 2, les prédictions du Modèle 1 influencent bien les décisions et sont embarquées dans `model.pt`.
    """
    pred = PredicteurTrajectoire(taille_entree=TAILLE_OBSERVATION)
    ctx = ContexteDeuxPhases(predicteur=pred, phase=1)
    actor, critic = creer_resnet_actor_critic(
        TAILLE_OBSERVATION, NB_ACTIONS, torch.float32, torch.device("cpu"), contexte=ctx
    )

    # Isolation des paramètres (le prédicteur n'est PAS dans actor.parameters() ni critic.parameters())
    pred_ids = {id(p) for p in pred.parameters()}
    actor_ids = {id(p) for p in actor.parameters()}
    critic_ids = {id(p) for p in critic.parameters()}
    assert pred_ids.isdisjoint(actor_ids)
    assert pred_ids.isdisjoint(critic_ids)

    obs = torch.randn(8, TAILLE_OBSERVATION)
    with torch.no_grad():
        logits_p1_a = actor.net(obs).clone()
        val_p1_a = critic(["a"] * 8, obs).clone()

    # Modifie radicalement le prédicteur -> en Phase 1 la sortie doit rester IDENTIQUE bit à bit !
    with torch.no_grad():
        for p in pred.parameters():
            p.fill_(0.5)
        logits_p1_b = actor.net(obs)
        val_p1_b = critic(["a"] * 8, obs)

    assert torch.allclose(logits_p1_a, logits_p1_b, atol=0.0)
    assert torch.allclose(val_p1_a, val_p1_b, atol=0.0)

    # Vérifie que le gradient sur les 60 colonnes prédictives de `in_proj.weight` est STRICTEMENT nul en Phase 1
    actor.net.zero_grad()
    loss_p1 = actor.net(obs).pow(2).mean()
    loss_p1.backward()
    grad_pred_cols = actor.net.tronc.in_proj.weight.grad[:, TAILLE_OBSERVATION:]
    assert float(grad_pred_cols.abs().max().item()) == 0.0

    # Bascule en Phase 2 -> les 60 prédictions entrent en jeu et reçoivent un gradient non nul !
    ctx.phase = 2
    actor.net.zero_grad()
    logits_p2 = actor.net(obs)
    assert not torch.allclose(logits_p1_a, logits_p2, atol=1e-7)
    logits_p2.pow(2).mean().backward()
    grad_pred_cols_p2 = actor.net.tronc.in_proj.weight.grad[:, TAILLE_OBSERVATION:]
    assert float(grad_pred_cols_p2.abs().max().item()) > 0.0

    # Export / reload portable v2.0.1 : conserve phase=2 et le prédicteur embarqué
    out_pt = tmp_path / "model_v2.pt"
    sauvegarder_modele(actor, chemin=out_pt, infos={"phase": 2, "timesteps": 1234}, predicteur=pred, phase=2)
    loaded, infos = charger_modele(out_pt, device="cpu")
    assert infos["phase"] == 2
    assert loaded.taille_prediction == config.TAILLE_PREDICTION
    assert loaded.contexte is not None and loaded.contexte.phase == 2 and loaded.contexte.predicteur is not None
    with torch.no_grad():
        assert torch.allclose(loaded(obs), logits_p2, atol=1e-5)
    act = choisir_action(loaded, obs[0].numpy(), deterministe=True)
    assert act.shape == (1,) and 0 <= int(act[0]) < NB_ACTIONS


def test_retrocompatibilite_chargement_v1_115d(tmp_path):
    """Un modèle v1.1.x (115D sans prédicteur) doit toujours se charger sans erreur dans `charger_modele()`."""
    legacy = MonModele(taille_entree=TAILLE_OBSERVATION, nb_actions=NB_ACTIONS, taille_prediction=0)
    out_pt = tmp_path / "model_v1.pt"
    sauvegarder_modele(legacy, chemin=out_pt, infos={"timesteps": 99})
    loaded, infos = charger_modele(out_pt, device="cpu")
    assert infos["timesteps"] == 99
    assert loaded.taille_prediction == 0
    obs = np.zeros(TAILLE_OBSERVATION, dtype=np.float32)
    act = choisir_action(loaded, obs, deterministe=True)
    assert act.shape == (1,) and 0 <= int(act[0]) < NB_ACTIONS


def test_predicteur_extraction_et_passage_phase2(monkeypatch):
    """Vérifie l'extraction exacte T+1s..T+10s, le masquage de fin d'épisode, la convergence et la bascule Phase 2."""
    # Trajectoires déterministes linéaires faciles (balle et adversaire en mouvement constant encodé dans obs)
    rng = np.random.default_rng(7)
    trajs = []
    steps_per_sec = config.STEPS_PAR_SECONDE  # 20
    L = 220  # 11 secondes -> couvre tous les 10 checkpoints (T+1s .. T+10s) !
    for _ in range(16):
        b0 = rng.uniform(-0.3, 0.3, size=2).astype(np.float32)
        bv = rng.uniform(-0.02, 0.02, size=2).astype(np.float32)
        e0 = rng.uniform(-0.3, 0.3, size=2).astype(np.float32)
        ev = rng.uniform(-0.02, 0.02, size=2).astype(np.float32)
        seq = []
        for t in range(L):
            o = np.zeros(TAILLE_OBSERVATION, dtype=np.float32)
            sec = t / float(steps_per_sec)
            o[0], o[1], o[2] = np.clip(b0[0] + bv[0] * sec, -0.95, 0.95), np.clip(b0[1] + bv[1] * sec, -0.95, 0.95), 0.1
            o[3], o[4] = bv[0] * 10.0, bv[1] * 10.0
            o[52], o[53], o[54] = np.clip(e0[0] + ev[0] * sec, -0.95, 0.95), np.clip(e0[1] + ev[1] * sec, -0.95, 0.95), 0.02
            o[61], o[62] = ev[0] * 10.0, ev[1] * 10.0
            seq.append(o)
        trajs.append(_FausseTraj(obs_list=seq[:-1], final_obs=seq[-1]))

    # Vérification exacte des masques et cibles sur une trajectoire courte (2.5 s -> seuls +1s et +2s valides)
    courte = _FausseTraj(obs_list=trajs[0].obs_list[:50], final_obs=trajs[0].obs_list[50])
    X_c, Y_c, M_c = extraire_dataset_trajectoires([courte], max_echantillons=0)
    assert X_c.shape[0] == 51 - 20  # 31 pas ont au moins T+1s valide
    assert M_c[0, 0] == 1.0 and M_c[0, 1] == 1.0 and M_c[0, 2] == 0.0  # t=0 -> +1s et +2s valides, +3s masqué !
    assert np.allclose(Y_c[0, 0:6], courte.obs_list[20][list(INDICES_CIBLES_OBS)], atol=1e-6)

    # Entraînement réel du prédicteur -> doit converger et déclencher la bascule Phase 1 -> Phase 2
    monkeypatch.setattr(config, "PRED_MIN_STEPS_PHASE1", 0)
    monkeypatch.setattr(config, "PRED_VALIDATIONS_CONSECUTIVES", 2)
    monkeypatch.setattr(config, "PRED_EPOCHS_PAR_ITER", 6)

    pred = PredicteurTrajectoire(taille_entree=TAILLE_OBSERVATION, dim=128, nb_blocs=1)
    trainer = EntraineurPredicteur(pred, device=torch.device("cpu"), lr=3e-3)
    assert trainer.phase == 1

    bascule_vue = False
    for step in range(1, 16):
        m = trainer.entrainer_sur_trajectoires(trajs, timesteps_actuels=step * 100_000)
        if m.bascule_phase2:
            bascule_vue = True
            break

    assert bascule_vue and trainer.phase == 2
    assert trainer.dernieres_metriques.taux_reussite_pct >= config.PRED_SEUIL_REUSSITE_PCT


def test_recompenses_v2_save_anti_hacking_tir_rate_et_auto_pruning(tmp_path, monkeypatch):
    """Vérifie :
    1. Auto-passe devant sa propre cage -> 0 save (anti-reward-hacking !).
    2. Vrai arrêt sur tir adverse cadré -> +5.0 (plafonné à 2 par épisode).
    3. Tir cadré vers la cage adverse arrêté par l'adversaire -> -3.0 ; converti en but -> +30.0 (sans pénalité).
    4. Auto-pruning de `toucher_balle` (>= 30 % des cas > 30.0) conserve marquer/encaisser/tir_cadre_rate.
    """
    etat_tmp = tmp_path / "reward_state.json"
    monkeypatch.setattr(config, "CHEMIN_ETAT_RECOMPENSES", etat_tmp)
    env = creer_environnement(render=False)
    try:
        st, agents, blue_id, orange_id = _reset_base(env)
        cb, co = st.cars[blue_id], st.cars[orange_id]
        rf = MaRecompense(dt_step=0.05, enregistrer_details=True)
        st.goal_scored = False

        # --- 1. Anti-self-pass save farming : Bleu renvoie vers sa propre cage puis retouche -> PAS de save ! ---
        st.ball.position = np.array([0.0, -3000.0, 150.0], dtype=np.float32)
        st.ball.linear_velocity = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        cb.ball_touches = 0
        co.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})

        # Bleu touche et envoie vers sa propre cage (-Y)
        st.ball.linear_velocity = np.array([0.0, -1600.0, 0.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})

        # Bleu retouche après cooldown et dégage -> doit donner 0 save car le dernier toucheur était Bleu !
        rf._etats[blue_id].cd_touche = 0.0
        st.ball.position = np.array([0.0, -4000.0, 150.0], dtype=np.float32)
        st.ball.linear_velocity = np.array([0.0, 1000.0, 0.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert rf.compteurs_episode[blue_id]["saves"] == 0
        assert rf.cumuls_episode[blue_id]["arreter_but"] == 0.0

        # --- 2. Vrai tir cadré d'Orange arrêté par Bleu -> Save (+5) pour Bleu ET Tir cadré raté (-3) pour Orange ! ---
        st.ball.position = np.array([0.0, -2500.0, 150.0], dtype=np.float32)
        st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        cb.ball_touches = 0
        co.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})

        # Orange frappe un tir cadré puissant vers la cage Bleue (-Y global = +Y pour Orange)
        st.ball.position = np.array([0.0, -2400.0, 150.0], dtype=np.float32)
        st.ball.linear_velocity = np.array([0.0, -1800.0, 50.0], dtype=np.float32)
        co.ball_touches = 1
        cb.ball_touches = 0
        _invalider_caches(st)
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert rf._etats[orange_id].tir_cadre_actif is True

        # Bleu arrête et dégage la balle (+Y global)
        st.ball.position = np.array([0.0, -4200.0, 150.0], dtype=np.float32)
        st.ball.linear_velocity = np.array([200.0, 1200.0, 100.0], dtype=np.float32)
        cb.ball_touches = 1
        co.ball_touches = 0
        _invalider_caches(st)
        rew = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        # Bleu : +1.0 touche + +5.0 save = +6.0
        assert abs(rew[blue_id] - 6.0) < 1e-5
        assert rf.compteurs_episode[blue_id]["saves"] == 1
        # Orange : tir cadré arrêté -> -3.0 !
        assert abs(rew[orange_id] - (-3.0)) < 1e-5
        assert rf.compteurs_episode[orange_id]["tirs_cadres_rates"] == 1

        # --- 3. Tir cadré de Bleu qui RENTRE -> +30.0 (aucune pénalité de tir raté) et Orange -30.0 ---
        st.ball.position = np.array([0.0, 2500.0, 150.0], dtype=np.float32)
        st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        cb.ball_touches = 0
        co.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})

        st.ball.linear_velocity = np.array([0.0, 2200.0, 50.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert rf._etats[blue_id].tir_cadre_actif is True

        cb.ball_touches = 0
        st.ball.position = np.array([0.0, 5350.0, 250.0], dtype=np.float32)
        st.goal_scored = True
        _invalider_caches(st)
        rew_goal = rf.get_rewards(agents, st, {a: True for a in agents}, {a: False for a in agents}, {})
        assert abs(rew_goal[blue_id] - 30.0) < 1e-5
        assert abs(rew_goal[orange_id] - (-30.0)) < 1e-5
        assert rf.compteurs_episode[blue_id]["tirs_cadres_rates"] == 0

        # --- 4. Auto-pruning de `toucher_balle` (>= 30 % > but) ---
        actives = {k: True for k in config.COMPOSANTES_AUTO_PRUNING}
        suppr = verifier_et_elaguer_recompenses(
            actives,
            {"toucher_balle": 32.0, "arreter_but": 0.0},
            {"toucher_balle": 34.0, "arreter_but": 2.0},
            seuil_cas_pct=30.0,
        )
        assert [x[0] for x in suppr] == ["toucher_balle"]
        assert actives["toucher_balle"] is False and actives["arreter_but"] is True

        etat_tmp.write_text(json.dumps({"actives": actives}), encoding="utf-8")
        rf._dernier_check_etat = 0.0
        rf._etat_mtime = 0.0
        st.goal_scored = False
        cb.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})
        cb.ball_touches = 1
        _invalider_caches(st)
        rew_pruned = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert abs(rew_pruned[blue_id]) < 1e-6  # touche supprimée -> 0.0

        # Vérifie les drills de MonSpawn
        sp = MonSpawn()
        for kind in ("wall_air", "ceiling_reset", "ball_reset", "save_shot"):
            sp._appliquer_drill(st, kind)
            assert st.ball.position[2] > 200.0
    finally:
        env.close()


def test_nexto_obs_conversion_et_env_step():
    """Vérifie la conversion obs_115 -> Nexto (q, kv, m), l'exécution d'actions Nexto (100..189) et un mini-match 1v1."""
    from adversaire_nexto import OFFSET_ACTIONS_NEXTO, TABLE_ACTIONS_NEXTO, NextoAdversaire

    nexto_cpu = NextoAdversaire(device="cpu", beta=1.0)
    env = creer_environnement(render=False)
    try:
        obs = env.reset()
        agents = sorted(obs.keys())
        assert len(agents) == 2
        y_id, n_id = agents[0], agents[1]

        # Inférence Nexto sur Bleu ET Orange : logits finis de forme (2, 90), actions dans [100, 189]
        batch = torch.from_numpy(np.stack([obs[y_id], obs[n_id]], axis=0))
        logits = nexto_cpu.logits_batch(batch)
        assert logits.shape == (2, 90) and torch.all(torch.isfinite(logits))

        acts_n = nexto_cpu.choisir_actions_batch([obs[n_id]], beta=1.0)
        assert acts_n.shape == (1, 1) and OFFSET_ACTIONS_NEXTO <= int(acts_n[0, 0]) < OFFSET_ACTIONS_NEXTO + 90

        # Mini-match 1v1 YBot (action 0..91) vs Nexto (action 100..189) sur 15 steps
        for _ in range(15):
            a_nexto = nexto_cpu.choisir_actions_batch([obs[n_id]], beta=1.0)[0]
            a_ybot = np.array([12], dtype=np.int64)
            obs, rews, term, trunc = env.step({y_id: a_ybot, n_id: a_nexto})
            assert np.all(np.isfinite(obs[y_id])) and np.all(np.isfinite(obs[n_id]))
            if any(term.values()) or any(trunc.values()):
                obs = env.reset()
        assert TABLE_ACTIONS_NEXTO.shape == (90, 8)
    finally:
        env.close()
