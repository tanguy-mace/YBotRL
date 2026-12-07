"""Tests unitaires YBot v1.1.1 : ~1 M params, TICK_SKIP=6, obs 115D symétrique & récompenses anti-hacking."""

from __future__ import annotations

import json
import math

import numpy as np
import torch
from rlgym.rocket_league import common_values

import config
from entrainer import verifier_et_elaguer_recompenses
from env_jeu import NB_ACTIONS, TAILLE_OBSERVATION, MonSpawn, creer_environnement
from modele import charger_modele, choisir_action, creer_resnet_actor_critic, sauvegarder_modele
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


def test_architecture_1m_params_et_tick_skip_6():
    assert config.TICK_SKIP == 6
    actor, critic = creer_resnet_actor_critic(TAILLE_OBSERVATION, NB_ACTIONS, torch.float32, torch.device("cpu"))
    n_actor = sum(p.numel() for p in actor.parameters())
    n_critic = sum(p.numel() for p in critic.parameters())
    total = n_actor + n_critic
    assert 950_000 <= total <= 1_100_000, f"Attendu ~1 M total, obtenu {total:,}"


def test_symetrie_obs_115d_et_export_portable(tmp_path):
    assert TAILLE_OBSERVATION == 115
    assert NB_ACTIONS == 92
    env = creer_environnement(render=False)
    try:
        st, agents, blue_id, orange_id = _reset_base(env)
        st.ball.position = np.array([0.0, 0.0, 93.15], dtype=np.float32)
        st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        st.ball.angular_velocity = np.zeros(3, dtype=np.float32)
        st.boost_pad_timers = np.zeros(34, dtype=np.float32)

        cb, co = st.cars[blue_id], st.cars[orange_id]
        for car, pos, yaw, vel in (
            (cb, [600.0, -2000.0, 17.0], math.pi / 2, [0.0, 700.0, 0.0]),
            (co, [-600.0, 2000.0, 17.0], -math.pi / 2, [0.0, -700.0, 0.0]),
        ):
            car.physics.position = np.array(pos, dtype=np.float32)
            car.physics.euler_angles = np.array([0.0, yaw, 0.0], dtype=np.float32)
            car.physics.linear_velocity = np.array(vel, dtype=np.float32)
            car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            car.boost_amount = 55.0
            car.wheels_with_contact = (True, True, True, True)
            car.flip_torque = np.zeros(3, dtype=np.float32)
            car.has_jumped = False
            car.has_flipped = False
            car.has_double_jumped = False
            car.air_time_since_jump = 0.0
            car.jump_time = 0.0
            car.flip_time = 0.0
            car.demo_respawn_timer = 0.0
        _invalider_caches(st)

        shared = {"prev_actions": {a: np.array([1, 0, 0, 0, 0, 0, 1, 0], dtype=np.float32) for a in agents}}
        obs = env.obs_builder.build_obs(agents, st, shared)
        assert obs[blue_id].shape == (115,) and np.all(np.isfinite(obs[blue_id]))
        assert np.allclose(obs[blue_id], obs[orange_id], atol=1e-4)

        actor, _ = creer_resnet_actor_critic(TAILLE_OBSERVATION, NB_ACTIONS, torch.float32, torch.device("cpu"))
        out_pt = tmp_path / "model.pt"
        sauvegarder_modele(actor, chemin=out_pt, infos={"timesteps": 0})
        loaded, infos = charger_modele(out_pt, device="cpu")
        assert infos["timesteps"] == 0
        act = choisir_action(loaded, obs[blue_id], deterministe=True)
        assert act.shape == (1,) and 0 <= int(act[0]) < NB_ACTIONS
    finally:
        env.close()


def test_touche_sans_direction_impulsion_vitesse_et_but(tmp_path, monkeypatch):
    """Vérifie : touche indépendante de la direction, impulsion ||Δv|| anti-micro-touche, vitesse & but ±30."""
    monkeypatch.setattr(config, "CHEMIN_ETAT_RECOMPENSES", tmp_path / "reward_state.json")
    env = creer_environnement(render=False)
    try:
        st, agents, blue_id, orange_id = _reset_base(env)
        rf = MaRecompense(dt_step=0.05, enregistrer_details=True)
        st.goal_scored = False

        cb = st.cars[blue_id]
        cb.physics.position = np.array([0.0, 0.0, 17.0], dtype=np.float32)
        cb.physics.linear_velocity = np.zeros(3, dtype=np.float32)
        cb.demo_respawn_timer = 0.0
        st.ball.position = np.array([0.0, 200.0, 93.15], dtype=np.float32)

        # 1. Touche forte vers l'avant (+Y) vs vers le côté (-X) -> récompense IDENTIQUE (aucune direction imposée !)
        st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        cb.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})
        st.ball.linear_velocity = np.array([0.0, 2400.0, 0.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        r_avant = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
        c_touche_av = rf.cumuls_episode[blue_id]["toucher_balle"]
        c_imp_av = rf.cumuls_episode[blue_id]["vitesse_touche_balle"]

        st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        cb.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})
        st.ball.linear_velocity = np.array([-2400.0, 0.0, 0.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        r_cote = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
        c_touche_ct = rf.cumuls_episode[blue_id]["toucher_balle"]
        c_imp_ct = rf.cumuls_episode[blue_id]["vitesse_touche_balle"]

        assert abs(c_touche_av - 1.0) < 1e-5 and abs(c_touche_ct - 1.0) < 1e-5
        assert abs(c_imp_av - 2.0) < 1e-5 and abs(c_imp_ct - 2.0) < 1e-5
        assert abs(r_avant - r_cote) < 1e-5

        # 2. Anti-farming micro-touche : balle déjà à 2400 uu/s, effleurement (Δv = 0) -> vitesse_touche_balle = 0.0 !
        st.ball.linear_velocity = np.array([0.0, 2400.0, 0.0], dtype=np.float32)
        cb.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})
        cb.ball_touches = 1
        _invalider_caches(st)
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert abs(rf.cumuls_episode[blue_id]["toucher_balle"] - 1.0) < 1e-5
        assert abs(rf.cumuls_episode[blue_id]["vitesse_touche_balle"]) < 1e-5

        # 3. Cooldown anti-multi-tick : second contact immédiat (0.05 s < 0.15 s) rapporte 0
        st.ball.linear_velocity = np.array([2400.0, 0.0, 0.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert abs(rf.cumuls_episode[blue_id]["toucher_balle"] - 1.0) < 1e-5
        assert abs(rf.cumuls_episode[blue_id]["vitesse_touche_balle"]) < 1e-5

        # 4. Vitesse générale centrée : immobile < 0, supersonique > 0 (et bornée << but sur 70 s)
        cb.ball_touches = 0
        cb.physics.linear_velocity = np.zeros(3, dtype=np.float32)
        _invalider_caches(st)
        rf.reset(agents, st, {})
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert rf.cumuls_episode[blue_id]["vitesse_deplacement"] < 0.0

        cb.physics.linear_velocity = np.array([0.0, 2300.0, 0.0], dtype=np.float32)
        _invalider_caches(st)
        rf.reset(agents, st, {})
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        v_step = rf.cumuls_episode[blue_id]["vitesse_deplacement"]
        assert v_step > 0.0
        assert v_step * (70.0 / 0.05) < config.RECOMPENSES["marquer"]  # Impossible de battre un but sur 70 s !
        assert rf.cumuls_episode[blue_id]["vitesse_vers_balle"] > 0.0

        # 5. But marqué (+30) / encaissé (-30)
        cb.physics.linear_velocity = np.zeros(3, dtype=np.float32)
        st.cars[orange_id].physics.linear_velocity = np.zeros(3, dtype=np.float32)
        st.ball.position = np.array([0.0, 5350.0, 300.0], dtype=np.float32)
        st.ball.linear_velocity = np.array([0.0, 2500.0, 0.0], dtype=np.float32)
        st.goal_scored = True
        _invalider_caches(st)
        rf.appliquer_actives({k: False for k in config.COMPOSANTES_AUTO_PRUNING})
        rew = rf.get_rewards(agents, st, {a: True for a in agents}, {a: False for a in agents}, {})
        assert abs(rew[blue_id] - 30.0) < 1e-5
        assert abs(rew[orange_id] + 30.0) < 1e-5
    finally:
        env.close()


def test_auto_pruning_reward_hacking_30_pct(tmp_path, monkeypatch):
    """Vérifie la suppression automatique anti-reward-hacking (>= 30 % des cas > but) et la persistance du but."""
    actives = {k: True for k in config.COMPOSANTES_AUTO_PRUNING}
    dep = {k: 0.0 for k in config.COMPOSANTES_AUTO_PRUNING}
    moy = {k: 0.0 for k in config.COMPOSANTES_AUTO_PRUNING}
    dep["toucher_balle"] = 30.0           # Exactement 30 % -> supprimée !
    moy["toucher_balle"] = 35.0
    dep["vitesse_touche_balle"] = 29.9    # < 30 % -> conservée !
    moy["vitesse_touche_balle"] = 24.0

    suppr = verifier_et_elaguer_recompenses(actives, dep, moy, seuil_cas_pct=30.0)
    assert [x[0] for x in suppr] == ["toucher_balle"]
    assert actives["toucher_balle"] is False
    assert actives["vitesse_touche_balle"] is True

    etat_tmp = tmp_path / "reward_state.json"
    monkeypatch.setattr(config, "CHEMIN_ETAT_RECOMPENSES", etat_tmp)
    env = creer_environnement(render=False)
    try:
        st, agents, blue_id, orange_id = _reset_base(env)
        rf = MaRecompense(dt_step=0.05, enregistrer_details=True)
        st.goal_scored = False

        cb = st.cars[blue_id]
        cb.physics.position = np.array([0.0, 0.0, 17.0], dtype=np.float32)
        cb.physics.linear_velocity = np.zeros(3, dtype=np.float32)
        st.ball.position = np.array([0.0, 200.0, 93.15], dtype=np.float32)

        # Suppression de `toucher_balle` seul via reward_state.json -> impulsion vitesse_touche_balle reste active
        etat_tmp.write_text(json.dumps({"actives": actives}), encoding="utf-8")
        rf._dernier_check_etat = 0.0
        rf._etat_mtime = 0.0
        st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        cb.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})
        assert rf._actives["toucher_balle"] is False
        assert rf._actives["vitesse_touche_balle"] is True

        st.ball.linear_velocity = np.array([0.0, 2400.0, 0.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})
        assert rf.cumuls_episode[blue_id]["toucher_balle"] == 0.0
        assert abs(rf.cumuls_episode[blue_id]["vitesse_touche_balle"] - 2.0) < 1e-5

        # Vérifie tous les drills de MonSpawn
        sp = MonSpawn()
        for kind in ("wall_air", "ceiling_reset", "ball_reset", "save_shot"):
            sp._appliquer_drill(st, kind)
            assert st.ball.position[2] > 200.0
    finally:
        env.close()
