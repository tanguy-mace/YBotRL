"""Tests unitaires YBot : ~1 M params total, TICK_SKIP=6, obs 115D symétrique & toutes les récompenses."""

from __future__ import annotations

import math

import numpy as np
import torch
from rlgym.rocket_league import common_values

import config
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


def test_touches_vers_cage_save_et_vitesse_but():
    env = creer_environnement(render=False)
    try:
        st, agents, blue_id, orange_id = _reset_base(env)
        rf = MaRecompense(dt_step=0.05)
        st.goal_scored = False

        # 1. Touche balle vers la cage adverse -> ~+1.0 + ~+2.0 = ~+3.0
        st.ball.position = np.array([0.0, 1000.0, 120.0], dtype=np.float32)
        st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        cb = st.cars[blue_id]
        cb.physics.position = np.array([0.0, 800.0, 17.0], dtype=np.float32)
        cb.physics.linear_velocity = np.zeros(3, dtype=np.float32)
        cb.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})

        st.ball.linear_velocity = np.array([0.0, 2600.0, 120.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        r_shot = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert 2.8 <= r_shot <= 3.1

        # 2. Arrêt d'un tir (Save = +3.0) devant notre cage (-Y)
        st.ball.position = np.array([0.0, -3500.0, 150.0], dtype=np.float32)
        st.ball.linear_velocity = np.array([0.0, -1500.0, 0.0], dtype=np.float32)
        cb.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})

        st.ball.linear_velocity = np.array([0.0, 800.0, 0.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        r_save = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert r_save >= 4.0  # +1 touche +3 save (+ direction cage)

        # 3. But rapide (3500 uu/s = 126 km/h) -> +30 marquer + +6 vitesse = +36 ; Orange = -30
        cb.ball_touches = 0
        st.ball.position = np.array([0.0, 5350.0, 300.0], dtype=np.float32)
        st.ball.linear_velocity = np.array([0.0, 3500.0, 0.0], dtype=np.float32)
        st.goal_scored = True
        _invalider_caches(st)
        rew = rf.get_rewards(agents, st, {a: True for a in agents}, {a: False for a in agents}, {})
        assert 35.8 <= rew[blue_id] <= 36.2
        assert -30.2 <= rew[orange_id] <= -29.8
    finally:
        env.close()


def test_desactivation_toucher_balle_apres_30_pct_buts(tmp_path, monkeypatch):
    etat_tmp = tmp_path / "reward_state.json"
    monkeypatch.setattr(config, "CHEMIN_ETAT_RECOMPENSES", etat_tmp)
    env = creer_environnement(render=False)
    try:
        st, agents, blue_id, _ = _reset_base(env)
        rf = MaRecompense(dt_step=0.05)
        st.goal_scored = False

        # Position neutre : touche purement latérale (+X) -> uniquement `toucher_balle` (+1.0)
        st.ball.position = np.array([0.0, 0.0, 120.0], dtype=np.float32)
        st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        cb = st.cars[blue_id]
        cb.physics.position = np.array([-200.0, 0.0, 17.0], dtype=np.float32)
        cb.physics.linear_velocity = np.zeros(3, dtype=np.float32)
        cb.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})

        st.ball.linear_velocity = np.array([600.0, 0.0, 0.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        r_avant = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert 0.95 <= r_avant <= 1.05

        # Simule l'atteinte des 30 % de buts -> fichier d'état passe `toucher_balle_actif` à False
        etat_tmp.write_text('{"toucher_balle_actif": false}', encoding="utf-8")
        rf._dernier_check_etat = 0.0  # force la lecture immédiate dans reset()
        cb.ball_touches = 0
        st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        _invalider_caches(st)
        rf.reset(agents, st, {})
        assert rf._toucher_balle_actif is False

        # Touche neutre latérale désormais à 0.0 (plus de touch-farming !)
        st.ball.linear_velocity = np.array([600.0, 0.0, 0.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        r_apres_neutre = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert abs(r_apres_neutre) < 0.05

        # Mais une touche vers la cage adverse continue bien à rapporter ~+2.0 !
        rf.reset(agents, st, {})
        st.ball.position = np.array([0.0, 1000.0, 120.0], dtype=np.float32)
        st.ball.linear_velocity = np.array([0.0, 2600.0, 120.0], dtype=np.float32)
        cb.ball_touches = 1
        _invalider_caches(st)
        r_apres_tir = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert 1.85 <= r_apres_tir <= 2.05
    finally:
        env.close()


def test_air_time_ceiling_reset_ball_reset_use_flip_et_wavedash():
    env = creer_environnement(render=False)
    try:
        st, agents, blue_id, _ = _reset_base(env)
        cb = st.cars[blue_id]

        # 1. Ceiling reset (+2.0) puis utilisation du flip sur la balle (+4.0)
        rf = MaRecompense(dt_step=0.1)
        st.goal_scored = False
        st.ball.position = np.array([0.0, 1000.0, 1400.0], dtype=np.float32)
        st.ball.linear_velocity = np.zeros(3, dtype=np.float32)
        cb.physics.position = np.array([0.0, 900.0, 1980.0], dtype=np.float32)
        cb.physics.euler_angles = np.array([0.0, math.pi / 2, math.pi], dtype=np.float32)  # inversée au plafond
        cb.physics.linear_velocity = np.zeros(3, dtype=np.float32)
        cb.has_flipped = True
        cb.wheels_with_contact = (False, False, False, False)
        cb.ball_touches = 0
        _invalider_caches(st)
        rf.reset(agents, st, {})

        cb.has_flipped = False
        cb.has_double_jumped = False
        cb.air_time_since_jump = 0.0
        cb.wheels_with_contact = (True, True, True, True)
        _invalider_caches(st)
        r_ceil = rf.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert abs(r_ceil - 2.0) < 0.1

        # 2. Ball Flip Reset (+5.0) + Utilisation du flip sur la balle (+4.0)
        rf2 = MaRecompense(dt_step=0.1)
        st.ball.position = np.array([0.0, 1800.0, 900.0], dtype=np.float32)
        cb.physics.position = np.array([0.0, 1750.0, 800.0], dtype=np.float32)
        cb.physics.euler_angles = np.array([0.0, math.pi / 2, math.pi], dtype=np.float32)
        cb.has_flipped = True
        cb.wheels_with_contact = (False, False, False, False)
        cb.ball_touches = 0
        _invalider_caches(st)
        rf2.reset(agents, st, {})

        cb.has_flipped = False
        cb.has_double_jumped = False
        cb.air_time_since_jump = 0.0
        cb.wheels_with_contact = (True, True, True, True)
        _invalider_caches(st)
        r_ball_reset = rf2.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert abs(r_ball_reset - 5.0) < 0.2

        # Utilise son flip juste après en touchant la balle -> +4.0 (+1.0 touche)
        cb.wheels_with_contact = (False, False, False, False)
        cb.has_flipped = True
        cb.ball_touches = 1
        _invalider_caches(st)
        r_use_reset = rf2.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert r_use_reset >= 4.9

        # 3. Wave dash utile au sol (+3.0) + anti-spam cooldown
        rf3 = MaRecompense(dt_step=0.05)
        st.ball.position = np.array([0.0, 2000.0, 93.15], dtype=np.float32)
        cb.physics.position = np.array([0.0, 0.0, 80.0], dtype=np.float32)
        cb.physics.euler_angles = np.array([0.0, math.pi / 2, 0.0], dtype=np.float32)
        cb.physics.linear_velocity = np.array([0.0, 700.0, -50.0], dtype=np.float32)
        cb.wheels_with_contact = (False, False, False, False)
        cb.has_flipped = False
        cb.ball_touches = 0
        _invalider_caches(st)
        rf3.reset(agents, st, {})

        # Step flip en l'air juste avant d'atterrir
        cb.has_flipped = True
        _invalider_caches(st)
        rf3.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})

        # Atterrissage avec gros gain de vitesse vers la balle (+500 uu/s)
        cb.physics.position = np.array([0.0, 50.0, 17.0], dtype=np.float32)
        cb.physics.linear_velocity = np.array([0.0, 1250.0, 0.0], dtype=np.float32)
        cb.wheels_with_contact = (True, True, True, True)
        _invalider_caches(st)
        r_wd = rf3.get_rewards(agents, st, {a: False for a in agents}, {a: False for a in agents}, {})[blue_id]
        assert r_wd >= 3.0

        # 4. Vérifie tous les drills de MonSpawn
        sp = MonSpawn()
        for kind in ("wall_air", "ceiling_reset", "ball_reset", "save_shot"):
            sp._appliquer_drill(st, kind)
            assert st.ball.position[2] > 200.0
    finally:
        env.close()
