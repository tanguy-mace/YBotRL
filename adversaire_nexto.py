"""Adversaire Nexto (Grand Champion / SSL) accéléré sur GPU en batch pour YBotRL v2.0.1.

Fonctionnement :
  - Charge le modèle officiel TorchScript `nexto/nexto-model.pt` et porte sa passe forward sur GPU
    (pré-calcul exact des embeddings d'actions `90×D` -> identique bit-à-bit au CPU à `~1e-5`,
    en ~0.5-1.0 ms pour un batch de 24 arènes simultanées).
  - Convertit directement l'observation canonique `obs_115` de YBot en tenseurs `(q, kv, m)`
    de `NextoObsBuilder` sur GPU (aucun coût IPC supplémentaire).
  - `ControleurContreNexto(AgentController)` alterne YBot entre Bleu et Orange à chaque épisode,
    route uniquement les trajectoires de YBot vers `PPOAgentController` (compatible 100 % avec
    les checkpoints `--reprendre` existants !) et fait jouer Nexto sur l'autre voiture.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from rlgym.rocket_league import common_values
from rlgym_learn import EnvAction, EnvCloseReason, Timestep
from rlgym_learn.api import AgentController, DerivedAgentControllerConfig

import config

OFFSET_ACTIONS_NEXTO = 100

# Coordonnées officielles des 34 pads de boost (ordre identique à RLGym & NextoObsBuilder)
BOOST_LOCATIONS_NP = np.array(
    [
        (0.0, -4240.0, 70.0),
        (-1792.0, -4184.0, 70.0),
        (1792.0, -4184.0, 70.0),
        (-3072.0, -4096.0, 73.0),
        (3072.0, -4096.0, 73.0),
        (-940.0, -3308.0, 70.0),
        (940.0, -3308.0, 70.0),
        (0.0, -2816.0, 70.0),
        (-3584.0, -2484.0, 70.0),
        (3584.0, -2484.0, 70.0),
        (-1788.0, -2300.0, 70.0),
        (1788.0, -2300.0, 70.0),
        (-2048.0, -1036.0, 70.0),
        (0.0, -1024.0, 70.0),
        (2048.0, -1036.0, 70.0),
        (-3584.0, 0.0, 73.0),
        (-1024.0, 0.0, 70.0),
        (1024.0, 0.0, 70.0),
        (3584.0, 0.0, 73.0),
        (-2048.0, 1036.0, 70.0),
        (0.0, 1024.0, 70.0),
        (2048.0, 1036.0, 70.0),
        (-1788.0, 2300.0, 70.0),
        (1788.0, 2300.0, 70.0),
        (-3584.0, 2484.0, 70.0),
        (3584.0, 2484.0, 70.0),
        (0.0, 2816.0, 70.0),
        (-940.0, 3310.0, 70.0),
        (940.0, 3308.0, 70.0),
        (-3072.0, 4096.0, 73.0),
        (3072.0, 4096.0, 73.0),
        (-1792.0, 4184.0, 70.0),
        (1792.0, 4184.0, 70.0),
        (0.0, 4240.0, 70.0),
    ],
    dtype=np.float32,
)


def creer_table_actions_nexto() -> np.ndarray:
    """Table exacte des 90 actions discrètes de Nexto (identique à `nexto/agent.py`)."""
    actions = []
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:
                            continue
                        if pitch == roll == jump == 0:
                            continue
                        handbrake = 1 if (jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)) else 0
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])
    return np.asarray(actions, dtype=np.float32)


TABLE_ACTIONS_NEXTO = creer_table_actions_nexto()  # (90, 8)

# Ratios exacts pour convertir la normalisation YBot (115D) vers la normalisation Nexto (/2300, /5.5)
_POS_SCALE_NEXTO = np.array(
    [
        float(common_values.SIDE_WALL_X) / 2300.0,
        float(common_values.BACK_NET_Y) / 2300.0,
        float(common_values.CEILING_Z) / 2300.0,
    ],
    dtype=np.float32,
)
_BALL_VEL_SCALE_NEXTO = float(common_values.BALL_MAX_SPEED) / 2300.0


class NextoAdversaire:
    """Exécute le vrai Nexto (EARLPerceiver TorchScript) en batch sur GPU ou CPU depuis `obs_115`."""

    def __init__(
        self,
        chemin_modele: Path | str = config.CHEMIN_MODELE_NEXTO,
        device: str | torch.device = "cuda:0",
        beta: float = config.NEXTO_BETA_TRAIN,
    ) -> None:
        self.device = torch.device(device)
        self.beta = float(beta)
        chemin = Path(chemin_modele)
        if not chemin.exists():
            raise FileNotFoundError(f"Modèle Nexto introuvable : {chemin}")

        # Charge sur CPU pour pré-calculer exactement les embeddings d'actions (90×D) depuis CONSTANTS.c2
        actor_cpu = torch.jit.load(str(chemin), map_location="cpu").eval()
        tbl_t = torch.from_numpy(TABLE_ACTIONS_NEXTO)
        with torch.no_grad():
            self._action_emb = actor_cpu.net.output.net(tbl_t).to(self.device)  # (90, D)

        actor_dev = torch.jit.load(str(chemin), map_location=self.device).eval()
        self._earl = actor_dev.net.earl
        self._emb_conv = actor_dev.net.output.emb_convertor

        # Constantes pré-allouées sur `self.device`
        self._pos_scale = torch.from_numpy(_POS_SCALE_NEXTO).to(self.device)
        self._boost_pos = torch.from_numpy(BOOST_LOCATIONS_NP / 2300.0).to(self.device)  # (34, 3)
        self._boost_amt = torch.from_numpy(
            (0.12 + 0.88 * (BOOST_LOCATIONS_NP[:, 2] > 72.0)).astype(np.float32)
        ).to(self.device)  # (34,)

    def obs115_vers_nexto(
        self, obs_batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convertit un batch `(B, 115)` canonique YBot en tenseurs `(q, kv, m)` exacts de NextoObsBuilder.

        Entités (37 = 2 joueurs + 1 balle + 34 pads) :
          - 0       : Self (Nexto, déjà en repère canonique Bleu par `MonObservation`)
          - 1       : Adversaire (YBot)
          - 2       : Balle
          - 3 .. 36 : 34 pads de boost
        """
        B = obs_batch.shape[0]
        dev = self.device

        kv = torch.zeros((B, 37, 24), dtype=torch.float32, device=dev)
        q = torch.zeros((B, 1, 32), dtype=torch.float32, device=dev)
        m = torch.zeros((B, 37), dtype=torch.float32, device=dev)

        # --- Entité 0 : Self (Nexto) ---
        kv[:, 0, 0] = 1.0  # IS_SELF
        kv[:, 0, 1] = 1.0  # IS_MATE
        kv[:, 0, 5:8] = obs_batch[:, 9:12] * self._pos_scale      # POS / 2300
        kv[:, 0, 8:11] = obs_batch[:, 18:21]                      # LIN_VEL / 2300
        kv[:, 0, 11:14] = obs_batch[:, 12:15]                     # FW
        kv[:, 0, 14:17] = obs_batch[:, 15:18]                     # UP
        kv[:, 0, 17:20] = obs_batch[:, 21:24]                     # ANG_VEL / 5.5
        kv[:, 0, 20] = obs_batch[:, 27]                           # BOOST [0, 1]
        kv[:, 0, 21] = obs_batch[:, 34]                           # DEMO
        kv[:, 0, 22] = obs_batch[:, 28]                           # ON_GROUND
        kv[:, 0, 23] = obs_batch[:, 29]                           # HAS_FLIP

        # --- Entité 1 : Adversaire (YBot) ---
        kv[:, 1, 2] = 1.0  # IS_OPP
        kv[:, 1, 5:8] = obs_batch[:, 52:55] * self._pos_scale
        kv[:, 1, 8:11] = obs_batch[:, 61:64]
        kv[:, 1, 11:14] = obs_batch[:, 55:58]
        kv[:, 1, 14:17] = obs_batch[:, 58:61]
        kv[:, 1, 17:20] = obs_batch[:, 64:67]
        kv[:, 1, 20] = obs_batch[:, 67]
        kv[:, 1, 21] = obs_batch[:, 70]
        kv[:, 1, 22] = obs_batch[:, 68]
        kv[:, 1, 23] = obs_batch[:, 69]

        # --- Entité 2 : Balle ---
        kv[:, 2, 3] = 1.0  # IS_BALL
        kv[:, 2, 5:8] = obs_batch[:, 0:3] * self._pos_scale
        kv[:, 2, 8:11] = obs_batch[:, 3:6] * _BALL_VEL_SCALE_NEXTO
        kv[:, 2, 17:20] = obs_batch[:, 6:9]

        # --- Entités 3..36 : 34 pads de boost ---
        kv[:, 3:37, 4] = 1.0                                      # IS_BOOST
        kv[:, 3:37, 5:8] = self._boost_pos.unsqueeze(0)           # POS / 2300
        kv[:, 3:37, 20] = self._boost_amt.unsqueeze(0)            # 0.12 ou 1.0
        # Dans NextoObsBuilder, DEMO sur les pads = 1.0 si disponible (timer == 0), 0.0 sinon
        kv[:, 3:37, 21] = (obs_batch[:, 81:115] <= 1e-4).float()

        # --- Query q : features Self + dernière action (8D) ---
        q[:, 0, :24] = kv[:, 0, :]
        q[:, 0, 24:32] = obs_batch[:, 44:52]

        # --- Conversion en coordonnées relatives (identique à NextoObsBuilder.convert_to_relative) ---
        kv[:, :, 5:8] = kv[:, :, 5:8] - q[:, :, 5:8]
        fwd = q[:, :, 11:14]
        theta = torch.atan2(fwd[..., 0], fwd[..., 1]).unsqueeze(-1)  # (B, 1, 1)
        ct = torch.cos(theta)
        st = torch.sin(theta)
        xs = kv[:, :, 5:20:3]
        ys = kv[:, :, 6:20:3]
        nx = ct * xs - st * ys
        ny = st * xs + ct * ys
        kv[:, :, 5:20:3] = nx
        kv[:, :, 6:20:3] = ny

        return q, kv, m

    @torch.no_grad()
    def logits_batch(self, obs_batch: torch.Tensor) -> torch.Tensor:
        """Retourne les logits `(B, 90)` exacts de Nexto."""
        q, kv, m = self.obs115_vers_nexto(obs_batch)
        x, _, _ = self._earl(q, kv, m)
        emb = self._emb_conv(F.relu(x))  # (B, 1, D)
        return torch.einsum("ad,bpd->bpa", self._action_emb, emb)[:, 0, :]

    @torch.no_grad()
    def choisir_actions_batch(
        self,
        obs_list: Sequence[np.ndarray],
        beta: Optional[float] = None,
    ) -> np.ndarray:
        """Prend une liste de `B` obs `115D` et retourne `B` indices encodés `[100..189]` (table Nexto)."""
        if not obs_list:
            return np.zeros((0, 1), dtype=np.int64)

        b_val = self.beta if beta is None else float(beta)
        obs_t = torch.as_tensor(np.asarray(obs_list, dtype=np.float32), dtype=torch.float32, device=self.device)
        logits = self.logits_batch(obs_t)

        if b_val >= 1.0:
            idxs = logits.argmax(dim=-1)
        elif b_val <= -1.0:
            idxs = logits.argmin(dim=-1)
        elif b_val == 0.0:
            idxs = torch.randint(0, logits.shape[-1], (logits.shape[0],), device=self.device)
        else:
            temp = math.log((b_val + 1.0) / (1.0 - b_val), 3.0)
            probs = F.softmax(logits * temp, dim=-1)
            idxs = torch.multinomial(probs, num_samples=1).squeeze(-1)

        return (idxs.cpu().numpy().astype(np.int64) + OFFSET_ACTIONS_NEXTO).reshape(-1, 1)


class ControleurContreNexto(AgentController):
    """Contrôleur 1v1 YBot (PPO + Prédicteur v2.0.1) vs Nexto (GPU batché).

    - Délègue 100 % de la boucle PPO, des checkpoints (`--reprendre`) et du prédicteur au `PPOAgentController`
      interne en mode natif (`subcontroller_mode=False`).
    - Alterne automatiquement le côté de YBot (Bleu / Orange) à chaque reset d'arène pour préserver
      une symétrie parfaite tout en jouant exclusivement contre Nexto.
    """

    def __init__(self, ppo_controller: Any, nexto: NextoAdversaire) -> None:
        super().__init__()
        self.ppo = ppo_controller
        self.nexto = nexto
        # Map `env_id -> index (0 ou 1)` de la voiture contrôlée par YBot dans cet épisode
        self._ybot_slot: Dict[int, int] = {}
        self._ybot_agent_id: Dict[int, str] = {}

    @property
    def config_model(self):
        return self.ppo.config_model

    def _slot_ybot(self, env_id: int, n_agents: int) -> int:
        if env_id not in self._ybot_slot:
            self._ybot_slot[env_id] = env_id % max(1, n_agents)
        return self._ybot_slot[env_id] % max(1, n_agents)

    def load(self, config_obj: DerivedAgentControllerConfig) -> None:
        self.ppo.load(config_obj)

    def set_space_types(self, env_spaces_data_dict: Dict[int, Dict[str, Any]]) -> None:
        self.ppo.set_space_types(env_spaces_data_dict)

    def get_env_actions(
        self,
        env_obs_data_dict: Dict[int, Tuple[List[str], List[np.ndarray]]],
        env_state_info_dict: Dict[int, Tuple[Any, Any, Any, Any]],
    ) -> Tuple[int, Dict[int, EnvAction]]:
        ybot_obs_dict: Dict[int, Tuple[List[str], List[np.ndarray]]] = {}
        ybot_state_dict: Dict[int, Tuple[Any, Any, Any, Any]] = {}
        nexto_queries: List[Tuple[int, int, np.ndarray]] = []  # (env_id, slot_nexto, obs)

        for env_id, (agent_ids, obs_list) in env_obs_data_dict.items():
            n_ag = len(agent_ids)
            if n_ag <= 1:
                ybot_obs_dict[env_id] = (agent_ids, obs_list)
                ybot_state_dict[env_id] = env_state_info_dict[env_id]
                if n_ag == 1:
                    self._ybot_agent_id[env_id] = agent_ids[0]
                continue

            slot = self._slot_ybot(env_id, n_ag)
            y_id = agent_ids[slot]
            self._ybot_agent_id[env_id] = y_id

            ybot_obs_dict[env_id] = ([y_id], [obs_list[slot]])
            shared, st, term, trunc = env_state_info_dict[env_id]
            term_f = {y_id: term[y_id]} if (term is not None and y_id in term) else term
            trunc_f = {y_id: trunc[y_id]} if (trunc is not None and y_id in trunc) else trunc
            ybot_state_dict[env_id] = (shared, st, term_f, trunc_f)

            for idx_other in range(n_ag):
                if idx_other != slot:
                    nexto_queries.append((env_id, idx_other, obs_list[idx_other]))

        n_new, ppo_env_actions = self.ppo.get_env_actions(ybot_obs_dict, ybot_state_dict)

        # Identifie les environnements qui font STEP (ceux qui font RESET alternent simplement de côté)
        nexto_obs_batch: List[np.ndarray] = []
        nexto_meta: List[Tuple[int, int]] = []
        for env_id, slot_n, obs_n in nexto_queries:
            act_ppo = ppo_env_actions.get(env_id)
            if act_ppo is not None and isinstance(act_ppo, EnvAction.STEP):
                nexto_obs_batch.append(obs_n)
                nexto_meta.append((env_id, slot_n))

        nexto_actions_map: Dict[Tuple[int, int], np.ndarray] = {}
        if nexto_obs_batch:
            acts_arr = self.nexto.choisir_actions_batch(nexto_obs_batch)
            for (env_id, slot_n), act_row in zip(nexto_meta, acts_arr):
                nexto_actions_map[(env_id, slot_n)] = act_row

        merged_actions: Dict[int, EnvAction] = {}
        for env_id, act_ppo in ppo_env_actions.items():
            if not isinstance(act_ppo, EnvAction.STEP):
                # Sur RESET, on alterne le côté Bleu / Orange de YBot pour le prochain épisode
                if isinstance(act_ppo, EnvAction.RESET) and env_id in self._ybot_slot:
                    self._ybot_slot[env_id] = 1 - self._ybot_slot[env_id]
                merged_actions[env_id] = act_ppo
                continue

            agent_ids, _ = env_obs_data_dict[env_id]
            n_ag = len(agent_ids)
            if n_ag <= 1:
                merged_actions[env_id] = act_ppo
                continue

            slot = self._slot_ybot(env_id, n_ag)
            y_act = act_ppo.action_list[0]
            full_list: List[np.ndarray] = []
            for idx in range(n_ag):
                if idx == slot:
                    full_list.append(y_act)
                else:
                    full_list.append(nexto_actions_map[(env_id, idx)])
            merged_actions[env_id] = EnvAction.STEP(action_list=full_list)

        return n_new, merged_actions

    def process_timestep_data(
        self,
        timestep_data: Dict[int, Tuple[List[Timestep], Any, Any]],
    ) -> None:
        filtered: Dict[int, Tuple[List[Timestep], Any, Any]] = {}
        for env_id, (ts_list, shared_info, state) in timestep_data.items():
            y_id = self._ybot_agent_id.get(env_id)
            if y_id is None or len(ts_list) <= 1:
                filtered[env_id] = (ts_list, shared_info, state)
            else:
                y_ts = [ts for ts in ts_list if ts.agent_id == y_id]
                filtered[env_id] = (y_ts, shared_info, state)
        self.ppo.process_timestep_data(filtered)

    def handle_env_closes(self, env_close_reason_dict: Dict[int, EnvCloseReason]) -> None:
        for env_id in env_close_reason_dict:
            self._ybot_slot.pop(env_id, None)
            self._ybot_agent_id.pop(env_id, None)
        self.ppo.handle_env_closes(env_close_reason_dict)

    def save_checkpoint(self) -> None:
        self.ppo.save_checkpoint()

    def cleanup(self) -> None:
        self.ppo.cleanup()
