"""Architecture Double Modèle v2.0.1 pour YBot (Prédicteur T+1..10s + Décision ResNet-MLP 175D).

Cohérence Phase 1 / Phase 2 :
  - Le modèle décisionnel (Actor & Critic) possède toujours une entrée de `175D = 115D (jeu) + 60D (prédictions)`.
  - En **Phase 1** (`phase == 1`) :
      * Les 60 entrées prédictives reçoivent un vecteur nul `zeros(B, 60)` -> impact mathématiquement
        strictement nul sur la décision (`W[:, 115:] @ 0 = 0`) et gradient nul sur `W[:, 115:]`.
      * La politique décide donc 100 % à partir des 115 données actuelles du jeu.
  - En **Phase 2** (`phase == 2`) :
      * Les 60 entrées prédictives reçoivent `predicteur(obs_115).detach()` (10 checkpoints T+1..10s
        de positions futures balle + adversaire).
      * Comme `in_proj.weight[:, 115:]` est initialisé à petite échelle (`PRED_INIT_GAIN = 0.01`),
        l'activation de la Phase 2 se fait sans aucun choc sur la politique apprise en Phase 1.
  - **Rétrocompatibilité complète** : `charger_modele()` détecte automatiquement les anciens checkpoints
    v1.1.x (`taille_prediction == 0`, 115D) et les nouveaux checkpoints v2.0.1 (`175D + prédicteur`),
    assurant la compatibilité immédiate avec RL Forge (Vue 3D, Play 1v1) et RLBot v5 (Heroic).
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from env_jeu import NB_ACTIONS, TABLE_ACTIONS_92, TAILLE_OBSERVATION
from predicteur import PredicteurTrajectoire


@dataclass
class ContexteDeuxPhases:
    """Conteneur léger partagé entre Actor, Critic et EntraineurPredicteur (hors `nn.Module` pour isoler les optimiseurs)."""

    predicteur: Optional[PredicteurTrajectoire] = None
    phase: int = 1


def _init_orthogonale(couche: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(couche.weight, gain=gain)
    nn.init.constant_(couche.bias, 0.0)


class BlocResNet(nn.Module):
    """Bloc résiduel Pre-Norm : x + Linear2(SiLU(Linear1(LayerNorm(x))))."""

    def __init__(self, dim: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, dtype=dtype)
        self.fc1 = nn.Linear(dim, dim, dtype=dtype)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim, dtype=dtype)
        _init_orthogonale(self.fc1, gain=math.sqrt(2.0))
        _init_orthogonale(self.fc2, gain=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class TroncResNet(nn.Module):
    """Tronc ResNet-MLP : Linear((115 + 60) -> 336) -> SiLU -> 2×BlocResNet -> LayerNorm."""

    def __init__(
        self,
        taille_entree: int = TAILLE_OBSERVATION,
        taille_prediction: int = config.TAILLE_PREDICTION,
        dim: int = config.RESNET_DIM,
        nb_blocs: int = config.RESNET_BLOCS,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.taille_entree = int(taille_entree)
        self.taille_prediction = int(taille_prediction)
        total_in = self.taille_entree + self.taille_prediction

        self.in_proj = nn.Linear(total_in, dim, dtype=dtype)
        self.in_act = nn.SiLU()
        self.blocs = nn.ModuleList([BlocResNet(dim, dtype=dtype) for _ in range(nb_blocs)])
        self.out_norm = nn.LayerNorm(dim, dtype=dtype)

        _init_orthogonale(self.in_proj, gain=math.sqrt(2.0))
        # Initialise les poids des 60 entrées prédictives à très faible gain pour une transition Phase 1 -> 2 sans choc
        if self.taille_prediction > 0:
            with torch.no_grad():
                nn.init.orthogonal_(self.in_proj.weight[:, self.taille_entree :], gain=config.PRED_INIT_GAIN)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_act(self.in_proj(x))
        for bloc in self.blocs:
            h = bloc(h)
        return self.out_norm(h)


def assembler_entree_decision(
    obs: torch.Tensor,
    taille_prediction: int,
    contexte: Optional[ContexteDeuxPhases],
) -> torch.Tensor:
    """Construit l'entrée du modèle décisionnel selon la phase active :
      - `taille_prediction == 0` (modèle legacy v1.1.x) : retourne `obs` (115D).
      - Phase 1 : concatène `[obs, zeros(60)]` -> impact strictement nul sur la décision.
      - Phase 2 : concatène `[obs, predicteur(obs).detach()]` -> décisions basées sur présent + futur T+1..10s.
    """
    if taille_prediction <= 0:
        return obs

    if contexte is not None and contexte.phase >= 2 and contexte.predicteur is not None:
        pred_mod = contexte.predicteur
        if next(pred_mod.parameters()).device != obs.device:
            pred_mod.to(obs.device)
        was_training = pred_mod.training
        if was_training:
            pred_mod.eval()
        with torch.no_grad():
            pred = pred_mod(obs.float()).to(dtype=obs.dtype)
        if was_training:
            pred_mod.train()
    else:
        pred = torch.zeros((*obs.shape[:-1], taille_prediction), device=obs.device, dtype=obs.dtype)

    return torch.cat((obs, pred), dim=-1)


class MonModele(nn.Module):
    """Politique YBot autonome (v2.0.1 double modèle & rétrocompatible v1.1.x) : obs (115,) -> logits (92,)."""

    def __init__(
        self,
        taille_entree: int = TAILLE_OBSERVATION,
        nb_actions: int = NB_ACTIONS,
        dim: int = config.RESNET_DIM,
        nb_blocs: int = config.RESNET_BLOCS,
        taille_prediction: int = config.TAILLE_PREDICTION,
        contexte: Optional[ContexteDeuxPhases] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.tronc = TroncResNet(
            taille_entree=taille_entree,
            taille_prediction=taille_prediction,
            dim=dim,
            nb_blocs=nb_blocs,
            dtype=dtype,
        )
        self.tete = nn.Linear(dim, nb_actions, dtype=dtype)
        _init_orthogonale(self.tete, gain=0.01)

        self.taille_entree = int(taille_entree)
        self.taille_prediction = int(taille_prediction)
        self.nb_actions = int(nb_actions)
        self.dim = int(dim)
        self.nb_blocs = int(nb_blocs)
        # Stocké dans un conteneur Python (non enregistré comme sous-module nn.Module -> optimiseur PPO isolé !)
        self._ctx_box: list[Optional[ContexteDeuxPhases]] = [contexte]

    @property
    def contexte(self) -> Optional[ContexteDeuxPhases]:
        return self._ctx_box[0]

    @contexte.setter
    def contexte(self, val: Optional[ContexteDeuxPhases]) -> None:
        self._ctx_box[0] = val

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        entree = assembler_entree_decision(obs, self.taille_prediction, self._ctx_box[0])
        return self.tete(self.tronc(entree))


def _amp_ctx(device: torch.device):
    if config.USE_BF16_AMP and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def creer_resnet_actor_critic(
    obs_dim: int,
    n_actions: int,
    dtype: torch.dtype,
    device: torch.device,
    contexte: Optional[ContexteDeuxPhases] = None,
    taille_prediction: int = config.TAILLE_PREDICTION,
):
    """Fabrique `Actor` et `Critic` décisionnels 175D (115D jeu + 60D prédictions) connectés au `ContexteDeuxPhases`."""
    from rlgym_learn_algos.ppo import Actor, Critic

    ctx = contexte if contexte is not None else ContexteDeuxPhases(predicteur=None, phase=1)

    class ResNetActor(Actor[str, np.ndarray, np.ndarray]):
        def __init__(self) -> None:
            super().__init__()
            self.device = device
            self.dtype = dtype
            self.net = MonModele(
                taille_entree=obs_dim,
                nb_actions=n_actions,
                dim=config.RESNET_DIM,
                nb_blocs=config.RESNET_BLOCS,
                taille_prediction=taille_prediction,
                contexte=ctx,
                dtype=dtype,
            ).to(device)

        def _logits(self, obs_list: Sequence[np.ndarray] | torch.Tensor) -> torch.Tensor:
            if isinstance(obs_list, torch.Tensor):
                obs = obs_list.to(device=self.device, dtype=self.dtype, non_blocking=True)
            else:
                obs = torch.as_tensor(np.asarray(obs_list), dtype=self.dtype, device=self.device)
            with _amp_ctx(self.device):
                logits = self.net(obs)
            return logits.float()

        def get_actions(
            self,
            agent_id_list: Sequence[str],
            obs_list: Sequence[np.ndarray] | torch.Tensor,
            **kwargs: Any,
        ) -> Tuple[Iterable[np.ndarray], torch.Tensor]:
            logits = self._logits(obs_list)
            if kwargs.get("deterministic"):
                action = logits.argmax(dim=-1, keepdim=True).cpu().numpy()
                return action, torch.zeros(len(action), dtype=self.dtype)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            action = torch.multinomial(probs, 1, True)
            chosen_lp = log_probs.gather(-1, action).squeeze(-1)
            return action.cpu().numpy(), chosen_lp.to(device="cpu", non_blocking=True)

        def get_backprop_data(
            self,
            agent_id_list: Sequence[str],
            obs_list: Sequence[np.ndarray] | torch.Tensor,
            action_list: Sequence[np.ndarray] | torch.Tensor,
            **kwargs: Any,
        ):
            logits = self._logits(obs_list)
            if isinstance(action_list, torch.Tensor):
                actions_tensor = action_list.to(device=self.device, dtype=torch.int64, non_blocking=True)
            else:
                actions_tensor = torch.as_tensor(np.asarray(action_list), dtype=torch.int64, device=self.device)
            if actions_tensor.ndim == 1:
                actions_tensor = actions_tensor.unsqueeze(-1)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            entropy = -(log_probs * probs).sum(dim=-1)
            action_log_probs = log_probs.gather(-1, actions_tensor)
            return action_log_probs, entropy.mean()

    class ResNetCritic(Critic[str, np.ndarray]):
        def __init__(self) -> None:
            super().__init__()
            self.device = device
            self.dtype = dtype
            self.taille_prediction = int(taille_prediction)
            self._ctx_box: list[Optional[ContexteDeuxPhases]] = [ctx]
            self.tronc = TroncResNet(
                taille_entree=obs_dim,
                taille_prediction=taille_prediction,
                dim=config.RESNET_DIM,
                nb_blocs=config.RESNET_BLOCS,
                dtype=dtype,
            ).to(device)
            self.tete = nn.Linear(config.RESNET_DIM, 1, dtype=dtype).to(device)
            _init_orthogonale(self.tete, gain=1.0)

        def forward(
            self,
            agent_id_list: Sequence[str],
            obs_list: Sequence[np.ndarray] | torch.Tensor,
        ) -> torch.Tensor:
            if isinstance(obs_list, torch.Tensor):
                obs = obs_list.to(device=self.device, dtype=self.dtype, non_blocking=True)
            else:
                obs = torch.as_tensor(np.asarray(obs_list), dtype=self.dtype, device=self.device)
            entree = assembler_entree_decision(obs, self.taille_prediction, self._ctx_box[0])
            with _amp_ctx(self.device):
                val = self.tete(self.tronc(entree))
            return val.float()

    return ResNetActor(), ResNetCritic()


def sauvegarder_modele(
    modele: Any,
    chemin: Path | str = config.CHEMIN_MODELE,
    infos: Dict[str, Any] | None = None,
    predicteur: Optional[PredicteurTrajectoire] = None,
    phase: Optional[int] = None,
) -> Path:
    """Export atomique (`exports/model.pt`) autonome : embarque le modèle décisionnel ET le prédicteur."""
    dest = Path(chemin)
    dest.parent.mkdir(parents=True, exist_ok=True)

    net = modele.net if hasattr(modele, "net") else modele
    state_dict = net.state_dict() if hasattr(net, "state_dict") else net
    poids_cpu = {k: v.detach().cpu().float() for k, v in state_dict.items()}

    ctx = getattr(net, "contexte", None)
    pred_mod = predicteur if predicteur is not None else (ctx.predicteur if ctx is not None else None)
    phase_val = int(phase) if phase is not None else (int(ctx.phase) if ctx is not None else 1)
    taille_pred = int(getattr(net, "taille_prediction", 0))

    paquet: Dict[str, Any] = {
        "version": config.VERSION_YBOT,
        "architecture": "ybot_v2_dual_resnet" if taille_pred > 0 else "ybot_resnet_1m",
        "state_dict": poids_cpu,
        "taille_entree": int(getattr(net, "taille_entree", TAILLE_OBSERVATION)),
        "taille_prediction": taille_pred,
        "nb_actions": int(getattr(net, "nb_actions", NB_ACTIONS)),
        "dim": int(getattr(net, "dim", config.RESNET_DIM)),
        "nb_blocs": int(getattr(net, "nb_blocs", config.RESNET_BLOCS)),
        "phase": phase_val,
        "table_actions": TABLE_ACTIONS_92.tolist(),
        "infos": infos or {},
    }

    if pred_mod is not None and taille_pred > 0:
        paquet["predicteur_state_dict"] = {
            k: v.detach().cpu().float() for k, v in pred_mod.state_dict().items()
        }
        paquet["pred_dim"] = int(pred_mod.dim)
        paquet["pred_blocs"] = int(pred_mod.nb_blocs)
        paquet["nb_checkpoints_pred"] = int(pred_mod.nb_checkpoints)

    tmp = dest.with_suffix(".pt.tmp")
    torch.save(paquet, tmp)
    tmp.replace(dest)
    return dest


def charger_modele(
    chemin: Path | str = config.CHEMIN_MODELE,
    device: str = "cpu",
) -> Tuple[MonModele, Dict[str, Any]]:
    """Charge `exports/model.pt` (v2.0.1 double modèle OU legacy v1.1.x) et retourne `(modele, infos)`."""
    paquet = torch.load(Path(chemin), map_location=device, weights_only=False)
    taille_entree = int(paquet["taille_entree"])
    state_dict = paquet["state_dict"]

    # Détection automatique v2.0.1 vs v1.1.x (d'après la largeur réelle de `tronc.in_proj.weight`)
    if "taille_prediction" in paquet:
        taille_pred = int(paquet["taille_prediction"])
    else:
        w_in = state_dict.get("tronc.in_proj.weight")
        taille_pred = max(0, int(w_in.shape[1]) - taille_entree) if w_in is not None else 0

    ctx: Optional[ContexteDeuxPhases] = None
    if taille_pred > 0:
        pred_mod: Optional[PredicteurTrajectoire] = None
        if "predicteur_state_dict" in paquet:
            pred_mod = PredicteurTrajectoire(
                taille_entree=taille_entree,
                nb_checkpoints=int(paquet.get("nb_checkpoints_pred", config.NB_CHECKPOINTS_PRED)),
                dim=int(paquet.get("pred_dim", config.PRED_DIM)),
                nb_blocs=int(paquet.get("pred_blocs", config.PRED_BLOCS)),
            ).to(device)
            pred_mod.load_state_dict(paquet["predicteur_state_dict"])
            pred_mod.eval()
        ctx = ContexteDeuxPhases(predicteur=pred_mod, phase=int(paquet.get("phase", 1)))

    modele = MonModele(
        taille_entree=taille_entree,
        nb_actions=int(paquet["nb_actions"]),
        dim=int(paquet.get("dim", config.RESNET_DIM)),
        nb_blocs=int(paquet.get("nb_blocs", config.RESNET_BLOCS)),
        taille_prediction=taille_pred,
        contexte=ctx,
    ).to(device)
    modele.load_state_dict(state_dict)
    modele.eval()
    return modele, dict(paquet.get("infos", {}))


@torch.no_grad()
def choisir_action(
    modele: MonModele,
    obs: np.ndarray,
    deterministe: bool = True,
) -> np.ndarray:
    """Inférence d'un agent : `obs (115,)` -> action `np.ndarray([idx], dtype=int64)`."""
    device = next(modele.parameters()).device
    t = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0).to(device)
    logits = modele(t).squeeze(0)
    if deterministe:
        idx = int(torch.argmax(logits).item())
    else:
        probs = F.softmax(logits, dim=-1)
        idx = int(torch.multinomial(probs, num_samples=1).item())
    return np.array([idx], dtype=np.int64)
