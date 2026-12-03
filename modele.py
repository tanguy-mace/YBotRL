"""Architecture ResNet-MLP haute vitesse pour YBot (~1,02 M paramètres AU TOTAL).

Améliorations d'ingénierie par rapport à RL-test-1 v2 :
  - ~525k params Actor + ~494k params Critic = ~1,02 M params AU TOTAL (`dim=336` aligné 16, `2` blocs ResNet)
    -> 3,3× plus léger, conçu pour saturer les Tensor Cores BF16 de la RTX 5060 et pousser le SPS.
  - PAS de `LayerNorm(115)` sur l'observation brute (évite que les 34 timers de pads ne décalent les positions) :
    `LayerNorm` uniquement sur les couches cachées 336D.
  - Initialisation orthogonale (CleanRL / PPO 37 détails) : gain sqrt(2) caché, 0.01 sur `fc2` résiduel et tête Actor,
    1.0 sur tête Critic -> entropie initiale maximale ln(92) ≈ 4.52.
  - Travail direct en `logits` + `log_softmax` (aucun aller-retour `softmax -> clamp -> probs_to_logits`).
  - Autocast `bfloat16` sur CUDA (Master weights & logits finaux en `float32`).
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from env_jeu import NB_ACTIONS, TABLE_ACTIONS_92, TAILLE_OBSERVATION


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
    """Tronc ResNet-MLP sans déformation d'entrée : Linear(115->336) -> SiLU -> 2×BlocResNet -> LayerNorm."""

    def __init__(
        self,
        taille_entree: int = TAILLE_OBSERVATION,
        dim: int = config.RESNET_DIM,
        nb_blocs: int = config.RESNET_BLOCS,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(taille_entree, dim, dtype=dtype)
        self.in_act = nn.SiLU()
        self.blocs = nn.ModuleList([BlocResNet(dim, dtype=dtype) for _ in range(nb_blocs)])
        self.out_norm = nn.LayerNorm(dim, dtype=dtype)
        _init_orthogonale(self.in_proj, gain=math.sqrt(2.0))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.in_act(self.in_proj(obs))
        for bloc in self.blocs:
            h = bloc(h)
        return self.out_norm(h)


class MonModele(nn.Module):
    """Politique YBot autonome : obs (115,) -> logits (92,) (ou probabilités via `probs()`)."""

    def __init__(
        self,
        taille_entree: int = TAILLE_OBSERVATION,
        nb_actions: int = NB_ACTIONS,
        dim: int = config.RESNET_DIM,
        nb_blocs: int = config.RESNET_BLOCS,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.tronc = TroncResNet(taille_entree=taille_entree, dim=dim, nb_blocs=nb_blocs, dtype=dtype)
        self.tete = nn.Linear(dim, nb_actions, dtype=dtype)
        _init_orthogonale(self.tete, gain=0.01)
        self.taille_entree = taille_entree
        self.nb_actions = nb_actions
        self.dim = dim
        self.nb_blocs = nb_blocs

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.tete(self.tronc(obs))


def _amp_ctx(device: torch.device):
    if config.USE_BF16_AMP and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def creer_resnet_actor_critic(
    obs_dim: int,
    n_actions: int,
    dtype: torch.dtype,
    device: torch.device,
):
    """Fabrique `Actor` (~525k) et `Critic` (~494k) = ~1,02 M paramètres AU TOTAL avec logits directs & BF16."""
    from rlgym_learn_algos.ppo import Actor, Critic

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
            self.tronc = TroncResNet(
                taille_entree=obs_dim,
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
            with _amp_ctx(self.device):
                val = self.tete(self.tronc(obs))
            return val.float()

    return ResNetActor(), ResNetCritic()


def sauvegarder_modele(
    modele: Any,
    chemin: Path | str = config.CHEMIN_MODELE,
    infos: Dict[str, Any] | None = None,
) -> Path:
    """Export atomique (`exports/model.pt`) autonome pour RL Forge (Vue 3D & Jouer 1v1 Manette)."""
    dest = Path(chemin)
    dest.parent.mkdir(parents=True, exist_ok=True)

    net = modele.net if hasattr(modele, "net") else modele
    state_dict = net.state_dict() if hasattr(net, "state_dict") else net
    poids_cpu = {k: v.detach().cpu().float() for k, v in state_dict.items()}

    paquet = {
        "architecture": "ybot_resnet_1m",
        "state_dict": poids_cpu,
        "taille_entree": getattr(net, "taille_entree", TAILLE_OBSERVATION),
        "nb_actions": getattr(net, "nb_actions", NB_ACTIONS),
        "dim": getattr(net, "dim", config.RESNET_DIM),
        "nb_blocs": getattr(net, "nb_blocs", config.RESNET_BLOCS),
        "table_actions": TABLE_ACTIONS_92.tolist(),
        "infos": infos or {},
    }

    tmp = dest.with_suffix(".pt.tmp")
    torch.save(paquet, tmp)
    tmp.replace(dest)
    return dest


def charger_modele(
    chemin: Path | str = config.CHEMIN_MODELE,
    device: str = "cpu",
) -> Tuple[MonModele, Dict[str, Any]]:
    """Charge `exports/model.pt` sur CPU ou GPU et retourne `(modele, infos)`."""
    paquet = torch.load(Path(chemin), map_location=device, weights_only=False)
    modele = MonModele(
        taille_entree=int(paquet["taille_entree"]),
        nb_actions=int(paquet["nb_actions"]),
        dim=int(paquet.get("dim", config.RESNET_DIM)),
        nb_blocs=int(paquet.get("nb_blocs", config.RESNET_BLOCS)),
    ).to(device)
    modele.load_state_dict(paquet["state_dict"])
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
