"""Modèle 1 (Prédicteur de trajectoires futures T+1s..T+10s) et son entraîneur en ligne — YBotRL v2.0.1.

Rôle :
  - Prend en entrée l'observation canonique du jeu à l'instant T (`obs_115`, symétrique Bleu/Orange).
  - Prédit 10 checkpoints espacés de 1 seconde (T+1s, T+2s, ..., T+10s), chacun contenant 6 valeurs :
        [ball_x, ball_y, ball_z, enemy_x, enemy_y, enemy_z]
    dans la même normalisation canonique que `MonObservation` (x/4096, y/6000, z/2044).
  - S'entraîne EN PERMANENCE (en Phase 1 ET en Phase 2) sur les trajectoires fraîches collectées par PPO,
    avec séparation stricte par trajectoires (90 % train / 10 % validation) pour mesurer sans biais
    l'erreur réelle en Unreal Units (uu) et le taux de réussite dans la marge d'erreur.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rlgym.rocket_league import common_values

import config

# Indices dans le vecteur d'observation 115D (`env_jeu.MonObservation`) :
#   [0, 1, 2]    = position normalisée de la balle (bx, by, bz)
#   [52, 53, 54] = position normalisée de l'adversaire (ex, ey, ez)
INDICES_CIBLES_OBS = (0, 1, 2, 52, 53, 54)

# Facteurs de dénormalisation exacts pour calculer l'erreur physique en Unreal Units (uu)
ECHELLE_XYZ_UU = np.array(
    [
        float(common_values.SIDE_WALL_X),  # 4096 uu
        float(common_values.BACK_NET_Y),   # 6000 uu
        float(common_values.CEILING_Z),    # 2044 uu
    ],
    dtype=np.float32,
)


def marges_erreur_par_horizon_uu() -> np.ndarray:
    """Retourne les marges d'erreur (en uu) pour chaque checkpoint h = 1..NB_CHECKPOINTS_PRED."""
    h = np.arange(config.NB_CHECKPOINTS_PRED, dtype=np.float32)
    return config.PRED_MARGE_BASE_UU + h * config.PRED_MARGE_PAS_UU


def _init_orthogonale(couche: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(couche.weight, gain=gain)
    if couche.bias is not None:
        nn.init.zeros_(couche.bias)


class BlocPredicteur(nn.Module):
    """Bloc résiduel Pre-Norm compact (LayerNorm -> Linear -> SiLU -> Linear + skip)."""

    def __init__(self, dim: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, dtype=dtype)
        self.fc1 = nn.Linear(dim, dim, dtype=dtype)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim, dtype=dtype)
        _init_orthogonale(self.fc1, gain=math.sqrt(2.0))
        _init_orthogonale(self.fc2, gain=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class PredicteurTrajectoire(nn.Module):
    """Réseau supervisé en ligne : obs_115 (T) -> 60D = 10 checkpoints (T+1s..T+10s) × (ball_xyz, enemy_xyz)."""

    def __init__(
        self,
        taille_entree: int = 115,
        nb_checkpoints: int = config.NB_CHECKPOINTS_PRED,
        dim: int = config.PRED_DIM,
        nb_blocs: int = config.PRED_BLOCS,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.taille_entree = int(taille_entree)
        self.nb_checkpoints = int(nb_checkpoints)
        self.taille_sortie = self.nb_checkpoints * config.DIM_PAR_CHECKPOINT
        self.dim = int(dim)
        self.nb_blocs = int(nb_blocs)

        self.in_proj = nn.Linear(self.taille_entree, self.dim, dtype=dtype)
        self.in_act = nn.SiLU()
        self.blocs = nn.ModuleList([BlocPredicteur(self.dim, dtype=dtype) for _ in range(self.nb_blocs)])
        self.out_norm = nn.LayerNorm(self.dim, dtype=dtype)
        self.tete = nn.Linear(self.dim, self.taille_sortie, dtype=dtype)

        _init_orthogonale(self.in_proj, gain=math.sqrt(2.0))
        _init_orthogonale(self.tete, gain=0.1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Retourne un tenseur plat `(..., 60)` borné dans les limites physiques du stade."""
        h = self.in_act(self.in_proj(obs))
        for bloc in self.blocs:
            h = bloc(h)
        brut = self.tete(self.out_norm(h))
        # Mise en forme (..., H, 6) pour borner x, y dans [-1, 1] (tanh) et z dans [0, 1] (sigmoid)
        forme = brut.shape[:-1] + (self.nb_checkpoints, config.DIM_PAR_CHECKPOINT)
        vue = brut.view(forme)
        bx_by = torch.tanh(vue[..., 0:2])
        bz = torch.sigmoid(vue[..., 2:3])
        ex_ey = torch.tanh(vue[..., 3:5])
        ez = torch.sigmoid(vue[..., 5:6])
        borne = torch.cat((bx_by, bz, ex_ey, ez), dim=-1)
        return borne.reshape(brut.shape)


def extraire_dataset_trajectoires(
    trajectoires: Sequence[Any],
    steps_par_checkpoint: int = config.STEPS_PAR_SECONDE * config.PAS_CHECKPOINT_SEC,
    nb_checkpoints: int = config.NB_CHECKPOINTS_PRED,
    max_echantillons: int = config.PRED_MAX_ECHANTILLONS_ITER,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construit `(X_obs, Y_cibles, M_valide)` à partir d'une liste de `Trajectory` rlgym_learn.

    Pour chaque step `t` d'une trajectoire de longueur `L`, et chaque checkpoint `h = 1..nb_checkpoints`
    (décalage `d = h * steps_par_checkpoint`), si `t + d < L`, la cible exacte est extraite de
    `obs_seq[t + d, [0, 1, 2, 52, 53, 54]]` avec `M_valide[t, h - 1] = 1.0`.
    Si l'épisode s'est terminé avant `t + d`, `M_valide[t, h - 1] = 0.0` (aucune cible inventée).
    """
    if rng is None:
        rng = np.random.default_rng()

    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    m_parts: List[np.ndarray] = []

    idx_cibles = np.asarray(INDICES_CIBLES_OBS, dtype=np.int64)
    offsets = [(h + 1) * steps_par_checkpoint for h in range(nb_checkpoints)]
    min_offset = offsets[0]

    for traj in trajectoires:
        obs_list = getattr(traj, "obs_list", None)
        if not obs_list:
            continue
        final_obs = getattr(traj, "final_obs", None)
        if final_obs is not None:
            seq = np.asarray(list(obs_list) + [final_obs], dtype=np.float32)
        else:
            seq = np.asarray(obs_list, dtype=np.float32)

        L = seq.shape[0]
        # Il faut au moins `min_offset + 1` états pour disposer d'au moins 1 cible T+1s valide
        n_src = L - min_offset
        if n_src <= 0:
            continue

        pos_seq = seq[:, idx_cibles]  # (L, 6)
        x_t = seq[:n_src]             # (n_src, 115)
        y_t = np.zeros((n_src, nb_checkpoints, config.DIM_PAR_CHECKPOINT), dtype=np.float32)
        m_t = np.zeros((n_src, nb_checkpoints), dtype=np.float32)

        for h_idx, d in enumerate(offsets):
            n_valide = L - d
            if n_valide <= 0:
                break
            k = min(n_src, n_valide)
            y_t[:k, h_idx, :] = pos_seq[d : d + k]
            m_t[:k, h_idx] = 1.0

        x_parts.append(x_t)
        y_parts.append(y_t.reshape(n_src, nb_checkpoints * config.DIM_PAR_CHECKPOINT))
        m_parts.append(m_t)

    if not x_parts:
        return (
            np.zeros((0, 115), dtype=np.float32),
            np.zeros((0, nb_checkpoints * config.DIM_PAR_CHECKPOINT), dtype=np.float32),
            np.zeros((0, nb_checkpoints), dtype=np.float32),
        )

    X = np.concatenate(x_parts, axis=0)
    Y = np.concatenate(y_parts, axis=0)
    M = np.concatenate(m_parts, axis=0)

    if max_echantillons > 0 and X.shape[0] > max_echantillons:
        choix = rng.choice(X.shape[0], size=max_echantillons, replace=False)
        X = X[choix]
        Y = Y[choix]
        M = M[choix]

    return X, Y, M


@dataclass
class MetriquesPredicteur:
    """Bilan d'une passe d'entraînement + validation du modèle prédictif."""

    loss_train: float = 0.0
    loss_val: float = 0.0
    taux_reussite_pct: float = 0.0
    taux_reussite_balle_pct: float = 0.0
    taux_reussite_adv_pct: float = 0.0
    err_moy_uu: float = 0.0
    err_1s_uu: float = 0.0
    err_5s_uu: float = 0.0
    err_10s_uu: float = 0.0
    nb_echantillons_train: int = 0
    nb_echantillons_val: int = 0
    phase_active: int = 1
    bascule_phase2: bool = False


class EntraineurPredicteur:
    """Pilote l'entraînement continu du Modèle 1 et décide de la bascule automatique Phase 1 -> Phase 2."""

    def __init__(
        self,
        modele: PredicteurTrajectoire,
        device: torch.device,
        lr: float = config.PRED_LR,
        weight_decay: float = config.PRED_WEIGHT_DECAY,
        phase_initiale: int = 1,
    ) -> None:
        self.modele = modele.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(self.modele.parameters(), lr=lr, weight_decay=weight_decay)
        self.phase: int = int(phase_initiale)
        self.validations_reussies_consecutives: int = 0
        self.nb_mises_a_jour: int = 0
        self.dernieres_metriques = MetriquesPredicteur(phase_active=self.phase)
        self._rng = np.random.default_rng()

        # Pondération douce par horizon : +1s compte le plus (1.5) jusqu'à +10s (0.6), tous supervisés
        h = np.linspace(1.5, 0.6, config.NB_CHECKPOINTS_PRED, dtype=np.float32)
        self._poids_horizons = torch.from_numpy(h).to(device).view(1, config.NB_CHECKPOINTS_PRED, 1)
        self._echelle_uu = torch.from_numpy(ECHELLE_XYZ_UU).to(device).view(1, 1, 3)
        self._marges_uu = torch.from_numpy(marges_erreur_par_horizon_uu()).to(device).view(1, config.NB_CHECKPOINTS_PRED)

    def _calculer_loss(
        self,
        pred: torch.Tensor,
        cible: torch.Tensor,
        masque: torch.Tensor,
    ) -> torch.Tensor:
        B = pred.shape[0]
        p = pred.view(B, config.NB_CHECKPOINTS_PRED, config.DIM_PAR_CHECKPOINT)
        y = cible.view(B, config.NB_CHECKPOINTS_PRED, config.DIM_PAR_CHECKPOINT)
        m = masque.view(B, config.NB_CHECKPOINTS_PRED, 1)
        l_elem = F.smooth_l1_loss(p, y, beta=0.08, reduction="none") * self._poids_horizons
        l_masquee = (l_elem * m).sum()
        denom = (m * self._poids_horizons).sum().clamp_min(1.0) * float(config.DIM_PAR_CHECKPOINT)
        return l_masquee / denom

    @torch.no_grad()
    def evaluer(
        self,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        M_val: np.ndarray,
    ) -> Tuple[float, float, float, float, float, float, float, float]:
        """Évalue le prédicteur sur les trajectoires de validation en unités physiques (uu) et % de réussite."""
        if X_val.shape[0] == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        self.modele.eval()
        xt = torch.from_numpy(X_val).to(self.device)
        yt = torch.from_numpy(Y_val).to(self.device)
        mt = torch.from_numpy(M_val).to(self.device)

        preds_list = []
        bs = config.PRED_BATCH_SIZE
        for i in range(0, xt.shape[0], bs):
            preds_list.append(self.modele(xt[i : i + bs]))
        pred = torch.cat(preds_list, dim=0)

        loss_val = float(self._calculer_loss(pred, yt, mt).item())

        B = pred.shape[0]
        H = config.NB_CHECKPOINTS_PRED
        p = pred.view(B, H, 6)
        y = yt.view(B, H, 6)
        m_bool = mt > 0.5  # (B, H)

        err_balle = torch.linalg.norm((p[..., 0:3] - y[..., 0:3]) * self._echelle_uu, dim=-1)  # (B, H)
        err_adv = torch.linalg.norm((p[..., 3:6] - y[..., 3:6]) * self._echelle_uu, dim=-1)    # (B, H)

        ok_balle = (err_balle <= self._marges_uu) & m_bool
        ok_adv = (err_adv <= self._marges_uu) & m_bool
        ok_both = ok_balle & ok_adv

        n_valides = float(m_bool.sum().item())
        if n_valides <= 0.0:
            return loss_val, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        taux_balle = 100.0 * float(ok_balle.sum().item()) / n_valides
        taux_adv = 100.0 * float(ok_adv.sum().item()) / n_valides
        taux_global = 100.0 * float(ok_both.sum().item()) / n_valides

        err_comb = 0.5 * (err_balle + err_adv)
        err_moy = float(err_comb[m_bool].mean().item())

        def _err_horizon(h_idx: int) -> float:
            if h_idx >= H:
                return 0.0
            mh = m_bool[:, h_idx]
            if not bool(mh.any().item()):
                return 0.0
            return float(err_comb[mh, h_idx].mean().item())

        err_1s = _err_horizon(0)
        err_5s = _err_horizon(min(4, H - 1))
        err_10s = _err_horizon(H - 1)
        return loss_val, taux_global, taux_balle, taux_adv, err_moy, err_1s, err_5s, err_10s

    def entrainer_sur_trajectoires(
        self,
        trajectoires: Sequence[Any],
        timesteps_actuels: int,
    ) -> MetriquesPredicteur:
        """Extrait un split sans fuite (90 % train / 10 % val par trajectoires), entraîne et évalue."""
        n_traj = len(trajectoires)
        if n_traj == 0:
            return self.dernieres_metriques

        # Split strict PAR TRAJECTOIRE (évite toute fuite temporelle entre train et validation)
        indices = self._rng.permutation(n_traj)
        n_val_traj = max(1, int(round(n_traj * config.PRED_VAL_FRAC))) if n_traj >= 4 else 0
        val_trajs = [trajectoires[i] for i in indices[:n_val_traj]]
        train_trajs = [trajectoires[i] for i in indices[n_val_traj:]] if n_val_traj > 0 else list(trajectoires)

        X_tr, Y_tr, M_tr = extraire_dataset_trajectoires(
            train_trajs,
            max_echantillons=config.PRED_MAX_ECHANTILLONS_ITER,
            rng=self._rng,
        )
        if n_val_traj > 0:
            X_va, Y_va, M_va = extraire_dataset_trajectoires(
                val_trajs,
                max_echantillons=max(2048, config.PRED_MAX_ECHANTILLONS_ITER // 4),
                rng=self._rng,
            )
        else:
            X_va, Y_va, M_va = X_tr, Y_tr, M_tr

        if X_tr.shape[0] < 32:
            return self.dernieres_metriques

        self.modele.train()
        xt = torch.from_numpy(X_tr).to(self.device)
        yt = torch.from_numpy(Y_tr).to(self.device)
        mt = torch.from_numpy(M_tr).to(self.device)

        n = xt.shape[0]
        bs = config.PRED_BATCH_SIZE
        losses: List[float] = []
        for _ in range(config.PRED_EPOCHS_PAR_ITER):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                self.optimizer.zero_grad(set_to_none=True)
                pred = self.modele(xt[idx])
                loss = self._calculer_loss(pred, yt[idx], mt[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(self.modele.parameters(), max_norm=2.0)
                self.optimizer.step()
                losses.append(float(loss.item()))

        self.nb_mises_a_jour += 1
        loss_train = float(np.mean(losses)) if losses else 0.0

        loss_val, taux_g, taux_b, taux_a, err_m, err_1s, err_5s, err_10s = self.evaluer(X_va, Y_va, M_va)

        # Vérification du passage Phase 1 -> Phase 2
        bascule = False
        if self.phase == 1:
            critere_ok = (
                timesteps_actuels >= config.PRED_MIN_STEPS_PHASE1
                and taux_g >= config.PRED_SEUIL_REUSSITE_PCT
                and (err_1s <= config.PRED_SEUIL_ERR_1S_MAX_UU if err_1s > 0.0 else False)
            )
            if critere_ok:
                self.validations_reussies_consecutives += 1
            else:
                self.validations_reussies_consecutives = 0

            if self.validations_reussies_consecutives >= config.PRED_VALIDATIONS_CONSECUTIVES:
                self.phase = 2
                bascule = True

        self.modele.eval()
        self.dernieres_metriques = MetriquesPredicteur(
            loss_train=round(loss_train, 5),
            loss_val=round(loss_val, 5),
            taux_reussite_pct=round(taux_g, 1),
            taux_reussite_balle_pct=round(taux_b, 1),
            taux_reussite_adv_pct=round(taux_a, 1),
            err_moy_uu=round(err_m, 1),
            err_1s_uu=round(err_1s, 1),
            err_5s_uu=round(err_5s, 1),
            err_10s_uu=round(err_10s, 1),
            nb_echantillons_train=int(X_tr.shape[0]),
            nb_echantillons_val=int(X_va.shape[0]),
            phase_active=self.phase,
            bascule_phase2=bascule,
        )
        return self.dernieres_metriques

    def sauvegarder_etat(self, chemin: Path = config.CHEMIN_PREDICTEUR_CKPT, timesteps: int = 0) -> None:
        chemin.parent.mkdir(parents=True, exist_ok=True)
        tmp = chemin.with_suffix(".pt.tmp")
        torch.save(
            {
                "version": config.VERSION_YBOT,
                "state_dict": {k: v.detach().cpu() for k, v in self.modele.state_dict().items()},
                "optimizer_state_dict": self.optimizer.state_dict(),
                "phase": self.phase,
                "validations_reussies_consecutives": self.validations_reussies_consecutives,
                "nb_mises_a_jour": self.nb_mises_a_jour,
                "timesteps": int(timesteps),
            },
            tmp,
        )
        tmp.replace(chemin)

    def charger_etat(self, chemin: Path = config.CHEMIN_PREDICTEUR_CKPT) -> bool:
        if not chemin.exists():
            return False
        paquet = torch.load(chemin, map_location=self.device, weights_only=False)
        self.modele.load_state_dict(paquet["state_dict"])
        if "optimizer_state_dict" in paquet:
            try:
                self.optimizer.load_state_dict(paquet["optimizer_state_dict"])
            except Exception:
                pass
        self.phase = int(paquet.get("phase", 1))
        self.validations_reussies_consecutives = int(paquet.get("validations_reussies_consecutives", 0))
        self.nb_mises_a_jour = int(paquet.get("nb_mises_a_jour", 0))
        return True


def ecrire_etat_phase(
    phase: int,
    metriques: MetriquesPredicteur,
    timesteps: int = 0,
    chemin: Path = config.CHEMIN_ETAT_PHASE,
) -> None:
    """Persiste l'état courant du système 2-phases dans `exports/phase_state.json`."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {
                "version": config.VERSION_YBOT,
                "phase": int(phase),
                "timesteps": int(timesteps),
                "seuil_reussite_pct": float(config.PRED_SEUIL_REUSSITE_PCT),
                "seuil_err_1s_max_uu": float(config.PRED_SEUIL_ERR_1S_MAX_UU),
                "taux_reussite_pct": metriques.taux_reussite_pct,
                "taux_reussite_balle_pct": metriques.taux_reussite_balle_pct,
                "taux_reussite_adv_pct": metriques.taux_reussite_adv_pct,
                "err_moy_uu": metriques.err_moy_uu,
                "err_1s_uu": metriques.err_1s_uu,
                "err_5s_uu": metriques.err_5s_uu,
                "err_10s_uu": metriques.err_10s_uu,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp.replace(chemin)
