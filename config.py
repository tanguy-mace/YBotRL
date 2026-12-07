"""Configuration de YBot v1.1.1 — 1v1 Haute Vitesse (~1 M params total, TICK_SKIP=6, 20 Hz).

Philosophie de récompense v1.1.1 (minimaliste & anti-reward-hacking) :
  - Objectif principal (persiste TOUJOURS) :
      * Marquer un but (+30.0) / Encaisser un but (-30.0).
  - Seules récompenses auxiliaires (TOUTES sous auto-pruning si cumul > but dans >= 30 % des cas) :
      * `toucher_balle`       : contact balle pur (+1.0, SANS direction imposée, cooldown 0.15 s).
      * `vitesse_touche_balle`: puissance réelle imprimée à la balle `||Δv_balle|| / 2400` (jusqu'à +2.0,
                                SANS direction imposée — impossible à farmer par micro-touches).
      * `vitesse_deplacement` : vitesse générale 3D centrée `(v_car / 2300 - 0.45)` (+0.30/s), pénalise
                                l'immobilité et récompense le jeu rapide sans jamais pouvoir battre un but.
      * `vitesse_vers_balle`  : vitesse signée vers la balle (+0.25/s), intégrale nulle si on tourne en rond.
  - Départ 100 % vierge par défaut (ou reprise exacte du checkpoint PPO avec `--reprendre`).
"""

from pathlib import Path

# --- Chemins standards RL Forge ---
DOSSIER_PROJET = Path(__file__).resolve().parent
DOSSIER_EXPORTS = DOSSIER_PROJET / "exports"
CHEMIN_MODELE = DOSSIER_EXPORTS / "model.pt"
CHEMIN_HISTORIQUE = DOSSIER_EXPORTS / "historique_entrainement.json"
CHEMIN_ETAT_RECOMPENSES = DOSSIER_EXPORTS / "reward_state.json"
DOSSIER_CHECKPOINTS = DOSSIER_PROJET / "checkpoints"
DOSSIER_LOGS = DOSSIER_PROJET / "runs"

# --- Simulation 1v1 haute vitesse (20 Hz) ---
DUREE_MINUTES_DEFAUT = 1440.0         # 24 h par défaut (s'adapte à tout --minutes multi-jours)
NB_ARENES_DEFAUT = 12                 # Cœurs alloués (x2.0 = 24 arènes -> ~25k-30k SPS)
MULTIPLICATEUR_ARENES = 2.0           # Sweet spot mesuré sur Ryzen 5700X : 2.0 arènes/cœur
MAX_ARENES = 32                       # Plafond optimal mesuré (32 041 SPS à 32 arènes)
TICK_SKIP = 6                         # 120 Hz / 6 = 20 Hz (50 ms/step)
TIMEOUT_SANS_TOUCHE_SEC = 10.0
TIMEOUT_MATCH_SEC = 70.0
EXPORT_TOUTES_LES_MINUTES = 5.0
SAVE_CHECKPOINT_EVERY_TS = 25_000_000

# --- Architecture ResNet-MLP (~1,02 M paramètres AU TOTAL : 525k Actor + 494k Critic) ---
RESNET_DIM = 336                      # Multiple de 16 (optimal Tensor Cores sur RTX 5060)
RESNET_BLOCS = 2                      # 2 blocs Pre-Norm (6 couches linéaires par réseau)

# --- Hyperparamètres PPO calibrés pour TICK_SKIP=6 (20 Hz) & haut SPS ---
GAE_GAMMA = 0.9965                    # Horizon ~14 s à 20 Hz
GAE_LAMBDA = 0.95
REWARD_CLIP = 50.0                    # Laisse passer marquer (+30) / encaisser (-30) sans écrêtage
LR_DEBUT = 3e-4
LR_FIN = 8e-5
ENTROPY_DEBUT = 0.012
ENTROPY_FIN = 0.003
TIMESTEPS_PAR_ITERATION = 100_000
BATCH_SIZE = 100_000
NB_MINIBATCHES = 4                    # Minibatches de 25 000 transitions
EPOCHS_PPO = 1                        # 1 epoch sur 100k batch (standard haut SPS)
TAILLE_BUFFER = 200_000
USE_BF16_AMP = False                  # TF32 natif plus rapide que autocast BF16 sur 336D

# --- Auto-suppression anti-reward-hacking (YBotRL v1.1.1) ---
# Toute composante ci-dessous dont le cumul positif sur un épisode dépasse un but (`marquer` = 30.0)
# dans >= 30 % des épisodes-agents évalués est définitivement supprimée dans `exports/reward_state.json`.
# Seuls `marquer` (+30) et `encaisser` (-30) persistent quoi qu'il arrive.
SEUIL_PRUNING_CAS_PCT = 30.0
EVAL_DUREE_MAX_EPISODE_SEC = 45.0
COMPOSANTES_AUTO_PRUNING = (
    "toucher_balle",
    "vitesse_touche_balle",
    "vitesse_deplacement",
    "vitesse_vers_balle",
)

RECOMPENSES = {
    # Objectif principal (persiste TOUJOURS — sert de référence anti-reward-hacking)
    "marquer": 30.0,                  # But marqué
    "encaisser": -30.0,               # But encaissé (symétrie défensive exacte)

    # Seules récompenses auxiliaires (sans direction imposée, toutes protégées contre le reward hacking)
    "toucher_balle": 1.0,             # Contact balle pur (auto-supprimée si > but dans >= 30 % des cas)
    "vitesse_touche_balle": 2.0,      # Jusqu'à +2.0 selon l'impulsion réelle ||Δv_balle|| imprimée au contact
    "vitesse_deplacement_par_sec": 0.30,  # Vitesse générale centrée : 0.30 * (v/v_max - 0.45) par seconde
    "vitesse_vers_balle_par_sec": 0.25,   # Vitesse signée vers la balle (somme nulle sur boucle fermée)
}

# --- Constantes physiques anti-hacking ---
COOLDOWN_TOUCHE_SEC = 0.15            # Évite le multi-comptage d'un seul contact sur plusieurs ticks
DELTA_V_TOUCHE_REF_UU = 2400.0        # Impulsion ||Δv_balle|| (uu/s) donnant 100 % du bonus vitesse_touche_balle
VITESSE_NEUTRE_RATIO = 0.45           # < 45 % de CAR_MAX_SPEED (~1035 uu/s) = légère pénalité, > 45 % = bonus
HAUTEUR_AIR_VOITURE_UU = 180.0        # Utilisé uniquement pour la métrique d'évaluation `air_time_pct`
