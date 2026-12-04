"""Configuration de YBot — 1v1 Freestyle Haute Vitesse (~1 M params total, TICK_SKIP=6, 20 Hz).

Principes clés de YBot :
  - Réseau compact haute plasticité (~1,02 M paramètres AU TOTAL : Actor ~525k + Critic ~494k)
    calibré pour Tensor Cores Blackwell (`dim=336`, multiple de 16, `bf16` + logits directs + init orthogonale).
  - TICK_SKIP = 6 (20 Hz / 50 ms) : finesse mécanique accrue pour flip resets, ceiling resets, stalls & wavedashes.
  - Système de récompense COMPLET et NON PROGRESSIF dès le step 0 avec garde-fous anti-farm.
  - Départ 100 % vierge à chaque session (purge exports/checkpoints + export immédiat step 0).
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
DUREE_MINUTES_DEFAUT = 300.0          # 5 h par défaut (s'adapte à tout --minutes multi-jours)
NB_ARENES_DEFAUT = 12                 # Cœurs alloués (x2.0 = 24 arènes -> ~28k SPS ; 14C -> ~30k+ SPS)
MULTIPLICATEUR_ARENES = 2.0           # Sweet spot mesuré sur Ryzen 5700X : 2.0 arènes/cœur (évite thrashing IPC)
MAX_ARENES = 32                       # Plafond optimal mesuré (32 041 SPS à 32 arènes)
TICK_SKIP = 6                         # 120 Hz / 6 = 20 Hz (50 ms/step -> précis pour resets & wavedash)
TIMEOUT_SANS_TOUCHE_SEC = 10.0
TIMEOUT_MATCH_SEC = 70.0
EXPORT_TOUTES_LES_MINUTES = 5.0
SAVE_CHECKPOINT_EVERY_TS = 25_000_000

# --- Architecture ResNet-MLP (~1,02 M paramètres AU TOTAL : 525k Actor + 494k Critic) ---
RESNET_DIM = 336                      # Multiple de 16 (optimal Tensor Cores BF16 sur RTX 5060)
RESNET_BLOCS = 2                      # 2 blocs Pre-Norm (6 couches linéaires par réseau)

# --- Hyperparamètres PPO calibrés pour TICK_SKIP=6 (20 Hz) & haut SPS ---
GAE_GAMMA = 0.9965                    # Horizon ~14 s à 20 Hz (équivalent à 0.995 à 15 Hz)
GAE_LAMBDA = 0.95
REWARD_CLIP = 50.0                    # Laisse passer marquer (+30) + vitesse (+6) + air (+4.5) sans écrêtage !
LR_DEBUT = 3e-4
LR_FIN = 8e-5
ENTROPY_DEBUT = 0.012
ENTROPY_FIN = 0.003
TIMESTEPS_PAR_ITERATION = 100_000
BATCH_SIZE = 100_000
NB_MINIBATCHES = 4                    # Minibatches de 25 000 transitions (sature mieux le GPU)
EPOCHS_PPO = 1                        # 1 epoch sur 100k batch (standard haut SPS : ~28k-32k SPS sur RTX 5060)
TAILLE_BUFFER = 200_000
USE_BF16_AMP = False                  # TF32 natif plus rapide que autocast BF16 sur petits batches d'inférence 336D

# --- Auto-suppression anti-reward-hacking (système évolutif YBotRL) ---
# Chaque composante ci-dessous démarre active et est supprimée définitivement dès que son cumul
# sur un épisode dépasse la récompense d'un but (`RECOMPENSES["marquer"]`) dans >= 30 % des cas.
# Seuls `marquer`, `encaisser` et `vitesse_but_max` persistent quoi qu'il arrive.
SEUIL_PRUNING_CAS_PCT = 30.0
EVAL_DUREE_MAX_EPISODE_SEC = 45.0     # Durée max d'un épisode d'évaluation pour mesurer le vrai cumul/épisode
COMPOSANTES_AUTO_PRUNING = (
    "toucher_balle",
    "toucher_vers_cage",
    "arret_tir",
    "temps_air",
    "reset_plafond",
    "reset_balle",
    "utiliser_flip_reset",
    "wave_dash",
    "approcher_balle",
    "boost_ramasse",
)

RECOMPENSES = {
    # Ratios demandés : chaque récompense hors but s'auto-supprime si elle devient un reward-hacker
    "toucher_balle": 1.0,             # Contact balle (auto-supprimé si > but dans >= 30 % des cas)
    "toucher_vers_cage": 2.0,         # Jusqu'à +2.0 vers la cage adverse (auto-supprimé si > but dans >= 30 % des cas)
    "marquer": 30.0,                  # But marqué (persiste TOUJOURS — sert de référence anti-reward-hacking)
    "encaisser": -30.0,               # But encaissé (persiste TOUJOURS — symétrie défensive)
    "arret_tir": 3.0,                 # Save : dégage une balle dangereuse qui fonçait vers sa propre cage
    "vitesse_but_max": 6.0,           # Jusqu'à +6.0 selon la vitesse d'entrée dans les cages (normalisé sur 126 km/h)
    "temps_air_max": 4.5,             # Jusqu'à +4.5 payé sur touche aérienne / but (cumul en vol proche balle)
    "temps_air_shaping_par_sec": 0.15,# Micro-guide continu en vol proche de la balle (0.45 max sur 3 s)
    "reset_plafond": 2.0,             # Flip reset sur le plafond (toit vers le bas, 3+ roues, cooldown 2.5 s)
    "reset_balle": 5.0,               # Flip reset sur la balle en plein air (4 roues, cooldown 0.6 s)
    "utiliser_flip_reset": 4.0,       # Utilisation du flip juste après un reset (plafond ou balle) sur la balle
    "wave_dash": 3.0,                 # Wavedash utile au sol (gain de vitesse > 180 uu/s vers le jeu, cooldown 2.0 s)

    # Micro-guides de départ (très faibles pour ne pas fausser les ratios, évitent de tourner en rond au step 0)
    "approcher_balle": 0.02,          # Signé (+ vers la balle, - en s'éloignant)
    "boost_ramasse": 0.40,            # Proportionnel au boost ramassé (hors respawn démo)
}

# --- Paramètres physiques de détection mécanique ---
COOLDOWN_TOUCHE_SEC = 0.12
COOLDOWN_SAVE_SEC = 1.0
COOLDOWN_RESET_PLAFOND_SEC = 2.5
COOLDOWN_RESET_BALLE_SEC = 0.60
COOLDOWN_WAVEDASH_SEC = 2.0
FENETRE_AIR_MAX_SEC = 3.0             # 3 s de vol utile avec la balle = plein bonus temps_air (+4.5)
FENETRE_ACTION_OFFENSIVE_SEC = 5.0
FENETRE_UTILISATION_RESET_SEC = 2.5
FENETRE_WAVEDASH_FLIP_SEC = 0.22
VITESSE_BUT_REF_UU = 3500.0           # 3500 uu/s = 126 km/h -> donne 100 % du bonus vitesse (+6.0)
HAUTEUR_AIR_VOITURE_UU = 180.0
HAUTEUR_AIR_BALLE_UU = 180.0
DIST_AIR_BALLE_UU = 1650.0
DIST_RESET_PLAFOND_BALLE_UU = 2600.0
