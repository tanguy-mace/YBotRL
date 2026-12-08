"""Configuration de YBot v2.0.1 — Architecture Double Modèle en 2 Phases (Prédicteur T+1..10s + Décision PPO).

Architecture v2.0.1 :
  1. Modèle Prédictif (`PredicteurTrajectoire`) — entraîné EN PERMANENCE (Phase 1 ET Phase 2) :
       * Entrée  : état actuel du jeu à l'instant T (115D normalisé, symétrique Bleu/Orange).
       * Sortie  : positions futures (x, y, z) de la balle ET du joueur adverse à 10 checkpoints
                   espacés de 1 seconde : T+1s, T+2s, ..., T+10s (10 × 6 = 60 valeurs).
       * Passage automatique Phase 1 -> Phase 2 dès que le taux de réussite dans la marge
         d'erreur physique est atteint de façon stable sur la validation hors échantillon.

  2. Modèle Décisionnel (`MonModele` / Actor + Critic ResNet-MLP) :
       * Entrée unifiée : 175D = 115D (données actuelles du jeu) + 60D (prédictions futures).
       * Phase 1 : les 60 entrées prédictives reçoivent des zéros neutres (impact strictement nul
                   sur la décision et gradient nul sur les poids dédiés) -> décision 100 % sur le jeu.
       * Phase 2 : les 60 entrées reçoivent les prédictions temps réel du modèle prédictif.

  3. Récompenses v2.0.1 (anti-reward-hacking) :
       * Positives : marquer un but (+30.0, permanent), arrêter un tir adverse cadré (+5.0,
                     anti-auto-pass / plafond 2 par épisode + auto-pruning), toucher la balle
                     (+1.0, auto-supprimée dès qu'elle dépasse un but dans >= 30 % des cas).
       * Négatives : encaisser un but (-30.0, permanent), tir cadré sans marquer (-3.0, permanent).
"""

from pathlib import Path

VERSION_YBOT = "2.0.1"

# --- Chemins standards RL Forge ---
DOSSIER_PROJET = Path(__file__).resolve().parent
DOSSIER_EXPORTS = DOSSIER_PROJET / "exports"
CHEMIN_MODELE = DOSSIER_EXPORTS / "model.pt"
CHEMIN_HISTORIQUE = DOSSIER_EXPORTS / "historique_entrainement.json"
CHEMIN_ETAT_RECOMPENSES = DOSSIER_EXPORTS / "reward_state.json"
CHEMIN_ETAT_PHASE = DOSSIER_EXPORTS / "phase_state.json"
CHEMIN_PREDICTEUR_CKPT = DOSSIER_EXPORTS / "predicteur_ckpt.pt"
CHEMIN_MODELE_NEXTO = DOSSIER_PROJET / "nexto" / "nexto-model.pt"
DOSSIER_CHECKPOINTS = DOSSIER_PROJET / "checkpoints"
DOSSIER_LOGS = DOSSIER_PROJET / "runs"

# --- Adversaire d'entraînement ---
ADVERSAIRE_DEFAUT = "nexto"           # "nexto" (vrai Nexto GPU batché) ou "self_play"
NEXTO_BETA_TRAIN = 0.85               # Niveau Nexto en entraînement (très fort + variété sur les kickoffs)
NEXTO_BETA_EVAL = 1.0                 # Niveau Nexto en évaluation (1.0 = 100 % déterministe plein potentiel)

# --- Simulation 1v1 haute vitesse (20 Hz) ---
DUREE_MINUTES_DEFAUT = 1440.0         # 24 h par défaut (s'adapte à tout --minutes multi-jours)
NB_ARENES_DEFAUT = 12                 # Cœurs alloués (x2.0 = 24 arènes -> ~25k-30k SPS)
MULTIPLICATEUR_ARENES = 2.0
MAX_ARENES = 32
TICK_SKIP = 6                         # 120 Hz / 6 = 20 Hz (50 ms/step -> 20 steps = 1.0 seconde exacte)
STEPS_PAR_SECONDE = 120 // TICK_SKIP  # 20 steps/s
TIMEOUT_SANS_TOUCHE_SEC = 10.0
TIMEOUT_MATCH_SEC = 70.0
EXPORT_TOUTES_LES_MINUTES = 5.0
SAVE_CHECKPOINT_EVERY_TS = 25_000_000

# --- Modèle 1 : Prédicteur de trajectoires (T+1s .. T+10s) ---
NB_CHECKPOINTS_PRED = 10              # 10 checkpoints espacés de 1 s : +1s, +2s, ..., +10s
PAS_CHECKPOINT_SEC = 1                # 1 seconde entre chaque checkpoint
DIM_PAR_CHECKPOINT = 6                # [ball_x, ball_y, ball_z, enemy_x, enemy_y, enemy_z]
TAILLE_PREDICTION = NB_CHECKPOINTS_PRED * DIM_PAR_CHECKPOINT  # 60 floats

PRED_DIM = 256                        # Largeur ResNet-MLP du prédicteur (~310k params, < 0.15 ms GPU)
PRED_BLOCS = 2
PRED_LR = 1e-3
PRED_WEIGHT_DECAY = 1e-4
PRED_BATCH_SIZE = 2048
PRED_EPOCHS_PAR_ITER = 2
PRED_MAX_ECHANTILLONS_ITER = 32_768   # Sous-échantillonnage rapide par itération PPO (préserve le SPS)
PRED_VAL_FRAC = 0.10                  # 10 % des trajectoires isolées en validation (zéro fuite temporelle)

# Marge d'erreur physique (en Unreal Units) par horizon h = 1..10 s :
#   marge(h) = PRED_MARGE_BASE_UU + (h - 1) * PRED_MARGE_PAS_UU
#   ex. : +1s -> 500 uu (~5.4 rayons de balle), +5s -> 1300 uu, +10s -> 2300 uu (terrain = 8192×10240 uu)
PRED_MARGE_BASE_UU = 500.0
PRED_MARGE_PAS_UU = 200.0
PRED_SEUIL_REUSSITE_PCT = 50.0        # Taux de réussite combiné (%) balle+adv sur validation pour passer en Phase 2
PRED_SEUIL_ERR_1S_MAX_UU = 350.0      # Garde-fou court terme : erreur moyenne à T+1s <= 350 uu
PRED_MIN_STEPS_PHASE1 = 15_000_000    # Minimum de steps en Phase 1 (évite bascule sur jeu aléatoire/immobile)
PRED_VALIDATIONS_CONSECUTIVES = 5     # Nombre d'itérations consécutives au-dessus du seuil avant bascule Phase 2

# --- Modèle 2 : Architecture Décisionnelle ResNet-MLP (175D = 115D jeu + 60D prédictions) ---
RESNET_DIM = 336                      # Multiple de 16 (optimal Tensor Cores sur RTX 5060)
RESNET_BLOCS = 2                      # 2 blocs Pre-Norm
PRED_INIT_GAIN = 0.01                 # Init quasi-nulle des colonnes [115:175] -> transition Phase 1->2 sans choc

# --- Hyperparamètres PPO calibrés pour TICK_SKIP=6 (20 Hz) ---
GAE_GAMMA = 0.9965                    # Horizon ~14 s à 20 Hz
GAE_LAMBDA = 0.95
REWARD_CLIP = 50.0
LR_DEBUT = 3e-4
LR_FIN = 8e-5
ENTROPY_DEBUT = 0.012
ENTROPY_FIN = 0.003
TIMESTEPS_PAR_ITERATION = 100_000
BATCH_SIZE = 100_000
NB_MINIBATCHES = 4
EPOCHS_PPO = 1
TAILLE_BUFFER = 200_000
USE_BF16_AMP = False

# --- Auto-suppression anti-reward-hacking (YBotRL v2.0.1) ---
# Toute composante positive listée ci-dessous dont le cumul sur un épisode dépasse un but (30.0)
# dans >= 30 % des épisodes-agents évalués est supprimée définitivement.
SEUIL_PRUNING_CAS_PCT = 30.0
EVAL_DUREE_MAX_EPISODE_SEC = 45.0
COMPOSANTES_AUTO_PRUNING = (
    "toucher_balle",
    "arreter_but",
)

RECOMPENSES = {
    # Objectifs principaux (persistent TOUJOURS)
    "marquer": 30.0,                  # But marqué
    "encaisser": -30.0,               # But encaissé

    # Récompenses auxiliaires positives (protégées anti-reward-hacking + auto-pruning)
    "toucher_balle": 1.0,             # Contact balle pur (auto-supprimée dès qu'elle dépasse un but)
    "arreter_but": 5.0,               # Save sur tir adverse cadré (anti-self-pass, cooldown 3 s, max 2/épisode)

    # Récompense négative (persiste TOUJOURS)
    "tir_cadre_rate": -3.0,           # Tir cadré vers la cage adverse qui ne rentre pas (arrêté / poteau / expiré)
}

# --- Paramètres physiques de détection (Saves & Tirs cadrés ratés) ---
COOLDOWN_TOUCHE_SEC = 0.15
COOLDOWN_SAVE_SEC = 3.0               # Empêche le multi-comptage d'un arrêt
MAX_SAVES_PAR_EPISODE = 2             # Plafond dur : 2 × 5.0 = +10.0 << +30.0 (un but)
COOLDOWN_TIR_RATE_SEC = 2.5           # Évite double pénalité sur une même action de tir
FENETRE_TIR_CADRE_SEC = 3.5           # Temps max accordé au tir cadré pour entrer avant d'être jugé raté
MARGE_CADRE_SAVE_X_UU = 250.0         # Tolérance latérale autour des poteaux pour détecter un tir dangereux
MARGE_CADRE_SAVE_Z_UU = 250.0         # Tolérance verticale autour de la barre transversale
MARGE_CADRE_TIR_X_UU = 150.0          # Tolérance latérale pour qualifier un tir de « cadré »
MARGE_CADRE_TIR_Z_UU = 200.0          # Tolérance verticale pour qualifier un tir de « cadré »
HAUTEUR_AIR_VOITURE_UU = 180.0        # Uniquement pour la métrique de suivi `air_time_pct`
