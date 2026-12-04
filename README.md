# YBot — 1v1 Freestyle Haute Vitesse (RocketSim + RL Forge)

Projet Rocket League RL 1v1 Self-Play construit depuis `RL-template`, conçu pour le **haut débit (SPS)** et la **finesse mécanique (`TICK_SKIP = 6` / `20 Hz`)** sur GPU NVIDIA RTX (Tensor Cores BF16).

## Architecture & Paramètres clés
- **Modèle (`modele.py`)** : ResNet-MLP Pre-Norm (`dim = 336`, `2` blocs résiduels, `SiLU`, `LayerNorm` cachée uniquement, initialisation orthogonale, logits directs, autocast `bfloat16`) → **`~1,02 M` paramètres AU TOTAL** (`525 k` Actor + `494 k` Critic).
- **Simulation (`env_jeu.py`)** : `TICK_SKIP = 6` (`20 Hz`, `50 ms`/step), observation `115D` symétrique pré-allouée, `92` actions (incluant les 2 stalls freestyle), 65 % matchs/kickoffs 1v1 + 35 % drills mécaniques (*wall-to-air*, *ceiling reset*, *ball reset*, *save/shot*).
- **Récompenses évolutives par auto-pruning (`recompenses.py` + `entrainer.py`)** :
  - **Règle d'auto-suppression** : toutes les récompenses ci-dessous démarrent actives dès le step 0 ; à chaque évaluation (`20` épisodes = `40` épisodes-agents), si une récompense hors but cumule **plus qu'un but (`> 30.0`) dans au moins `30 %` des cas**, elle est **supprimée définitivement** (synchronisée vers tous les workers via `exports/reward_state.json`, 0 impact SPS).
  - **Persistent toujours** : Marquer (**`+30.0`**), Encaisser (**`-30.0`**) et Vitesse de la balle sur but (jusqu'à **`+6.0`**).
  - **Composantes surveillées (auto-élaguées si reward-hacking)** :
    - `toucher_balle` (**`+1.0`**), `toucher_vers_cage` (jusqu'à **`+2.0`**), `arret_tir` (**`+3.0`**), `temps_air` (jusqu'à **`+4.5`**), `reset_plafond` (**`+2.0`**), `reset_balle` (**`+5.0`**), `utiliser_flip_reset` (**`+4.0`**), `wave_dash` (**`+3.0`**), `approcher_balle` (`0.02`), `boost_ramasse` (`0.40`).

## Commandes
```bash
# Tests unitaires
/home/yuyugnat/Documents/RocketLeagueRL/.venv/bin/pytest -v tests_unitaires.py

# Entraînement (départ garanti à zéro, compatible RL Forge)
/home/yuyugnat/Documents/RocketLeagueRL/.venv/bin/python entrainer.py --n-proc 14 --minutes 300 --run-name ybot_run1
```
