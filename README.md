# YBot — 1v1 Freestyle Haute Vitesse (RocketSim + RL Forge)

Projet Rocket League RL 1v1 Self-Play construit depuis `RL-template`, conçu pour le **haut débit (SPS)** et la **finesse mécanique (`TICK_SKIP = 6` / `20 Hz`)** sur GPU NVIDIA RTX (Tensor Cores BF16).

## Architecture & Paramètres clés
- **Modèle (`modele.py`)** : ResNet-MLP Pre-Norm (`dim = 336`, `2` blocs résiduels, `SiLU`, `LayerNorm` cachée uniquement, initialisation orthogonale, logits directs, autocast `bfloat16`) → **`~1,02 M` paramètres AU TOTAL** (`525 k` Actor + `494 k` Critic).
- **Simulation (`env_jeu.py`)** : `TICK_SKIP = 6` (`20 Hz`, `50 ms`/step), observation `115D` symétrique pré-allouée, `92` actions (incluant les 2 stalls freestyle), 65 % matchs/kickoffs 1v1 + 35 % drills mécaniques (*wall-to-air*, *ceiling reset*, *ball reset*, *save/shot*).
- **Récompenses (`recompenses.py`, complètes dès le step 0 + anti-touch-farming)** :
  - Toucher la balle : **`+1.0`** *(actif jusqu'à `30 %` de buts en éval, puis désactivé définitivement)*
  - Toucher vers les buts adverses : jusqu'à **`+2.0`** supplémentaires
  - Marquer / Encaisser : **`+30.0`** / **`-30.0`**
  - Arrêter un tir (Save) : **`+3.0`**
  - Vitesse de la balle sur but : jusqu'à **`+6.0`** *(normalisé sur 126 km/h)*
  - Temps en l'air proche de la balle : jusqu'à **`+4.5`** *(versé sur touche aérienne / but + micro-guide 0.15/s)*
  - Reset sur le plafond : **`+2.0`** *(cooldown 2.5 s)*
  - Reset sur la balle : **`+5.0`** *(cooldown 0.6 s)*
  - Utiliser son flip après un reset : **`+4.0`**
  - Wave dash utile : **`+3.0`** *(gain +Δv > 180 uu/s vers le jeu, cooldown 2.0 s)*

## Commandes
```bash
# Tests unitaires
/home/yuyugnat/Documents/RocketLeagueRL/.venv/bin/pytest -v tests_unitaires.py

# Entraînement (départ garanti à zéro, compatible RL Forge)
/home/yuyugnat/Documents/RocketLeagueRL/.venv/bin/python entrainer.py --n-proc 14 --minutes 300 --run-name ybot_run1
```
