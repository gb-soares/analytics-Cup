# Liga ACB 2025-2026 — Impact Tactique des Écrans sur la Qualité de Tir

Étude tactique basée sur les données **SkillCorner** (293 matchs saison + 10 matchs de tracking optique à **25 fps**), calibrée sur un terrain **FIBA (28 m × 15 m)**.

L'application Streamlit propose 7 onglets interactifs :
1. **Explorateur Tirs & Écrans (FIBA)** : cartographie des tirs, filtres contextuels et liens écran → tir.
2. **Visualiseur Séquences 25 fps** : animation frame par frame des joueurs, du ballon et des écrans (avec filtre d'outliers `ΔxP`).
3. **Corrélations 2D (Joueurs & Équipes)** : analyse croisée saison (293 matchs) et micro (10 matchs).
4. **Traceur d'Avantage Différé** : chaîne de passes post-écran (`0`, `1` ou `2` passes) reconstruite via `passes` + `touches`, comparaison `xP` / `PPS` FIBA / `ΔxP` et cartographie des *Corner 3*.
5. **Matrice Shot Quality vs Shot Making** : 4 quadrants dissociant création tactique (`xP` / `eFG% attendu`) et adresse individuelle (`PPS réel − xP`).
6. **Synergie des Duos & Scouting Défensif** : matrice `Archétype Porteur × Archétype Poseur`, Top 10 des duos et vulnérabilités défensives par `defTeamId` (couvertures × zones FIBA).
7. **Synthèse & Insights Tactiques** : générateur automatique de constats tactiques (`ΔxP`, avantage différé, création vs adresse, scouting) et *drill-down* direct vers les Onglets 1 & 2.

---

## Guide d'analyse tactique

Pour extraire des conclusions tactiques fiables et actionnables (ou préparer un rapport de scouting), suivez ce workflow en **3 étapes** (ou démarrez directement depuis l'**Onglet 7**) :

1. **Repérer une anomalie chiffrée (Onglet 6 / Onglet 4 / Onglet 7)** :
   - Identifiez un levier fort de `ΔxP` : par exemple un avantage différé à `1 passe` générant des *Corner 3* (Onglet 4), un duo `Porteur × Poseur` particulièrement créateur ou une vulnérabilité défensive `defTeamId × Couverture × Zone FIBA` (Onglet 6).
2. **Vérifier création tactique vs adresse pure (Onglet 5 & Onglet 3)** :
   - Contrôlez dans la matrice *Shot Quality vs Shot Making* (Onglet 5) si l'efficacité observée provient réellement de la qualité des situations créées par les écrans (`xP` élevé) ou d'un pic d'adresse individuelle (`PPS − xP` élevé). Validez la tendance sur les 293 matchs saison dans l'Onglet 3.
3. **Valider sur la vidéo 25 fps (Onglet 1 & Onglet 2)** :
   - Depuis le *Drill-down* de l'Onglet 7 (bouton **Envoyer vers Onglets 1 & 2**) ou via le filtre **Outliers ΔxP** de l'Onglet 2, inspectez la géométrie sur demi-terrain FIBA (Onglet 1) puis l'animation 25 fps (Onglet 2) pour confirmer l'angle de l'écran, le timing de sortie et le *spacing* des 5 joueurs.

---

## Installation rapide et reproductible avec `uv` (recommandé)

Ce dépôt inclut [`pyproject.toml`](pyproject.toml), [`.python-version`](.python-version) et [`uv.lock`](uv.lock) pour garantir un environnement Python 3.14 identique sur toute machine.

### 1. Installer `uv` (si non présent)

- **Windows (PowerShell) :**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **macOS / Linux :**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### 2. Cloner le dépôt et synchroniser les dépendances

```bash
git clone <URL_DU_REPO>
cd "analytics cup"
uv sync --frozen
```

> **Note :** `pyproject.toml` inclut un `override-dependencies` (`numpy>=2.5.0`) pour résoudre une contrainte trop restrictive de `mplbasketball` sur `numpy<2.0`. Avec `uv sync --frozen`, tout s'installe sans conflit.

### 3. Lancer l'application Streamlit

```bash
uv run streamlit run app/streamlit_app.py
```

### 4. Exécuter les tests automatisés

```bash
uv run python tests/test_pipeline_e2e.py
```

---

## Alternative avec `pip` + `venv`

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate
# macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## Régénération du pipeline (optionnel)

Les fichiers pré-traités dans `data/processed/` et les modèles dans `models/` permettent de lancer l'application immédiatement après `uv sync`.  
Pour régénérer l'ensemble depuis les données brutes, placez le dossier `opendata-basketball/` à la racine puis exécutez :

```bash
uv run python -m src.data_pipeline
uv run python -m src.screen_detector
uv run python -m src.xp_model
uv run python -m src.causal_delta_xp
uv run python -m src.delayed_advantage
```
