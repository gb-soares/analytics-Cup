# Liga ACB 2025–2026 — How Screens Shape Shot Quality

**PySport Analytics Cup 2.0 (Basketball: Shot Quality)**  
**3-Minute Presentation Video:** [https://youtu.be/1kYGWMRgvKQ](https://youtu.be/1kYGWMRgvKQ)

An open-source Python package (`screen_xp`) and 3-tab Streamlit suite quantifying how on-ball and off-ball screens shape shot quality in **Liga Endesa ACB 2025–2026** using **SkillCorner** data: **18 teams** (`31–34` games/team in the provided season CSVs, ~293 team-game pairs vs. 327 full-season + playoff games referenced in the brief) plus **10 games of 25 fps optical tracking and Dynamic Events**, calibrated to a **FIBA court (28 m × 15 m)**.

---

## Problem & Core Finding

Screens initiate most FIBA half-court possessions, yet analysts and coaches still struggle to separate **space creation** from **true shot quality** and **shooting luck**.

**Core finding:** A screen reliably creates space (`+10` to `+17 cm` defender separation vs. matched controls), **not** automatic shot quality on direct pull-ups. In half-court play (`Jeu placé`, unified 6.0 s window), the largest expected-points (`xP`) and scoring gains arrive **after the pass**—via **Two-Man Roll/Pop** (`xP = 1.084`, PPS `1.172`) and **2-Pass Swings** (`xP = 1.089`, PPS `1.310`)—while **Direct (0-pass)** pull-ups trail (`xP = 0.968`, PPS `0.944`). Over 10 games, raw PPS stays noisy: 1-pass kickouts generate 27.4% corner 3s (`xP = 1.017`, SkillCorner `SQ×V = 1.047`), yet actual PPS was `0.703` because corner 3s went `8/31 = 25.8%` (95% Wilson CI `[13.7%, 43.2%]`).

![Half-Court Shot Quality by Pass Depth and Direct vs. Delayed FIBA Shot Maps](assets/fig1_direct_vs_delayed_fiba.jpg)

---

## Methodology, Validation & Transparency

This README complements the 3-minute video by documenting the modeling pipeline, diagnostics, and explicit limitations:

1. **25 fps Geometric Screen Detector (`src/screen_detector.py`, `screen_xp`)**: Detects on-ball and off-ball screens from 25 Hz trajectories and classifies defensive coverages (Drop/Soft, Switch, Hedge/Show, Blitz, Over, Under). Validated against SkillCorner Dynamic Events at relaxed (`±2.0 s`: on-ball F1 `0.763`, off-ball F1 `0.650`) and strict exact-pair (`±1.0 s`: on-ball F1 `0.705`, off-ball F1 `0.591`) tolerances.
2. **Pure Spatial `xP` Ensemble (`src/xp_model.py`)**: Uncalibrated 50/50 blend of regularized LightGBM and L2 Logistic Regression trained with **5-fold match-grouped CV** on **17 release-frame spatial/kinematic features** (`N = 1,322` FIBA FGA). Shooter/team IDs and post-action mediators (`dribbles_before`, `release_time_s`, `catch_and_shoot`) are excluded so `xP` isolates pure geometric shot quality. Isotonic calibration was removed because it worsened OOF Brier and Log-Loss.
3. **Half-Court Comparative Inference (`src/causal_delta_xp.py`)**: Observational comparative inference (no causal claims), excluding transition shots (`169` shots; 19 screened). Triangulates **Doubly Robust ATT (AIPW)**, **OLS with match fixed effects**, and **k-NN matching** (`k = 5`, max SMD `0.330 → 0.062`, Kish `N_eff = 226.1`), with **match-clustered bootstrap 95% CIs** re-estimating models in every replicate. Stress-tested via a **within-match permutation placebo** (`120` perms) and **SkillCorner official Dynamic Events** (`picks + handoffs + off_ball_screens`).
4. **Heuristic What-If Spacing Simulator (`src/tactical_decision.py`)**: Scores 0-, 1-, and 2-pass post-screen options from tactical presets or real 25 fps screen frames using the spatial `xP` model. Backtested on `250` real half-court possessions (pass-vs-shoot ROC-AUC `0.605`; static screen-frame vs. release-frame `xP` correlation `-0.007`) and transparently framed as a coaching sandbox, not an oracle.

| Benchmark / Inference Check (5-Fold Match CV · Half-Court 6.0 s Window) | Verified Result |
| :--- | :--- |
| Distance + 3pt Baseline (OOF AUC / Brier / Log-Loss) | `0.6315` / `0.2331` / `0.6581` |
| **Pure Spatial `xP` Ensemble** (17 spatial features, no mediators) | **`0.6519` / `0.2280` / `0.6476`** (`r = 0.6865` vs. SC SQ) |
| SkillCorner `shotQuality` Reference (`N = 1,322` FGA) | AUC `0.7113` / Brier `0.2121` |
| Half-Court `xP` DR-ATT (25 fps detector, `872` vs. `392`) | **`+0.0399`** (cluster 95% CI `[+0.0046, +0.0645]`) |
| Half-Court SkillCorner `SQ×V` DR-ATT (25 fps detector) | `+0.0451` (cluster 95% CI `[-0.0062, +0.0947]`) |
| Half-Court Actual FIBA PPS (official FGA, `807` vs. `359`) | `1.020` vs. `1.014` (`DR = +0.0653`, CI `[-0.133, +0.236]`) |
| Official SC GT Robustness (`xP` / Closest Def. Separation) | `+0.0060` (`[-0.025, +0.044]`) / **`+0.169 m`** (`[+0.057, +0.226]`) |
| Within-Match Permutation Placebo (DR-ATT, `120` perms) | `+0.0019` (`p95 |Δ| = 0.0257`) |
| Direct (0p) / Two-Man (1p) / Kickout (1p) / Swing (2p) `xP` · PPS | `0.968`·`0.944` / `1.084`·`1.172` / `1.017`·`0.703` / `1.089`·`1.310` |
| What-If Simulator Backtest (`N = 250` real possessions) | Pass AUC `0.605` (`60.0%` vs. `47.9%` actual pass rate) |

*Note: pass-depth stratification conditions on a post-treatment variable and is descriptive only.*

---

## Open-Source Toolkit (`screen_xp`) & 3-Tab Suite

The core engine is packaged as a path-agnostic, league-agnostic Python library (`pyproject.toml` via `hatchling`), ready to reuse across tracking providers or extend as a PySport package:

```python
from screen_xp import detect_screens, extract_shot_features, fit_xp_model, predict_xp, estimate_comparative_lift

bundle, metrics = fit_xp_model(df_shots, group_col="gameId", n_splits=5)
df_shots["xp"] = predict_xp(bundle, df_shots)
lift = estimate_comparative_lift(df_shots, "has_screen", "xp", covariates=["init_dist_hoop_m", "shot_clock_clean"])
```

The **3-tab Streamlit app** (`app/streamlit_app.py`) translates these findings for coaches and analysts:
1. **Overview & Study Findings** — Spatial `xP` benchmarks, half-court comparative inference (25 fps detector, SkillCorner GT, placebo), pass-depth profiles with Corner 3 variance callout, and `N ≥ 30` subgroup guards.
2. **What-If Simulator & 25 fps Film Room** — Interactive spacing sandbox, 25 Hz sequence player, and FIBA shot & screen explorer.
3. **Scouting & Synergies** — Unified Points-Per-Shot 4-quadrant matrix, Empirical Bayes shrunk Handler × Screener duos, defensive coverage scouting, and 2D correlations.

---

## Clean-Environment Reproduction

> Per competition rules, SkillCorner datasets are excluded. Place `opendata-basketball/` at the repository root to rebuild from raw files. No proprietary software is required.

```bash
uv sync --frozen                                  # Clean environment + screen_xp install
uv run pytest -v                                  # Unit tests pass with NO data; E2E auto-skips
uv run python -m src.run_all                      # Full pipeline + README figure from opendata-basketball/
uv run streamlit run app/streamlit_app.py         # Launch 3-tab Streamlit suite
```

---

## License & Open-Source Disclosure

Released under the **MIT License** ([LICENSE.md](LICENSE.md)). Built with open-source Python packages: `lightgbm`, `scikit-learn`, `scipy`, `joblib`, `streamlit`, `plotly`, `matplotlib`, `mplbasketball`, `pandas`, `numpy`, and `pyarrow`.
