# Liga ACB 2025–2026 — How Screens Shape Shot Quality

**PySport Analytics Cup 2.0 (Basketball: Shot Quality)**  
**3-Minute Presentation Video:** `https://youtu.be/<VIDEO_ID>` *(TODO: insert final YouTube URL before submission)*

An open-source Python toolkit (`screen_xp`) and streamlined 3-tab Streamlit suite quantifying how on-ball and off-ball screens affect shot quality in **Liga Endesa ACB 2025–2026** using **SkillCorner** data: **18 teams** (`31–34` games/team in the provided season aggregate CSVs, ~293 team-game pairs vs. 327 full-season + playoff games referenced in the competition brief) plus **10 full games of 25 fps optical tracking and Dynamic Events**, calibrated to a **FIBA court (28 m × 15 m)**.

---

## Key Finding

**A screen reliably creates space (`+10` to `+17 cm` vs. matched controls), not automatic shot quality on direct pull-ups.** In half-court play (`Jeu placé`, unified 6.0 s window), the largest shot-quality and scoring gains arrive **after the pass**—via Two-Man Roll/Pop actions and 2-Pass Swings—while 10-game actual PPS stays noisy due to small-sample shooting variance (e.g., 1-pass kickouts generate 27.4% corner 3s with `xP = 1.017` and SkillCorner `SQ×V = 1.047`, yet actual PPS was `0.703` because corner 3s went `8/31 = 25.8%`, 95% Wilson CI `[13.7%, 43.2%]`).

---

## Methodology & Verified Results

1. **Pure Spatial `xP` Ensemble (`src/xp_model.py`, `screen_xp`)**: Uncalibrated 50/50 blend of regularized LightGBM and L2 Logistic Regression trained with 5-fold match-grouped CV on **17 release-frame spatial/kinematic features** (`N = 1,322` FIBA FGA). Strictly excludes shooter/team IDs and post-action mediators (`dribbles_before`, `release_time_s`, `catch_and_shoot`). Isotonic calibration was removed because it worsened OOF Brier and Log-Loss.
2. **Half-Court Comparative Inference (`src/causal_delta_xp.py`)**: Observational comparative inference (no causal claims), excluding transition shots (only 19 screened). Estimates Doubly Robust ATT (AIPW), OLS with match fixed effects, and k-NN matching (`k=5`, max SMD `0.330 → 0.062`, Kish `N_eff = 226.1`), with **match-clustered bootstrap 95% CIs** re-estimating models in every replicate, plus a **within-match permutation placebo** and **SkillCorner official Dynamic Events (`picks + handoffs + off_ball_screens`)** robustness check. The prior hybrid feature-grafting decomposition was removed.
3. **25 fps Screen Detection & What-If Simulator (`src/screen_detector.py`, `src/tactical_decision.py`)**: Reports both relaxed (`±2.0 s`: on-ball F1 `0.763`, off-ball F1 `0.650`) and strict exact-pair (`±1.0 s`: on-ball F1 `0.705`, off-ball F1 `0.591`) metrics. Includes a backtested post-screen *What-If* spacing simulator (`250` real half-court possessions; pass-vs-shoot ROC-AUC `0.605`, static screen-frame vs. release-frame `xP` correlation `-0.007`—clearly labeled a heuristic sandbox, not an oracle).

| Metric (5-Fold Match CV / Half-Court `Jeu placé`, 6.0 s Window) | Result |
| :--- | :--- |
| Distance + 3pt Baseline (OOF AUC / Brier / Log-Loss) | `0.6315` / `0.2331` / `0.6581` |
| **Pure Spatial `xP` Ensemble** (17 feats, no mediators) | **`0.6519` / `0.2280` / `0.6476`** (`r = 0.6865` vs. SC SQ) |
| SkillCorner `shotQuality` Reference (`N = 1,322`) | AUC `0.7113` / Brier `0.2121` |
| Half-Court `xP` DR-ATT (25 fps detector, `872 vs. 392`) | **`+0.0399`** (cluster 95% CI: `[+0.0046, +0.0645]`) |
| Half-Court SkillCorner `SQ×V` DR-ATT (25 fps detector) | `+0.0451` (cluster 95% CI: `[-0.0062, +0.0947]`) |
| Half-Court Actual FIBA PPS (official FGA, `807 vs. 359`) | `1.020 vs. 1.014` (`DR = +0.0653`, CI `[-0.133, +0.236]`) |
| Official SC GT Robustness (`xP` / Closest Def. Dist.) | `+0.0060` (`[-0.025, +0.044]`) / **`+0.169 m`** (`[+0.057, +0.226]`) |
| Within-Match Permutation Placebo (DR-ATT) | `+0.0019` (`p95 |Δ| = 0.0257`, `120` perms) |
| Direct (0p) / Two-Man (1p) / Short (1p) / Swing (2p) `xP` · PPS | `0.968`·`0.944` / `1.084`·`1.172` / `1.017`·`0.703` / `1.089`·`1.310` |
| What-If Simulator Backtest (`N = 250` possessions) | Pass AUC `0.605` (`60.0%` vs. `47.9%` actual pass rate) |

*Note: pass-depth stratification conditions on a post-treatment variable and is descriptive only.*

---

## Reusable Library (`screen_xp`) & 3-Tab App

The path-agnostic core is installable directly from this repo (`pyproject.toml` via `hatchling`):

```python
from screen_xp import detect_screens, extract_shot_features, fit_xp_model, predict_xp, estimate_comparative_lift

bundle, metrics = fit_xp_model(df_shots, group_col="gameId", n_splits=5)
df_shots["xp"] = predict_xp(bundle, df_shots)
lift = estimate_comparative_lift(df_shots, "has_screen", "xp", covariates=["init_dist_hoop_m", "shot_clock_clean"])
```

The **3-tab English Streamlit suite** (`app/streamlit_app.py`) follows a 3-minute story:
1. **Study Findings: Screens & Delayed Advantage** — Model benchmarks, half-court comparative inference (both 25 fps detector & SkillCorner GT + placebo), pass-depth profiles with the Corner 3 variance callout, and `N ≥ 30` subgroup guards.
2. **What-If Simulator & 25 fps Film Room** — Interactive spacing sandbox (presets + real 25 fps possessions, adjustable physics, backtest metrics), 25 fps sequence player, and FIBA shot explorer.
3. **Scouting: Shot Quality, Shot Making & Synergies** — Unified Points-Per-Shot 4-quadrant matrix (Micro `xP` & Macro zone `xPPS`), Empirical Bayes shrunk duos & defensive scouting, and descriptive 2D correlations.

---

## Reproduce Cleanly

> SkillCorner raw and processed datasets are excluded per competition rules. Place `opendata-basketball/` at the repository root to rebuild from raw files.

```bash
uv sync --frozen                                  # Install environment + screen_xp package
uv run pytest -v                                  # Unit tests pass with NO data; E2E auto-skips if absent
uv run python -m src.run_all                      # Full pipeline from opendata-basketball/ (Stages 1–6)
uv run python -m src.run_all --from-processed     # Re-run Stages 2–6 from data/processed/
uv run streamlit run app/streamlit_app.py         # Launch 3-tab app
```

---

## License

Released under the **MIT License** ([LICENSE.md](LICENSE.md)). Built with `lightgbm`, `scikit-learn`, `streamlit`, `plotly`, `matplotlib`, `mplbasketball`, `pandas`, and `pyarrow`.
