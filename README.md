# Liga ACB 2025–2026 — Tactical Impact of Screens on Shot Quality

**PySport Analytics Cup 2.0 (Basketball: Shot Quality)**  
A reproducible tactical study and interactive Streamlit suite quantifying how on-ball and off-ball screens create shot quality (`xP` and `ΔxP`) in the **Liga Endesa ACB 2025–2026** using **SkillCorner** data (293 season games + 10 games of 25 fps optical tracking + Game Intelligence Dynamic Events), calibrated to a **FIBA court (28 m × 15 m)**.

---

## 1. Research Question & Methodology

How much shot quality does a screen actually generate, and *how* is that advantage created—immediately or after 1–2 passes?

1. **Shooter-Identity-Free `xP` Model (`src/xp_model.py`)**: LightGBM classifier trained with 5-fold match-grouped out-of-fold (OOF) validation and isotonic calibration on spatial/defensive context (hoop distance, closest/second-closest defender distance, contest corridor pressure, shooter velocity, shot clock, paint occupancy) without shooter IDs, isolating pure tactical shot quality.
2. **Comparative Inference `ΔxP` (`src/causal_delta_xp.py`)**: Matches screened shots (`N = 891`) against unscreened control shots (`N = 542`) on initial possession context, decomposing total `ΔxP` into **Spatial Creation** and **Offensive Read** with 95% bootstrap confidence intervals.
3. **25 fps Screen Detection & Delayed Advantage (`src/screen_detector.py`, `src/delayed_advantage.py`)**: Detects screen geometry at 25 fps and reconstructs post-screen pass chains (`0`, `1`, or `2` passes via `passes` + `touches`) to capture delayed advantages (e.g., *Corner 3s*).

| Metric (Observed OOF / Matched) | Value |
| :--- | :--- |
| `xP` Model OOF ROC-AUC (5-fold match CV) | `0.6221` (Calibrated Brier: `0.2341`) |
| `xP` Correlation vs. SkillCorner `shotQuality` | `0.6204` |
| Overall Screened `ΔxP` (vs. matched controls) | `+0.0482` pts/shot (`95% CI: [+0.0288, +0.0680]`) |
| `ΔxP` Decomposition (Creation / Offensive Read) | `+0.0632` / `-0.0151` pts/shot |
| Off-Ball vs. On-Ball `ΔxP` | `+0.0687` (`N=149`) vs. `+0.0440` (`N=742`) pts/shot |

---

## 2. Interactive Streamlit Suite (7 Tabs)

1. **Shot & Screen Explorer (FIBA)**: Spatial shot mapping, contextual filters, and screen-to-shot vectors.
2. **25 fps Sequence Viewer**: Frame-by-frame player/ball/screen animation with `ΔxP` outlier filtering.
3. **2D Correlations (Players & Teams)**: Cross-analysis between season-level (293 games) and micro tracking (10 games).
4. **Delayed Advantage Tracker**: Post-screen pass chains (`0`/`1`/`2` passes), `xP` vs. `PPS`, and *Corner 3* mapping.
5. **Shot Quality vs. Shot Making Matrix**: 4-quadrant view separating tactical creation (`xP`) from individual finishing (`PPS − xP`).
6. **Duo Synergy & Defensive Scouting**: `Handler Archetype × Screener Archetype` matrix, Top 10 duos, and defensive vulnerabilities (`defTeamId × Coverage × FIBA Zone`).
7. **Tactical Synthesis & Insights**: Automated takeaways with one-click *drill-down* to Tabs 1 & 2.

---

## 3. Reproduce in a Clean Environment

> **Note on Data**: In accordance with competition rules, SkillCorner raw and processed datasets are excluded from this repository. Place the provided `opendata-basketball/` folder at the repository root before running the pipeline.

### Option A: `uv` (Recommended)

```bash
git clone <REPO_URL>
cd AC2
uv sync --frozen
```

### Option B: `pip` + `venv`

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Regenerate Data & Models (from `opendata-basketball/`)

```bash
uv run python -m src.run_all
```

### Launch the Streamlit App & Run Tests

```bash
uv run streamlit run app/streamlit_app.py
uv run pytest tests/test_pipeline_e2e.py
```

---

## 4. License & Open-Source Stack

Released under the **MIT License** ([LICENSE.md](LICENSE.md)). Built with open-source Python packages: `streamlit`, `lightgbm`, `scikit-learn`, `duckdb`, `pandas`, `pyarrow`, `matplotlib`, `mplbasketball`, `skillcornerviz`, and `plotly`.
