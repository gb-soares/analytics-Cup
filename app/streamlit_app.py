"""Unified 3-Tab English Streamlit Suite for Liga ACB 2025–2026 Screen & Shot Quality Study."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.correlation_scatter import render_correlation_scatter
from app.components.duo_synergy_scouting_tab import render_duo_synergy_scouting_tab
from app.components.shot_quality_matrix_tab import render_shot_quality_matrix_tab
from app.components.study_findings_tab import render_study_findings_tab
from app.components.tactical_simulator_tab import render_tactical_simulator_tab
from src.config import MODELS_DIR, PROCESSED_DIR
from src.delayed_advantage import build_delayed_advantage_dataset

st.set_page_config(
    page_title="Liga ACB 2025–2026 — How Screens Shape Shot Quality",
    page_icon="🏀",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_core_datasets() -> dict:
    micro = PROCESSED_DIR / "micro"
    data = {
        "shots": pd.read_parquet(micro / "shots_causal_delta_xp.parquet"),
        "screens": pd.read_parquet(micro / "detected_screens_25fps.parquet"),
        "rosters": pd.read_parquet(micro / "rosters.parquet"),
        "matches": pd.read_parquet(micro / "matches.parquet"),
        "season_players": pd.read_parquet(PROCESSED_DIR / "season_players_combined.parquet"),
        "season_teams": pd.read_parquet(PROCESSED_DIR / "season_teams.parquet"),
    }
    delayed_path = micro / "shots_delayed_advantage.parquet"
    if delayed_path.exists():
        data["shots_delayed"] = pd.read_parquet(delayed_path)
    else:
        data["shots_delayed"] = build_delayed_advantage_dataset(
            df_shots=data["shots"], df_screens=data["screens"], save=False
        )

    def _read_json(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    data["xp_metrics"] = _read_json(MODELS_DIR / "xp_metrics.json")
    data["causal_report"] = _read_json(MODELS_DIR / "causal_delta_xp_report.json")
    data["detector_eval"] = _read_json(micro / "screen_detector_eval.json")
    data["sim_validation"] = _read_json(MODELS_DIR / "simulator_validation.json")
    return data


def main() -> None:
    st.title("🏀 Liga ACB 2025–2026: How Screens Shape Shot Quality")
    st.markdown(
        "**PySport Analytics Cup 2.0 (Shot Quality)** — SkillCorner data: "
        "**18 teams** (31–34 games/team in season aggregates) + **10 full games at 25 fps** calibrated to a **FIBA court (28 m × 15 m)**."
    )

    data = load_core_datasets()
    xp_m = data["xp_metrics"]
    c_rep = data["causal_report"]

    with st.sidebar:
        st.header("Model & Study Snapshot")
        if xp_m:
            base_m = xp_m.get("baseline_dist_3pt", {})
            st.markdown("**Pure Spatial `xP` (17 features)**")
            st.write(f"- OOF AUC: `{xp_m.get('oof_roc_auc', '—')}` *(vs. baseline `{base_m.get('roc_auc', '—')}`)*")
            st.write(f"- OOF Brier: `{xp_m.get('oof_brier', '—')}` *(vs. baseline `{base_m.get('brier', '—')}`)*")
            st.write(f"- `r` vs. SkillCorner SQ: `{xp_m.get('corr_with_skillcorner_shotQuality', '—')}`")
            st.caption("No shooter IDs · No mediators · No isotonic distortion")
        if c_rep:
            st.markdown("---")
            st.markdown("**Half-Court Comparative Lift**")
            st.write(f"- Screened: `{c_rep.get('n_screened_shots', '—')}` | Controls: `{c_rep.get('n_control_shots', '—')}`")
            ci = c_rep.get("overall_delta_xp_ci95", [0.0, 0.0])
            st.write(f"- DR-ATT (`xP`): `{c_rep.get('overall_mean_delta_xp', 0):+.4f}` pts/shot")
            st.write(f"- Cluster 95% CI: `[{ci[0]:+.4f}, {ci[1]:+.4f}]`")
            pps_t = c_rep.get("overall_actual_pps_screen_fga", 0.0)
            pps_c = c_rep.get("overall_actual_pps_ctrl_fga", 0.0)
            st.write(f"- Actual FIBA PPS: `{pps_t:.3f}` vs. `{pps_c:.3f}`")
            gt_xp = c_rep.get("half_court_official_gt", {}).get("xp", {})
            if gt_xp:
                st.write(f"- Official SC GT DR-ATT: `{gt_xp.get('dr_att', 0):+.4f}`")
        st.markdown("---")
        st.caption("Open-source library: `screen_xp` · MIT License")

    tab1, tab2, tab3 = st.tabs([
        "📊 1. Study Findings: Screens & Delayed Advantage",
        "🎯 2. What-If Simulator & 25 fps Film Room",
        "🧭 3. Scouting: Shot Quality, Shot Making & Synergies",
    ])

    with tab1:
        render_study_findings_tab(
            df_delayed=data["shots_delayed"],
            xp_metrics=xp_m,
            causal_report=c_rep,
            detector_eval=data["detector_eval"],
        )

    with tab2:
        render_tactical_simulator_tab(
            df_delayed=data["shots_delayed"],
            df_screens=data["screens"],
            rosters=data["rosters"],
            matches=data["matches"],
            sim_validation=data["sim_validation"],
        )

    with tab3:
        sub_view = st.radio(
            "Scouting view",
            [
                "Shot Quality vs. Shot Making Matrix (PPS scale)",
                "Duo Synergy & Defensive Coverage Scouting (EB-shrunk)",
                "2D Descriptive Correlation Explorer",
            ],
            horizontal=True,
            key="tab3_subview",
        )
        if sub_view.startswith("Shot Quality"):
            render_shot_quality_matrix_tab(
                df_delayed=data["shots_delayed"],
                season_players=data["season_players"],
                season_teams=data["season_teams"],
                rosters=data["rosters"],
                matches=data["matches"],
            )
        elif sub_view.startswith("Duo Synergy"):
            render_duo_synergy_scouting_tab(
                df_delayed=data["shots_delayed"],
                df_screens=data["screens"],
                season_players=data["season_players"],
                rosters=data["rosters"],
                matches=data["matches"],
            )
        else:
            render_correlation_scatter(
                season_players=data["season_players"],
                season_teams=data["season_teams"],
                df_shots=data["shots_delayed"],
                df_screens=data["screens"],
                rosters=data["rosters"],
                matches=data["matches"],
            )


if __name__ == "__main__":
    main()
