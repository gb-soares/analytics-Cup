"""Module 5: Unified Streamlit Suite for Liga ACB Screen & Shot Quality Study."""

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
from app.components.delayed_advantage_tab import render_delayed_advantage_tab
from app.components.duo_synergy_scouting_tab import render_duo_synergy_scouting_tab
from app.components.shot_quality_matrix_tab import render_shot_quality_matrix_tab
from app.components.shot_screen_explorer import render_shot_screen_explorer
from app.components.tactical_synthesis_tab import render_tactical_synthesis_tab
from app.components.tracking_player_2d import render_tracking_player_2d
from src.config import MODELS_DIR, PROCESSED_DIR
from src.delayed_advantage import build_delayed_advantage_dataset

st.set_page_config(
    page_title="Liga ACB — Impact Tactique des Écrans sur la Qualité de Tir",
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
        data["shots_delayed"] = build_delayed_advantage_dataset(df_shots=data["shots"], df_screens=data["screens"], save=True)
    xp_metrics_path = MODELS_DIR / "xp_metrics.json"
    causal_path = MODELS_DIR / "causal_delta_xp_report.json"
    data["xp_metrics"] = json.loads(xp_metrics_path.read_text(encoding="utf-8")) if xp_metrics_path.exists() else {}
    data["causal_report"] = json.loads(causal_path.read_text(encoding="utf-8")) if causal_path.exists() else {}
    return data


def main() -> None:
    st.title("🏀 Liga ACB 2025-2026 : Comment un écran influence la qualité d'un tir")
    st.markdown(
        "Étude tactique basée sur les données **SkillCorner** (293 matchs saison + 10 matchs tracking optique à **25 fps**). "
        "Toutes les géométries sont calibrées sur un terrain **FIBA (28 m × 15 m)**."
    )

    data = load_core_datasets()
    xp_m = data["xp_metrics"]
    c_rep = data["causal_report"]

    # High-level study banner
    with st.sidebar:
        st.header("Synthèse des modèles")
        if xp_m:
            st.markdown("**Modèle xP (sans identité tireur)**")
            st.write(f"- AUC OOF (5-fold match) : `{xp_m.get('oof_roc_auc', '—')}`")
            st.write(f"- Brier Score calibré : `{xp_m.get('oof_brier_calibrated', '—')}`")
            st.write(f"- Corrélation vs SkillCorner SQ : `{xp_m.get('corr_with_skillcorner_shotQuality', '—')}`")
        if c_rep:
            st.markdown("---")
            st.markdown("**Inférence comparative (ΔxP)**")
            st.write(f"- Tirs avec écran : `{c_rep.get('n_screened_shots', '—')}` | Contrôles : `{c_rep.get('n_control_shots', '—')}`")
            st.write(f"- ΔxP global : `{c_rep.get('overall_mean_delta_xp', 0):+.4f}` pts/tir")
            st.write(f"  - Création spatiale : `{c_rep.get('overall_mean_delta_screen_creation', 0):+.4f}`")
            st.write(f"  - Lecture offensive : `{c_rep.get('overall_mean_delta_offensive_read', 0):+.4f}`")
            ci = c_rep.get("overall_delta_xp_ci95", [0, 0])
            st.write(f"- IC 95% bootstrap : `[{ci[0]:+.4f}, {ci[1]:+.4f}]`")

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🎯 1. Explorateur Tirs & Écrans (FIBA)",
        "🎬 2. Visualiseur Séquences 25 fps",
        "📈 3. Corrélations 2D (Joueurs & Équipes)",
        "🔁 4. Traceur d'Avantage Différé",
        "🧭 5. Matrice Shot Quality vs Shot Making",
        "🤝 6. Synergie Duos & Scouting Défensif",
        "💡 7. Synthèse & Insights Tactiques",
    ])

    with tab1:
        render_shot_screen_explorer(
            df_shots=data["shots"],
            df_screens=data["screens"],
            rosters=data["rosters"],
            matches=data["matches"],
        )

    with tab2:
        render_tracking_player_2d(
            df_shots=data["shots"],
            df_screens=data["screens"],
            rosters=data["rosters"],
            matches=data["matches"],
        )

    with tab3:
        render_correlation_scatter(
            season_players=data["season_players"],
            season_teams=data["season_teams"],
            df_shots=data["shots"],
            df_screens=data["screens"],
            rosters=data["rosters"],
            matches=data["matches"],
        )

    with tab4:
        render_delayed_advantage_tab(df_delayed=data["shots_delayed"])

    with tab5:
        render_shot_quality_matrix_tab(
            df_delayed=data["shots_delayed"],
            season_players=data["season_players"],
            season_teams=data["season_teams"],
            rosters=data["rosters"],
            matches=data["matches"],
        )

    with tab6:
        render_duo_synergy_scouting_tab(
            df_delayed=data["shots_delayed"],
            df_screens=data["screens"],
            season_players=data["season_players"],
            rosters=data["rosters"],
            matches=data["matches"],
        )

    with tab7:
        render_tactical_synthesis_tab(
            df_delayed=data["shots_delayed"],
            df_screens=data["screens"],
            season_players=data["season_players"],
            season_teams=data["season_teams"],
            rosters=data["rosters"],
            matches=data["matches"],
            causal_report=c_rep,
        )


if __name__ == "__main__":
    main()
