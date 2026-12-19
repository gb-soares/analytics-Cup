"""Unified 3-Tab Editorial Streamlit Suite for Liga ACB 2025–2026 Screen & Shot Quality Study."""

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
from app.theme import inject_editorial_css, render_hero
from src.config import MODELS_DIR, PROCESSED_DIR
from src.delayed_advantage import build_delayed_advantage_dataset

st.set_page_config(
    page_title="PySport Analytics — Liga ACB 2025–2026 Shot Quality",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed",
)


REQUIRED_PROCESSED_FILES: tuple[Path, ...] = (
    PROCESSED_DIR / "micro" / "shots_causal_delta_xp.parquet",
    PROCESSED_DIR / "micro" / "detected_screens_25fps.parquet",
    PROCESSED_DIR / "micro" / "rosters.parquet",
    PROCESSED_DIR / "micro" / "matches.parquet",
    PROCESSED_DIR / "season_players_combined.parquet",
    PROCESSED_DIR / "season_teams.parquet",
)


def missing_processed_files() -> list[Path]:
    """Return required processed parquet files that have not yet been generated."""
    return [p for p in REQUIRED_PROCESSED_FILES if not p.exists()]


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
    inject_editorial_css()

    render_hero(
        kicker="Analytics Cup 2.0 · Shot Quality Study",
        title="Liga ACB 2025–2026: How Screens Shape Shot Quality",
    )

    missing = missing_processed_files()
    if missing:
        st.warning(
            "Processed datasets are not built yet (SkillCorner data is excluded from the public repository per competition rules)."
        )
        st.markdown(
            "To populate the app locally:\n"
            "1. Place the official `opendata-basketball/` folder at the repository root.\n"
            "2. Run the full pipeline:\n"
            "```bash\n"
            "uv run python -m src.run_all\n"
            "```\n"
            "3. Refresh this page."
        )
        st.stop()

    data = load_core_datasets()
    xp_m = data["xp_metrics"]
    c_rep = data["causal_report"]

    tab1, tab2, tab3 = st.tabs([
        "Overview & Study Findings",
        "What-If Simulator & 25 fps Film Room",
        "Scouting & Synergies",
    ])

    with tab1:
        render_study_findings_tab(
            df_delayed=data["shots_delayed"],
            xp_metrics=xp_m,
            causal_report=c_rep,
            detector_eval=data["detector_eval"],
            df_screens=data["screens"],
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
                "Duo Synergy & Defensive Coverage Scouting",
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
