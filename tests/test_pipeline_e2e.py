"""End-to-end integration tests across Modules 1–6 and the 3-tab Streamlit UI.

Data-dependent tests automatically skip when ``data/processed/`` is absent (e.g., on a clean
``git clone``), and NEVER overwrite files inside ``data/processed/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.correlation_scatter import _prepare_micro_player_metrics, _prepare_micro_team_metrics
from app.components.duo_synergy_scouting_tab import prepare_defensive_scouting, prepare_duo_synergy_tables
from app.components.shot_quality_matrix_tab import prepare_macro_matrix_data, prepare_micro_matrix_data
from app.components.shot_screen_explorer import _plot_fiba_half_court_shots
from app.components.tracking_player_2d import _build_25fps_animation
from src.config import MODELS_DIR, PROCESSED_DIR
from src.delayed_advantage import (
    CAT_DELAYED_1,
    CAT_DELAYED_2,
    CAT_DIRECT,
    CORE_DELAY_CATS,
    build_delayed_advantage_dataset,
    compute_delay_profile_summary,
)
from src.tactical_decision import DEFENSE_TYPES, SCREEN_TYPES, evaluate_tactical_choices, load_possession_snapshot
from src.xp_model import FEATURE_COLS, FORBIDDEN_IDENTITY_COLS, MEDIATOR_COLS

DATA_AVAILABLE = (PROCESSED_DIR / "micro" / "shots_delayed_advantage.parquet").exists() and (
    PROCESSED_DIR / "tracking" / "114086.parquet"
).exists()

requires_data = pytest.mark.skipif(
    not DATA_AVAILABLE,
    reason="Requires processed SkillCorner data in data/processed/",
)


@requires_data
def test_module1_macro_and_micro() -> None:
    p_comb = pd.read_parquet(PROCESSED_DIR / "season_players_combined.parquet")
    p_bh = pd.read_parquet(PROCESSED_DIR / "season_players_ball_handler.parquet")
    p_sc = pd.read_parquet(PROCESSED_DIR / "season_players_screener.parquet")
    teams = pd.read_parquet(PROCESSED_DIR / "season_teams.parquet")

    assert p_comb["canonical_player_id"].is_unique
    assert len(teams) == 18
    meta_cols = {"canonical_player_id", "player_name", "team_name", "games_played", "possessions_played"}
    assert all(c.startswith("handler_") for c in p_bh.columns if c not in meta_cols)
    assert all(c.startswith("screener_") for c in p_sc.columns if c not in meta_cols)
    assert len(list((PROCESSED_DIR / "tracking").glob("*.parquet"))) == 10


@requires_data
def test_module2_screen_detection_relaxed_and_strict() -> None:
    det = pd.read_parquet(PROCESSED_DIR / "micro" / "detected_screens_25fps.parquet")
    assert set(det["screen_family"].unique()) == {"on_ball", "off_ball"}
    assert {"Pick & Roll", "Pick & Pop", "DHO", "Pin-down", "Flare", "Back-screen"}.issubset(set(det["screen_subtype"].unique()))
    assert det["separation_created_m"].notna().all()

    ev = json.loads((PROCESSED_DIR / "micro" / "screen_detector_eval.json").read_text(encoding="utf-8"))
    assert ev["on_ball"]["f1"] >= 0.70
    assert ev["off_ball"]["f1"] >= 0.60
    assert "strict_1s" in ev["on_ball"] and "strict_1s" in ev["off_ball"]


@requires_data
def test_module3_xp_no_identity_no_mediators_beats_baseline() -> None:
    assert not (set(FEATURE_COLS) & FORBIDDEN_IDENTITY_COLS)
    assert not (set(FEATURE_COLS) & set(MEDIATOR_COLS))

    metrics = json.loads((MODELS_DIR / "xp_metrics.json").read_text(encoding="utf-8"))
    assert metrics["mean_p_make_2pt"] > metrics["mean_p_make_3pt"]
    assert metrics["mean_xp_open"] > metrics["mean_xp_contested_plus"]
    assert abs(metrics["actual_make_rate_fga"] - metrics["mean_oof_p_make_fga"]) < 0.01
    # Must strictly beat simple distance + 3pt baseline on OOF AUC, Brier, and Log-Loss
    base = metrics["baseline_dist_3pt"]
    assert metrics["oof_roc_auc"] > base["roc_auc"]
    assert metrics["oof_brier"] < base["brier"]
    assert metrics["oof_logloss"] < base["logloss"]

    shots = pd.read_parquet(PROCESSED_DIR / "micro" / "shots_with_xp.parquet")
    assert shots["xp"].between(0.0, 3.0).all()


@requires_data
def test_module4_comparative_delta_xp_and_gt_robustness() -> None:
    rep = json.loads((MODELS_DIR / "causal_delta_xp_report.json").read_text(encoding="utf-8"))
    assert max(rep["smd_after_matching"].values()) < 0.10
    assert "half_court_25fps" in rep
    assert "half_court_official_gt" in rep
    assert "actual_pps_fga" in rep["half_court_25fps"]
    assert "placebo_within_match" in rep
    assert abs(rep["placebo_within_match"]["placebo_dr_mean"]) < 0.02

    shots = pd.read_parquet(PROCESSED_DIR / "micro" / "shots_causal_delta_xp.parquet")
    # Ensure old flawed OOD hybrid decomposition columns were removed
    assert "delta_xp_screen_creation" not in shots.columns
    assert "delta_xp_offensive_read" not in shots.columns
    assert "has_gt_screen" in shots.columns


@requires_data
def test_module6_unified_window_and_no_overwrite() -> None:
    shots = pd.read_parquet(PROCESSED_DIR / "micro" / "shots_causal_delta_xp.parquet")
    # save=False guarantees tests never mutate data/processed/
    df_del = build_delayed_advantage_dataset(save=False)
    assert len(df_del) == len(shots)
    # Unified 6.0s window: exact same control count as Module 4!
    assert int((df_del["delay_category"] == "No preceding screen").sum()) == int((~shots["has_screen"]).sum())
    assert {CAT_DIRECT, CAT_DELAYED_1, CAT_DELAYED_2}.issubset(set(df_del["delay_category"].unique()))
    missed_fouled = df_del["fouled"].fillna(False) & (~df_del["outcome"].fillna(False))
    assert not df_del.loc[missed_fouled, "is_fiba_fga"].any()

    summary = compute_delay_profile_summary(df_del, CORE_DELAY_CATS, half_court_only=True)
    assert len(summary) == 4
    assert summary["Actual PPS (FIBA FGA)"].notna().all()


@requires_data
def test_tactical_simulator_real_possession_and_validation() -> None:
    df_del = pd.read_parquet(PROCESSED_DIR / "micro" / "shots_delayed_advantage.parquet")
    r0 = df_del[df_del["has_screen"].astype(bool) & df_del["screen_frame"].notna()].iloc[0]
    snap = load_possession_snapshot(
        game_id=int(r0["gameId"]),
        screen_frame=int(r0["screen_frame"]),
        off_team_id=int(r0["offTeamId"]),
        screener_id=r0["screener_id"],
        beneficiary_id=r0["beneficiary_id"],
    )
    assert snap is not None
    ranked, summary = evaluate_tactical_choices(
        off_players=snap["off"],
        def_players=snap["def"],
        screen_type=str(r0["screen_subtype"]),
        defense_type=str(r0["screen_coverage"]),
        shot_clock=12.0,
        df_delayed=df_del,
    )
    assert not ranked.empty and "What-If Score" in ranked.columns
    assert summary["best_xp"] > 0.0

    val_path = MODELS_DIR / "simulator_validation.json"
    assert val_path.exists()
    val = json.loads(val_path.read_text(encoding="utf-8"))
    assert val.get("n_evaluated", 0) >= 50


@requires_data
def test_viz_components_and_3tab_streamlit_apptest() -> None:
    micro = PROCESSED_DIR / "micro"
    shots = pd.read_parquet(micro / "shots_delayed_advantage.parquet")
    screens = pd.read_parquet(micro / "detected_screens_25fps.parquet")
    rosters = pd.read_parquet(micro / "rosters.parquet")
    matches = pd.read_parquet(micro / "matches.parquet")
    season_players = pd.read_parquet(PROCESSED_DIR / "season_players_combined.parquet")
    season_teams = pd.read_parquet(PROCESSED_DIR / "season_teams.parquet")

    sc_coords = screens[["chanceId", "frame", "x_m", "y_m"]].rename(
        columns={"frame": "screen_frame", "x_m": "screen_x_m", "y_m": "screen_y_m"}
    )
    df_s = shots.merge(sc_coords.drop_duplicates(["chanceId", "screen_frame"]), on=["chanceId", "screen_frame"], how="left")
    fig1 = _plot_fiba_half_court_shots(df_s.head(100), "ΔxP (vs matched ctrl)", True)
    plt.close(fig1)

    gid = 114086
    tr = pd.read_parquet(PROCESSED_DIR / "tracking" / f"{gid}.parquet")
    cid = screens[screens["gameId"] == gid]["chanceId"].iloc[0]
    tr_seq = tr[tr["chanceId"] == cid]
    p_map = rosters.drop_duplicates("playerId").set_index("playerId")["playerName"].to_dict()
    fig2 = _build_25fps_animation(
        tr_seq=tr_seq,
        seq_screens=screens[screens["chanceId"] == cid],
        seq_shots=shots[shots["chanceId"] == cid],
        p_map=p_map,
        off_team_id=int(tr_seq["offTeamId"].iloc[0]),
        oriented_mode=True,
        step_frames=2,
    )
    assert len(fig2.frames) > 0

    assert len(_prepare_micro_player_metrics(shots, screens, rosters)) > 50
    assert len(_prepare_micro_team_metrics(shots, screens, matches)) > 10

    # Verify unified PPS scale between micro and macro matrices (~0.8–1.4 pts/shot)
    m_micro = prepare_micro_matrix_data(shots, rosters, matches, entity="Teams", role_filter=None)
    m_macro = prepare_macro_matrix_data(season_teams, entity="Teams")
    assert 0.7 <= float(m_micro["shot_quality"].mean()) <= 1.4
    assert 0.7 <= float(m_macro["shot_quality"].mean()) <= 1.4

    mat, duos = prepare_duo_synergy_tables(shots, season_players, rosters)
    assert len(mat) == 4 and "eb_delta_xp" in duos.columns
    first_def_tid = int(screens["defTeamId"].dropna().iloc[0])
    cov, zc = prepare_defensive_scouting(shots, screens, matches, first_def_tid)
    assert len(cov) > 0 and "eb_delta_xp_conceded" in zc.columns

    # Headless Streamlit AppTest: verify 3 tabs AND explicitly click "Real 25 fps possession"!
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"Streamlit AppTest failed on initial load: {at.exception}"
    tab_labels = {t.label for t in at.tabs}
    expected_top_tabs = {
        "📊 1. Study Findings: Screens & Delayed Advantage",
        "🎯 2. What-If Simulator & 25 fps Film Room",
        "🧭 3. Scouting: Shot Quality, Shot Making & Synergies",
    }
    assert expected_top_tabs.issubset(tab_labels)

    # Trigger the formerly broken "Real 25 fps possession" mode and verify screen/defense sync!
    at.radio(key="td_src_mode").set_value("Real 25 fps possession").run()
    assert not at.exception, f"Real 25 fps possession mode failed: {at.exception}"

    hc_scr = shots[shots["has_screen"].astype(bool) & shots["screen_frame"].notna()]
    if "in_half_court" in hc_scr.columns:
        hc_scr = hc_scr[hc_scr["in_half_court"].astype(bool)]
    first_real = hc_scr.iloc[0]
    exp_stype = str(first_real["screen_subtype"])
    exp_cov = str(first_real["screen_coverage"])
    if exp_stype in SCREEN_TYPES:
        assert at.selectbox(key="td_screen_type").value == exp_stype
    if exp_cov in DEFENSE_TYPES:
        assert at.selectbox(key="td_defense_type").value == exp_cov
