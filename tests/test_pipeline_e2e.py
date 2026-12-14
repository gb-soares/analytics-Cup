"""End-to-end sanity & smoke tests across Modules 1-5."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.components.correlation_scatter import _prepare_micro_player_metrics, _prepare_micro_team_metrics
from app.components.shot_screen_explorer import _plot_fiba_half_court_shots
from app.components.tracking_player_2d import _build_25fps_animation
from src.config import MODELS_DIR, PROCESSED_DIR
from src.xp_model import FEATURE_COLS


def test_module1_macro_and_micro() -> None:
    p_comb = pd.read_parquet(PROCESSED_DIR / "season_players_combined.parquet")
    p_bh = pd.read_parquet(PROCESSED_DIR / "season_players_ball_handler.parquet")
    p_sc = pd.read_parquet(PROCESSED_DIR / "season_players_screener.parquet")
    teams = pd.read_parquet(PROCESSED_DIR / "season_teams.parquet")

    assert p_comb["canonical_player_id"].is_unique
    assert len(teams) == 18
    assert all(c.startswith("handler_") for c in p_bh.columns if c not in {"canonical_player_id", "player_name", "team_name", "games_played", "possessions_played"})
    assert all(c.startswith("screener_") for c in p_sc.columns if c not in {"canonical_player_id", "player_name", "team_name", "games_played", "possessions_played"})

    # Check 10 tracking files exist
    tr_files = list((PROCESSED_DIR / "tracking").glob("*.parquet"))
    assert len(tr_files) == 10
    print("[PASS] Module 1 macro/micro separation & tracking cache checks")


def test_module2_screen_detection() -> None:
    det = pd.read_parquet(PROCESSED_DIR / "micro" / "detected_screens_25fps.parquet")
    assert set(det["screen_family"].unique()) == {"on_ball", "off_ball"}
    assert {"Pick & Roll", "Pick & Pop", "DHO", "Pin-down", "Flare", "Back-screen"}.issubset(set(det["screen_subtype"].unique()))
    assert {"Drop/Soft", "Switch", "Hedge/Show", "Blitz", "Under", "Over"}.issubset(set(det["coverage"].unique()))
    assert det["separation_created_m"].notna().all()

    ev = json.loads((PROCESSED_DIR / "micro" / "screen_detector_eval.json").read_text(encoding="utf-8"))
    assert ev["on_ball"]["f1"] >= 0.70
    assert ev["off_ball"]["f1"] >= 0.60
    print(f"[PASS] Module 2 screens={len(det)}, on_ball F1={ev['on_ball']['f1']}, off_ball F1={ev['off_ball']['f1']}")


def test_module3_xp_no_identity() -> None:
    forbidden = {"shooterId", "offTeamId", "defTeamId", "gameId", "closestDefId", "passerId", "blockerId", "player_name"}
    assert not (set(FEATURE_COLS) & forbidden)

    metrics = json.loads((MODELS_DIR / "xp_metrics.json").read_text(encoding="utf-8"))
    assert metrics["mean_p_make_2pt"] > metrics["mean_p_make_3pt"]
    assert metrics["mean_xp_open"] > metrics["mean_xp_contested_plus"]
    assert abs(metrics["actual_make_rate_fga"] - metrics["mean_oof_p_make_fga"]) < 0.01

    shots = pd.read_parquet(PROCESSED_DIR / "micro" / "shots_with_xp.parquet")
    assert shots["xp"].between(0.0, 3.0).all()
    print(f"[PASS] Module 3 xP AUC={metrics['oof_roc_auc']}, Brier={metrics['oof_brier_calibrated']}")


def test_module4_causal_delta_xp() -> None:
    rep = json.loads((MODELS_DIR / "causal_delta_xp_report.json").read_text(encoding="utf-8"))
    assert rep["decomp_max_additivity_err"] < 1e-9
    max_smd_after = max(rep["smd_after_matching"].values())
    assert max_smd_after < 0.10, f"Covariate imbalance remains: max SMD={max_smd_after}"
    assert rep["overall_delta_xp_ci95"][0] > 0.0
    print(f"[PASS] Module 4 Delta xP={rep['overall_mean_delta_xp']:+.4f}, max SMD after={max_smd_after:.4f}")


def test_module5_viz_smoke() -> None:
    micro = PROCESSED_DIR / "micro"
    shots = pd.read_parquet(micro / "shots_causal_delta_xp.parquet")
    screens = pd.read_parquet(micro / "detected_screens_25fps.parquet")
    rosters = pd.read_parquet(micro / "rosters.parquet")
    matches = pd.read_parquet(micro / "matches.parquet")

    # 1. Half-court plot smoke test
    sc_coords = screens[["chanceId", "frame", "x_m", "y_m"]].rename(
        columns={"frame": "screen_frame", "x_m": "screen_x_m", "y_m": "screen_y_m"}
    )
    df_s = shots.merge(sc_coords.drop_duplicates(["chanceId", "screen_frame"]), on=["chanceId", "screen_frame"], how="left")
    fig1 = _plot_fiba_half_court_shots(df_s.head(100), "Gain ΔxP", True)
    plt.close(fig1)

    # 2. 25fps animation smoke test
    gid = 114086
    tr = pd.read_parquet(PROCESSED_DIR / "tracking" / f"{gid}.parquet")
    cid = screens[screens["gameId"] == gid]["chanceId"].iloc[0]
    tr_seq = tr[tr["chanceId"] == cid]
    off_tid = int(tr_seq["offTeamId"].iloc[0])
    p_map = rosters.drop_duplicates("playerId").set_index("playerId")["playerName"].to_dict()
    fig2 = _build_25fps_animation(
        tr_seq=tr_seq,
        seq_screens=screens[screens["chanceId"] == cid],
        seq_shots=shots[shots["chanceId"] == cid],
        p_map=p_map,
        off_team_id=off_tid,
        oriented_mode=True,
        step_frames=2,
    )
    assert len(fig2.frames) > 0

    # 3. Correlation helpers smoke test
    mp = _prepare_micro_player_metrics(shots, screens, rosters)
    mt = _prepare_micro_team_metrics(shots, screens, matches)
    assert len(mp) > 50 and len(mt) > 10

    # 4. Streamlit AppTest headless render
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit AppTest failed with: {at.exception}"
    print("[PASS] Module 5 visualization components + Streamlit AppTest passed cleanly")


if __name__ == "__main__":
    test_module1_macro_and_micro()
    test_module2_screen_detection()
    test_module3_xp_no_identity()
    test_module4_causal_delta_xp()
    test_module5_viz_smoke()
    print("ALL END-TO-END TESTS PASSED!")
