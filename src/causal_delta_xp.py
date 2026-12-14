"""Module 4: Causal Comparative Inference (Delta xP) & Decomposition.

Matches every shot preceded by a detected 25fps screen against a control group of
non-screened shots taken under similar initial conditions (Propensity Score + Mahalanobis k-NN):
- Initial touch/start zone & distance
- Shot clock remaining
- Game context (score differential oriented for offense, period, transition flag)
- Shooter profile (season 3PA rate, average shot distance, drive volume — without outcome leakage)

Decomposes Delta xP = xP(screen) - xP(control) into two exact additive components:
1. Screen spatial creation gain (Delta xP_screen): effect of defensive separation & contest angle created
2. Offensive read efficiency vs defensive coverage (Delta xP_read): shot-location/selection conversion
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.config import HOOP_X_M, HOOP_Y_M, MODELS_DIR, PROCESSED_DIR
from src.xp_model import FEATURE_COLS

SPATIAL_DEF_COLS: list[str] = [
    "closest_def_dist_m",
    "second_def_dist_m",
    "n_def_within_2m",
    "def_closing_speed_mps",
    "contest_angle_deg",
    "contest_corridor_pressure",
    "def_in_paint_count",
]

READ_SELECTION_COLS: list[str] = [
    "dist_hoop_m",
    "angle_abs_deg",
    "is_three",
    "in_ra",
    "in_paint",
    "is_corner_3",
    "shooter_speed_mps",
    "shooter_radial_vel_mps",
    "shooter_lateral_speed_mps",
    "off_in_paint_count",
    "nearest_teammate_dist_m",
    "dribbles_before",
    "release_time_s",
    "catch_and_shoot",
]


def link_shots_to_screens(
    df_shots: pd.DataFrame,
    df_screens: pd.DataFrame,
    max_window_frames: int = 150,  # 6.0 seconds at 25fps
) -> pd.DataFrame:
    """Attach the most recent preceding screen within the same chanceId (<= 6.0s) to each shot."""
    screens_by_chance = {cid: grp.sort_values("frame") for cid, grp in df_screens.groupby("chanceId", sort=False)}
    linked_rows: list[dict[str, Any]] = []

    for _, shot in df_shots.iterrows():
        cid = str(shot["chanceId"])
        s_frame = int(shot["startFrame"])
        shooter_id = int(shot["shooterId"])
        cand = screens_by_chance.get(cid)

        rec: dict[str, Any] = {
            "shot_id": str(shot["id"]),
            "has_screen": False,
            "screen_family": "no_screen",
            "screen_subtype": "no_screen",
            "screen_coverage": "none",
            "screen_location_type": "none",
            "screen_fiba_zone": "none",
            "screen_frame": np.nan,
            "time_since_screen_s": np.nan,
            "screener_id": pd.NA,
            "beneficiary_id": pd.NA,
            "screen_sep_before_m": np.nan,
            "screen_sep_after_m": np.nan,
            "screen_separation_created_m": np.nan,
            "shooter_screen_role": "no_screen",
            "n_screens_in_chance": 0,
        }

        if cand is not None and not cand.empty:
            prior_all = cand[cand["frame"] <= s_frame]
            rec["n_screens_in_chance"] = int(len(prior_all))
            prior_win = prior_all[(s_frame - prior_all["frame"]) <= max_window_frames]
            if not prior_win.empty:
                # Prefer direct involvement if multiple screens occurred in window; otherwise latest screen
                direct_hits = prior_win[
                    (prior_win["beneficiaryId"] == shooter_id) | (prior_win["screenerId"] == shooter_id)
                ]
                chosen = direct_hits.iloc[-1] if not direct_hits.empty else prior_win.iloc[-1]

                b_id = int(chosen["beneficiaryId"])
                s_id = int(chosen["screenerId"])
                if shooter_id == b_id:
                    role = "beneficiary"
                elif shooter_id == s_id:
                    role = "screener"
                else:
                    role = "kickout_teammate"

                rec.update({
                    "has_screen": True,
                    "screen_family": str(chosen["screen_family"]),
                    "screen_subtype": str(chosen["screen_subtype"]),
                    "screen_coverage": str(chosen["coverage"]),
                    "screen_location_type": str(chosen["locationType"]),
                    "screen_fiba_zone": str(chosen["fiba_zone"]),
                    "screen_frame": int(chosen["frame"]),
                    "time_since_screen_s": float((s_frame - int(chosen["frame"])) / 25.0),
                    "screener_id": s_id,
                    "beneficiary_id": b_id,
                    "screen_sep_before_m": float(chosen["sep_before_m"]),
                    "screen_sep_after_m": float(chosen["sep_after_m"]),
                    "screen_separation_created_m": float(chosen["separation_created_m"]),
                    "shooter_screen_role": role,
                })

        linked_rows.append(rec)

    df_link = pd.DataFrame(linked_rows)
    return df_shots.merge(df_link, left_on="id", right_on="shot_id", how="inner", suffixes=("", "_lnk"))


def attach_initial_context_and_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Attach initial pre-screen covariates: touch start zone, game_phase, score diff, and shooter profile."""
    micro_dir = PROCESSED_DIR / "micro"
    touches = pd.read_parquet(micro_dir / "touches.parquet")[["id", "loc_x_m", "loc_y_m"]].rename(
        columns={"id": "touchId", "loc_x_m": "touch_start_x_m", "loc_y_m": "touch_start_y_m"}
    )
    chances = pd.read_parquet(micro_dir / "chances.parquet")[["id", "startFrame", "startGameClock"]].rename(
        columns={"id": "chanceId", "startFrame": "chance_start_frame", "startGameClock": "chance_start_gc"}
    )
    matches = pd.read_parquet(micro_dir / "matches.parquet")
    home_team_map = {int(r["id"]): int(r["home_team"]["id"]) for _, r in matches.iterrows()}

    players = pd.read_parquet(PROCESSED_DIR / "season_players_combined.parquet")
    prof_cols = [
        "canonical_player_id",
        "three_pa_rate",
        "avg_attempts_distance_m",
        "attempts_per_game",
        "handler_picks_per_game",
        "screener_picks_per_game",
    ]
    prof = players[[c for c in prof_cols if c in players.columns]].rename(
        columns={"canonical_player_id": "shooterId"}
    )

    out = (
        df.merge(touches, on="touchId", how="left")
        .merge(chances, on="chanceId", how="left")
        .merge(prof, on="shooterId", how="left")
    )

    # Game phase classification: Transition / Early Offense vs Jeu placé
    live_starts = {"FGDRB", "FTDRB", "TO", "JMP"}
    is_live_start = out["startType"].isin(live_starts) | out["transition"].astype(bool)
    elapsed_s = (out["startFrame"].astype(float) - out["chance_start_frame"].astype(float)) / 25.0
    out["game_phase"] = np.where(
        is_live_start & (elapsed_s >= 0.0) & (elapsed_s <= 7.0),
        "Transition / Early Offense",
        "Jeu placé",
    )

    # Initial ball distance from hoop (touch start if available, fallback to shot location)
    init_x = out["touch_start_x_m"].fillna(out["loc_x_m"])
    init_y = out["touch_start_y_m"].fillna(out["loc_y_m"])
    out["init_dist_hoop_m"] = np.hypot(init_x - HOOP_X_M, init_y - HOOP_Y_M)
    out["init_angle_abs_deg"] = np.abs(np.degrees(np.arctan2(init_y - HOOP_Y_M, init_x - HOOP_X_M)))

    # Score differential oriented for offense
    is_home_off = out.apply(lambda r: int(r["offTeamId"]) == home_team_map.get(int(r["gameId"]), -1), axis=1)
    h_sc = out["homeStartScore"].fillna(0).astype(float)
    a_sc = out["awayStartScore"].fillna(0).astype(float)
    out["off_score_diff"] = np.where(is_home_off, h_sc - a_sc, a_sc - h_sc)

    # Fill missing shooter profiles with league medians
    for c in ("three_pa_rate", "avg_attempts_distance_m", "attempts_per_game", "handler_picks_per_game", "screener_picks_per_game"):
        if c in out.columns:
            out[c] = out[c].fillna(out[c].median())
    out["shot_clock_clean"] = out["shot_clock"].fillna(out["shot_clock"].median())
    out["period_num"] = out["period"].fillna(1).astype(float)

    return out


def compute_smd(df: pd.DataFrame, covs: list[str], treat_col: str = "has_screen", weights: np.ndarray | None = None) -> dict[str, float]:
    """Compute Standardized Mean Differences (SMD) between treated and control groups."""
    t_mask = df[treat_col].to_numpy(dtype=bool)
    c_mask = ~t_mask
    smds: dict[str, float] = {}
    for col in covs:
        x = df[col].to_numpy(dtype=float)
        xt = x[t_mask]
        xc = x[c_mask]
        mt = float(np.nanmean(xt))
        vt = float(np.nanvar(xt))
        if weights is not None:
            wc = weights
            mc = float(np.average(xc, weights=wc)) if np.sum(wc) > 0 else float(np.nanmean(xc))
            vc = float(np.average((xc - mc) ** 2, weights=wc)) if np.sum(wc) > 0 else float(np.nanvar(xc))
        else:
            mc = float(np.nanmean(xc))
            vc = float(np.nanvar(xc))
        pooled = np.sqrt(0.5 * (vt + vc))
        smds[col] = round(abs(mt - mc) / pooled, 4) if pooled > 1e-8 else 0.0
    return smds


def run_causal_matching_and_decomposition(k_neighbors: int = 5) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Propensity + Mahalanobis k-NN matching and exact two-way Delta xP decomposition."""
    shots_xp = pd.read_parquet(PROCESSED_DIR / "micro" / "shots_with_xp.parquet")
    screens = pd.read_parquet(PROCESSED_DIR / "micro" / "detected_screens_25fps.parquet")

    df = link_shots_to_screens(shots_xp, screens)
    df = attach_initial_context_and_profile(df)

    # Matching covariates (initial context + shooter profile)
    match_covs = [
        "init_dist_hoop_m",
        "init_angle_abs_deg",
        "shot_clock_clean",
        "is_transition",
        "off_score_diff",
        "period_num",
        "three_pa_rate",
        "avg_attempts_distance_m",
        "handler_picks_per_game",
        "screener_picks_per_game",
    ]

    # Fit Propensity Score model P(has_screen | initial_context, shooter_profile)
    scaler = StandardScaler()
    X_m = scaler.fit_transform(df[match_covs].to_numpy(dtype=float))
    y_t = df["has_screen"].astype(int).to_numpy()
    ps_model = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    ps_model.fit(X_m, y_t)
    propensity = np.clip(ps_model.predict_proba(X_m)[:, 1], 0.01, 0.99)
    df["propensity_score"] = propensity

    # Combine standardized covariates + logit(propensity) for Mahalanobis / Euclidean k-NN matching
    logit_ps = np.log(propensity / (1.0 - propensity))
    X_match = np.column_stack([X_m, logit_ps * 1.5])

    treat_idx = np.where(df["has_screen"].to_numpy(dtype=bool))[0]
    ctrl_idx = np.where(~df["has_screen"].to_numpy(dtype=bool))[0]

    # Load trained xP model for exact counterfactual decomposition
    bundle = joblib.load(MODELS_DIR / "xp_lgbm.joblib")
    xp_model = bundle["model"]
    xp_iso = bundle["calibrator"]
    feat_cols: list[str] = bundle["features"]

    # Exact-stratum k-NN matching on game_phase (Jeu placé vs Transition / Early Offense)
    ctrl_total_weights = np.zeros(len(ctrl_idx), dtype=float)
    nn_pos_global = np.zeros((len(treat_idx), min(k_neighbors, len(ctrl_idx))), dtype=int)
    dists_global = np.zeros((len(treat_idx), min(k_neighbors, len(ctrl_idx))), dtype=float)
    weights_global = np.zeros((len(treat_idx), min(k_neighbors, len(ctrl_idx))), dtype=float)
    k_eff_global = min(k_neighbors, len(ctrl_idx))

    phases = df["game_phase"].to_numpy()
    for phase_val in np.unique(phases[treat_idx]):
        t_sub_mask = phases[treat_idx] == phase_val
        c_sub_mask = phases[ctrl_idx] == phase_val
        t_local_indices = np.where(t_sub_mask)[0]
        c_local_indices = np.where(c_sub_mask)[0]
        if len(c_local_indices) == 0:
            c_local_indices = np.arange(len(ctrl_idx))

        k_use = min(k_neighbors, len(c_local_indices))
        nn = NearestNeighbors(n_neighbors=k_use, metric="euclidean")
        nn.fit(X_match[ctrl_idx[c_local_indices]])
        d_sub, p_sub = nn.kneighbors(X_match[treat_idx[t_local_indices]])

        sigma = max(float(np.median(d_sub[:, 0])), 0.5)
        w_sub = np.exp(-0.5 * (d_sub / sigma) ** 2)
        w_sub /= np.sum(w_sub, axis=1, keepdims=True)

        for row_i, t_loc in enumerate(t_local_indices):
            c_mapped = c_local_indices[p_sub[row_i]]
            nn_pos_global[t_loc, :k_use] = c_mapped
            dists_global[t_loc, :k_use] = d_sub[row_i]
            weights_global[t_loc, :k_use] = w_sub[row_i]
            for w, j in zip(w_sub[row_i], c_mapped):
                ctrl_total_weights[j] += w

    nn_pos = nn_pos_global
    dists = dists_global
    weights_mat = weights_global

    smd_before = compute_smd(df, match_covs, "has_screen", weights=None)
    smd_after = compute_smd(df, match_covs, "has_screen", weights=ctrl_total_weights)

    # Prepare full feature matrix for counterfactual evaluation
    X_full = df[feat_cols].copy()
    xp_ctrl_baseline = np.full(len(df), np.nan, dtype=float)
    delta_xp_total = np.full(len(df), np.nan, dtype=float)
    delta_xp_screen = np.full(len(df), np.nan, dtype=float)
    delta_xp_read = np.full(len(df), np.nan, dtype=float)
    matched_ctrl_sep = np.full(len(df), np.nan, dtype=float)
    matched_ctrl_dist = np.full(len(df), np.nan, dtype=float)
    matched_dist_score = np.full(len(df), np.nan, dtype=float)

    xp_arr = df["xp"].to_numpy(dtype=float)
    closest_d_arr = df["closest_def_dist_m"].to_numpy(dtype=float)
    shot_val_arr = df["shot_value"].to_numpy(dtype=float)

    # Batch evaluate hybrid counterfactuals: control's shot-selection + treated shot's spatial advantage
    hybrid_frames: list[pd.DataFrame] = []
    hybrid_meta: list[tuple[int, int, float]] = []

    for i_local, t_i in enumerate(treat_idx):
        c_indices = ctrl_idx[nn_pos[i_local]]
        w_vec = weights_mat[i_local]

        ctrl_xp_i = float(np.sum(w_vec * xp_arr[c_indices]))
        ctrl_def_d = float(np.sum(w_vec * closest_d_arr[c_indices]))

        xp_ctrl_baseline[t_i] = ctrl_xp_i
        delta_xp_total[t_i] = xp_arr[t_i] - ctrl_xp_i
        matched_ctrl_sep[t_i] = ctrl_def_d
        matched_ctrl_dist[t_i] = float(np.sum(w_vec * df["dist_hoop_m"].to_numpy(dtype=float)[c_indices]))
        matched_dist_score[t_i] = float(dists[i_local, 0])

        # Construct k hybrid rows: control's read features + treated shot's spatial defense features
        ctrl_block = X_full.iloc[c_indices].copy()
        for sp_col in SPATIAL_DEF_COLS:
            ctrl_block[sp_col] = X_full.iloc[t_i][sp_col]
        hybrid_frames.append(ctrl_block)
        for k_idx, (c_j, w_ij) in enumerate(zip(c_indices, w_vec)):
            hybrid_meta.append((t_i, int(c_j), float(w_ij)))

    if hybrid_frames:
        X_hyb = pd.concat(hybrid_frames, ignore_index=True)
        hyb_p = xp_iso.predict(xp_model.predict_proba(X_hyb)[:, 1])
        # Compute hybrid xP using control shot's value (2 or 3) so spatial gain isolates separation effect
        c_vals = np.array([shot_val_arr[m[1]] for m in hybrid_meta], dtype=float)
        hyb_xp = hyb_p * c_vals

        # Aggregate weighted hybrid xP per treated shot
        hyb_sum = np.zeros(len(df), dtype=float)
        for idx_h, (t_i, _, w_ij) in enumerate(hybrid_meta):
            hyb_sum[t_i] += w_ij * hyb_xp[idx_h]

        for t_i in treat_idx:
            d_screen = hyb_sum[t_i] - xp_ctrl_baseline[t_i]
            d_read = xp_arr[t_i] - hyb_sum[t_i]
            delta_xp_screen[t_i] = d_screen
            delta_xp_read[t_i] = d_read

    df["xp_control_matched"] = xp_ctrl_baseline
    df["delta_xp"] = delta_xp_total
    df["delta_xp_screen_creation"] = delta_xp_screen
    df["delta_xp_offensive_read"] = delta_xp_read
    df["matched_ctrl_closest_def_m"] = matched_ctrl_sep
    df["def_separation_vs_ctrl_m"] = df["closest_def_dist_m"] - df["matched_ctrl_closest_def_m"]
    df["matched_ctrl_dist_hoop_m"] = matched_ctrl_dist
    df["match_knn_distance"] = matched_dist_score

    # Summary statistics & bootstrap CIs
    df_sc = df[df["has_screen"]].copy()
    rng = np.random.default_rng(42)
    boot_means = [
        float(np.mean(rng.choice(df_sc["delta_xp"].dropna().to_numpy(), size=len(df_sc), replace=True)))
        for _ in range(1000)
    ]

    summary_by_family = (
        df_sc.groupby("screen_family")
        .agg(
            n_shots=("id", "count"),
            mean_xp=("xp", "mean"),
            mean_xp_ctrl=("xp_control_matched", "mean"),
            mean_delta_xp=("delta_xp", "mean"),
            mean_delta_screen=("delta_xp_screen_creation", "mean"),
            mean_delta_read=("delta_xp_offensive_read", "mean"),
            mean_sep_vs_ctrl_m=("def_separation_vs_ctrl_m", "mean"),
            actual_pps=("points_scored", "mean"),
        )
        .round(4)
        .to_dict("index")
    )

    summary_by_subtype = (
        df_sc.groupby("screen_subtype")
        .agg(
            n_shots=("id", "count"),
            mean_xp=("xp", "mean"),
            mean_delta_xp=("delta_xp", "mean"),
            mean_delta_screen=("delta_xp_screen_creation", "mean"),
            mean_delta_read=("delta_xp_offensive_read", "mean"),
            mean_sep_vs_ctrl_m=("def_separation_vs_ctrl_m", "mean"),
            actual_pps=("points_scored", "mean"),
        )
        .round(4)
        .to_dict("index")
    )

    summary_by_coverage = (
        df_sc.groupby(["screen_family", "screen_coverage"])
        .agg(
            n_shots=("id", "count"),
            mean_xp=("xp", "mean"),
            mean_delta_xp=("delta_xp", "mean"),
            mean_delta_screen=("delta_xp_screen_creation", "mean"),
            mean_delta_read=("delta_xp_offensive_read", "mean"),
            mean_sep_vs_ctrl_m=("def_separation_vs_ctrl_m", "mean"),
            actual_pps=("points_scored", "mean"),
        )
        .round(4)
    )
    cov_dict = {f"{k[0]} | {k[1]}": v for k, v in summary_by_coverage.to_dict("index").items()}

    summary_by_role = (
        df_sc.groupby("shooter_screen_role")
        .agg(
            n_shots=("id", "count"),
            mean_xp=("xp", "mean"),
            mean_delta_xp=("delta_xp", "mean"),
            mean_delta_screen=("delta_xp_screen_creation", "mean"),
            mean_delta_read=("delta_xp_offensive_read", "mean"),
            actual_pps=("points_scored", "mean"),
        )
        .round(4)
        .to_dict("index")
    )

    # Sanity check: exact additivity delta_xp == delta_xp_screen_creation + delta_xp_offensive_read
    max_decomp_err = float(
        np.max(np.abs(df_sc["delta_xp"] - (df_sc["delta_xp_screen_creation"] + df_sc["delta_xp_offensive_read"])))
    )
    assert max_decomp_err < 1e-9, f"Decomposition additivity failed: max_err={max_decomp_err}"

    report = {
        "n_total_shots": int(len(df)),
        "n_screened_shots": int(len(df_sc)),
        "n_control_shots": int((~df["has_screen"]).sum()),
        "overall_mean_xp_screen": round(float(df_sc["xp"].mean()), 4),
        "overall_mean_xp_ctrl": round(float(df_sc["xp_control_matched"].mean()), 4),
        "overall_mean_delta_xp": round(float(df_sc["delta_xp"].mean()), 4),
        "overall_delta_xp_ci95": [round(float(np.quantile(boot_means, 0.025)), 4), round(float(np.quantile(boot_means, 0.975)), 4)],
        "overall_mean_delta_screen_creation": round(float(df_sc["delta_xp_screen_creation"].mean()), 4),
        "overall_mean_delta_offensive_read": round(float(df_sc["delta_xp_offensive_read"].mean()), 4),
        "decomp_max_additivity_err": max_decomp_err,
        "smd_before_matching": smd_before,
        "smd_after_matching": smd_after,
        "by_family": summary_by_family,
        "by_subtype": summary_by_subtype,
        "by_coverage": cov_dict,
        "by_role": summary_by_role,
    }

    df.to_parquet(PROCESSED_DIR / "micro" / "shots_causal_delta_xp.parquet", index=False)
    with open(MODELS_DIR / "causal_delta_xp_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print("[Module 4] Causal Delta xP Inference & Decomposition Report:")
    print(json.dumps(report, indent=2))
    return df, report


if __name__ == "__main__":
    run_causal_matching_and_decomposition()
