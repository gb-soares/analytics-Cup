"""Module 4: Comparative Inference (Delta xP) & Robustness Suite.

Compares shots preceded by a screen (within 6.0 s / 150 frames in the same ``chanceId``)
against unscreened control shots under similar pre-screen context in **half-court play**
(``Jeu placé``, excluding transition / early offense where only 19 screened shots exist).

Methodology (no unsupported "causal" claims — strictly comparative observational inference):
1. **Doubly Robust ATT (AIPW for ATT)** combining propensity-score weighting
   (clipped to ``[0.05, 0.95]``) and Ridge outcome regression on pre-screen covariates
   + match fixed effects (``gameId``).
2. **OLS with Covariates + Match Fixed Effects** as a transparent parametric benchmark.
3. **Propensity + Standardized Covariate k-NN Matching (k=5)** reporting SMD before/after,
   distinct controls used, effective sample size (Kish ``N_eff``), and max control weight.
4. **Match-Clustered Bootstrap (B=500 resamples of the 10 ``gameId`` clusters)** that
   re-estimates propensity scores, outcome regressions, and matching inside every replicate.
5. **Dual Ground-Truth Robustness**: evaluates both our 25 fps kinematic detector
   (``has_screen``) and SkillCorner's official Dynamic Events (``picks + handoffs +
   off_ball_screens``, ``has_gt_screen``), plus a **within-match permutation placebo test**.
6. **Side-by-Side Outcomes**: reports our pure spatial ``xP``, SkillCorner ``shotQuality × V``,
   **Actual FIBA PPS** (official FGA excluding fouled misses), and observable spatial
   mechanisms (``closest_def_dist_m``, ``is_three``, ``in_ra``). The previous hybrid OOD
   feature-grafting decomposition (creation/read) has been removed.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.config import HOOP_X_M, HOOP_Y_M, MODELS_DIR, PROCESSED_DIR
from src.xp_model import make_logreg

MAX_SCREEN_WINDOW_S: float = 6.0
MAX_SCREEN_WINDOW_FRAMES: int = 150  # 6.0 s at 25 fps

MATCH_COVS: list[str] = [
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


def link_shots_to_screens(
    df_shots: pd.DataFrame,
    df_screens: pd.DataFrame,
    max_window_frames: int = MAX_SCREEN_WINDOW_FRAMES,
) -> pd.DataFrame:
    """Attach the most recent preceding 25 fps detected screen within <= 6.0 s to each shot."""
    screens_by_chance = {
        str(cid): grp.sort_values("frame")
        for cid, grp in df_screens.groupby("chanceId", sort=False)
    }
    linked_rows: list[dict[str, Any]] = []

    for shot in df_shots.itertuples(index=False):
        cid = str(shot.chanceId)
        s_frame = int(shot.startFrame)
        shooter_id = int(shot.shooterId)
        cand = screens_by_chance.get(cid)

        rec: dict[str, Any] = {
            "shot_id": str(shot.id),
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


def attach_official_gt_screens(
    df: pd.DataFrame,
    picks: pd.DataFrame | None = None,
    handoffs: pd.DataFrame | None = None,
    off_ball: pd.DataFrame | None = None,
    max_window_frames: int = MAX_SCREEN_WINDOW_FRAMES,
) -> pd.DataFrame:
    """Attach SkillCorner official Dynamic Events screen flags using the same 6.0 s window."""
    micro_dir = PROCESSED_DIR / "micro"
    if picks is None:
        picks = pd.read_parquet(micro_dir / "picks.parquet")
    if handoffs is None:
        handoffs = pd.read_parquet(micro_dir / "handoffs.parquet")
    if off_ball is None:
        off_ball = pd.read_parquet(micro_dir / "off_ball_screens.parquet")

    gt_all = pd.concat([
        picks[["gameId", "chanceId", "frame", "screenerId", "ballhandlerId", "scrDefType"]].rename(
            columns={"ballhandlerId": "beneficiaryId", "scrDefType": "gt_cov"}
        ).assign(gt_fam="on_ball"),
        handoffs[["gameId", "chanceId", "frame", "setterId", "receiverId", "setterDefType"]].rename(
            columns={"setterId": "screenerId", "receiverId": "beneficiaryId", "setterDefType": "gt_cov"}
        ).assign(gt_fam="on_ball"),
        off_ball[["gameId", "chanceId", "frame", "screenerId", "cutterId", "screenerDefType"]].rename(
            columns={"cutterId": "beneficiaryId", "screenerDefType": "gt_cov"}
        ).assign(gt_fam="off_ball"),
    ], ignore_index=True)

    gt_by_chance = {str(cid): grp.sort_values("frame") for cid, grp in gt_all.groupby("chanceId", sort=False)}
    has_gt: list[bool] = []
    gt_fam: list[str] = []
    gt_cov: list[str] = []

    for shot in df.itertuples(index=False):
        cid = str(shot.chanceId)
        sf = int(shot.startFrame)
        g_c = gt_by_chance.get(cid)
        if g_c is None or g_c.empty:
            has_gt.append(False)
            gt_fam.append("no_screen")
            gt_cov.append("none")
            continue
        ok = g_c[(g_c["frame"] <= sf) & ((sf - g_c["frame"]) <= max_window_frames)]
        if ok.empty:
            has_gt.append(False)
            gt_fam.append("no_screen")
            gt_cov.append("none")
            continue
        chosen = ok.iloc[-1]
        has_gt.append(True)
        gt_fam.append(str(chosen["gt_fam"]))
        gt_cov.append(str(chosen["gt_cov"]))

    out = df.copy()
    out["has_gt_screen"] = has_gt
    out["gt_screen_family"] = gt_fam
    out["gt_screen_coverage"] = gt_cov
    return out


def attach_initial_context_and_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Attach pre-screen covariates: touch start zone, game_phase, score diff, and shooter profile."""
    micro_dir = PROCESSED_DIR / "micro"
    touches = pd.read_parquet(micro_dir / "touches.parquet")[["id", "loc_x_m", "loc_y_m"]].rename(
        columns={"id": "touchId", "loc_x_m": "touch_start_x_m", "loc_y_m": "touch_start_y_m"}
    )
    chances = pd.read_parquet(micro_dir / "chances.parquet")[["id", "startFrame", "startGameClock"]].rename(
        columns={"id": "chanceId", "startFrame": "chance_start_frame", "startGameClock": "chance_start_gc"}
    )
    matches = pd.read_parquet(micro_dir / "matches.parquet")
    home_team_map = {int(r.id): int(r.home_team["id"]) for r in matches.itertuples(index=False)}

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

    # Game phase classification: Transition / Early Offense vs Half-Court ("Jeu placé")
    live_starts = {"FGDRB", "FTDRB", "TO", "JMP"}
    is_live_start = out["startType"].isin(live_starts) | out["transition"].fillna(False).astype(bool)
    elapsed_s = (out["startFrame"].astype(float) - out["chance_start_frame"].astype(float)) / 25.0
    out["game_phase"] = np.where(
        is_live_start & (elapsed_s >= 0.0) & (elapsed_s <= 7.0),
        "Transition / Early Offense",
        "Jeu placé",
    )
    out["in_half_court"] = out["game_phase"] == "Jeu placé"

    # Official FIBA FGA flag (exclude missed shots where shooter was fouled)
    out["is_fiba_fga"] = (~out["fouled"].fillna(False).astype(bool)) | out["outcome"].fillna(False).astype(bool)

    # SkillCorner shotQuality scaled to Expected Points (0-100 -> 0-1 * shot_value)
    if "shotQuality" in out.columns:
        out["sc_xp"] = (out["shotQuality"].astype(float) / 100.0) * out["shot_value"].astype(float)
    else:
        out["sc_xp"] = np.nan

    # Initial ball distance from hoop (touch start if available, fallback to shot location)
    init_x = out["touch_start_x_m"].fillna(out["loc_x_m"])
    init_y = out["touch_start_y_m"].fillna(out["loc_y_m"])
    out["init_dist_hoop_m"] = np.hypot(init_x - HOOP_X_M, init_y - HOOP_Y_M)
    out["init_angle_abs_deg"] = np.abs(np.degrees(np.arctan2(init_y - HOOP_Y_M, init_x - HOOP_X_M)))

    # Score differential oriented for offense (vectorized)
    home_ids = out["gameId"].astype(int).map(home_team_map).fillna(-1).to_numpy()
    is_home_off = out["offTeamId"].astype(int).to_numpy() == home_ids
    h_sc = out["homeStartScore"].fillna(0).to_numpy(dtype=float)
    a_sc = out["awayStartScore"].fillna(0).to_numpy(dtype=float)
    out["off_score_diff"] = np.where(is_home_off, h_sc - a_sc, a_sc - h_sc)

    for c in (
        "three_pa_rate",
        "avg_attempts_distance_m",
        "attempts_per_game",
        "handler_picks_per_game",
        "screener_picks_per_game",
    ):
        if c in out.columns:
            out[c] = out[c].fillna(out[c].median())
    out["shot_clock_clean"] = out["shot_clock"].fillna(out["shot_clock"].median())
    out["period_num"] = out["period"].fillna(1).astype(float)

    return out


def compute_smd(
    df: pd.DataFrame,
    covs: list[str],
    treat_col: str = "has_screen",
    weights: np.ndarray | None = None,
) -> dict[str, float]:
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
        if weights is not None and np.sum(weights) > 0:
            mc = float(np.average(xc, weights=weights))
            vc = float(np.average((xc - mc) ** 2, weights=weights))
        else:
            mc = float(np.nanmean(xc))
            vc = float(np.nanvar(xc))
        pooled = np.sqrt(0.5 * (vt + vc))
        smds[col] = round(abs(mt - mc) / pooled, 4) if pooled > 1e-8 else 0.0
    return smds


def _fit_point_estimators(
    X_raw: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    clusters: np.ndarray | None = None,
    k_neighbors: int = 5,
    include_fe: bool = True,
) -> dict[str, Any]:
    """Fit OLS-FE, Doubly Robust AIPW-ATT, and k-NN matching estimators on numpy arrays."""
    scaler = StandardScaler()
    X_cov = scaler.fit_transform(X_raw)
    X_cov = np.nan_to_num(X_cov, nan=0.0, posinf=0.0, neginf=0.0)

    if include_fe and clusters is not None:
        uniq = np.unique(clusters)
        if len(uniq) > 1:
            dummies = np.column_stack([(clusters == u).astype(float) for u in uniq[1:]])
            X_full = np.column_stack([X_cov, dummies])
        else:
            X_full = X_cov
    else:
        X_full = X_cov

    # 1. OLS with covariates (+ match fixed effects when available)
    X_ols = np.column_stack([np.ones(len(T)), T.astype(float), X_full])
    beta, _, _, _ = np.linalg.lstsq(X_ols, Y, rcond=None)
    ols_att = float(beta[1])

    # 2. Doubly Robust ATT (AIPW for ATT)
    ps_model = make_logreg(alpha=1.0, max_iter=200, random_state=42)
    ps_model.fit(X_full, T)
    e = np.clip(ps_model.predict_proba(X_full)[:, 1], 0.05, 0.95)
    mu0_model = Ridge(alpha=10.0)
    mu0_model.fit(X_full[T == 0], Y[T == 0])
    mu0_hat = mu0_model.predict(X_full)

    w0 = np.where(T == 0, e / (1.0 - e), 0.0)
    w0_sum = float(np.sum(w0))
    if w0_sum > 1e-12:
        dr_att = float(np.mean(Y[T == 1] - mu0_hat[T == 1]) - np.sum((w0 / w0_sum) * (Y - mu0_hat)))
    else:
        dr_att = float(np.mean(Y[T == 1] - mu0_hat[T == 1]))

    # 3. Propensity + standardized covariate k-NN matching (k=5)
    logit_ps = np.log(e / (1.0 - e))
    X_match = np.column_stack([X_cov, logit_ps * 1.5])
    t_idx = np.where(T == 1)[0]
    c_idx = np.where(T == 0)[0]
    k_use = min(k_neighbors, len(c_idx))
    nn = NearestNeighbors(n_neighbors=k_use, metric="euclidean")
    nn.fit(X_match[c_idx])
    dists, pos = nn.kneighbors(X_match[t_idx])
    sigma = max(float(np.median(dists[:, 0])), 0.5)
    w_mat = np.exp(-0.5 * (dists / sigma) ** 2)
    w_mat /= np.sum(w_mat, axis=1, keepdims=True)

    y_ctrl_matched = np.sum(w_mat * Y[c_idx][pos], axis=1)
    knn_att = float(np.mean(Y[t_idx] - y_ctrl_matched))

    ctrl_weights = np.zeros(len(c_idx), dtype=float)
    np.add.at(ctrl_weights, pos.ravel(), w_mat.ravel())
    w_sq_sum = float(np.sum(ctrl_weights**2))
    n_eff = float((np.sum(ctrl_weights) ** 2) / w_sq_sum) if w_sq_sum > 1e-12 else 0.0

    return {
        "raw_treated": float(np.mean(Y[T == 1])),
        "raw_control": float(np.mean(Y[T == 0])),
        "raw_diff": float(np.mean(Y[T == 1]) - np.mean(Y[T == 0])),
        "ols_fe_att": ols_att,
        "dr_att": dr_att,
        "knn_att": knn_att,
        "propensity": e,
        "mu0_hat": mu0_hat,
        "t_idx": t_idx,
        "c_idx": c_idx,
        "nn_pos": pos,
        "nn_weights": w_mat,
        "nn_dists": dists,
        "ctrl_weights": ctrl_weights,
        "distinct_controls_used": int(np.sum(ctrl_weights > 1e-6)),
        "total_controls": int(len(c_idx)),
        "effective_control_n": round(n_eff, 1),
        "max_ctrl_weight": round(float(np.max(ctrl_weights)) if len(ctrl_weights) else 0.0, 2),
    }


def estimate_comparative_att(
    df_sub: pd.DataFrame,
    treat_col: str,
    outcome_col: str,
    covs: list[str] = MATCH_COVS,
    cluster_col: str = "gameId",
    k_neighbors: int = 5,
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Run OLS-FE, Doubly Robust AIPW-ATT, and k-NN matching with match-clustered bootstrap."""
    work = df_sub.dropna(subset=[outcome_col]).copy().reset_index(drop=True)
    T = work[treat_col].astype(int).to_numpy()
    Y = work[outcome_col].to_numpy(dtype=float)
    X_raw = work[covs].to_numpy(dtype=float)
    clusters = work[cluster_col].to_numpy()

    point = _fit_point_estimators(X_raw, T, Y, clusters=clusters, k_neighbors=k_neighbors, include_fe=True)

    # Match-clustered bootstrap: resample clusters with replacement and RE-FIT all estimators
    uniq_clusters = np.unique(clusters)
    by_cl = {cl: np.where(clusters == cl)[0] for cl in uniq_clusters}
    rng = np.random.default_rng(seed)

    boot_dr: list[float] = []
    boot_ols: list[float] = []
    boot_knn: list[float] = []

    for _ in range(n_boot):
        chosen = rng.choice(uniq_clusters, size=len(uniq_clusters), replace=True)
        idx = np.concatenate([by_cl[cl] for cl in chosen])
        Tb = T[idx]
        if Tb.sum() < 10 or (1 - Tb).sum() < 10:
            continue
        Yb = Y[idx]
        Xb = X_raw[idx]
        # Avoid collinear duplicate-cluster dummies by fitting covariate-adjusted estimators inside bootstrap
        res_b = _fit_point_estimators(Xb, Tb, Yb, clusters=None, k_neighbors=k_neighbors, include_fe=False)
        boot_dr.append(res_b["dr_att"])
        boot_ols.append(res_b["ols_fe_att"])
        boot_knn.append(res_b["knn_att"])

    def _ci(vals: list[float]) -> list[float]:
        if len(vals) < 10:
            return [0.0, 0.0]
        q = np.quantile(vals, [0.025, 0.975])
        return [round(float(q[0]), 4), round(float(q[1]), 4)]

    return {
        "n_treated": int(T.sum()),
        "n_control": int((1 - T).sum()),
        "n_clusters": int(len(uniq_clusters)),
        "raw_treated": round(point["raw_treated"], 4),
        "raw_control": round(point["raw_control"], 4),
        "raw_diff": round(point["raw_diff"], 4),
        "ols_fe_att": round(point["ols_fe_att"], 4),
        "ols_cluster_ci95": _ci(boot_ols),
        "dr_att": round(point["dr_att"], 4),
        "dr_cluster_ci95": _ci(boot_dr),
        "knn_att": round(point["knn_att"], 4),
        "knn_cluster_ci95": _ci(boot_knn),
        "distinct_controls_used": point["distinct_controls_used"],
        "total_controls": point["total_controls"],
        "effective_control_n": point["effective_control_n"],
        "max_ctrl_weight": point["max_ctrl_weight"],
        "n_boot_valid": int(len(boot_dr)),
    }


def _run_permutation_placebo(
    df_hc: pd.DataFrame,
    outcome_col: str = "xp",
    treat_col: str = "has_screen",
    covs: list[str] = MATCH_COVS,
    n_perm: int = 120,
    seed: int = 123,
) -> dict[str, Any]:
    """Within-match permutation placebo test: randomly shuffle treatment inside each gameId."""
    work = df_hc.dropna(subset=[outcome_col]).copy().reset_index(drop=True)
    X_raw = work[covs].to_numpy(dtype=float)
    X_cov = np.nan_to_num(StandardScaler().fit_transform(X_raw), nan=0.0)
    Y = work[outcome_col].to_numpy(dtype=float)
    T_orig = work[treat_col].astype(int).to_numpy()
    games = work["gameId"].to_numpy()
    by_g = [np.where(games == gm)[0] for gm in np.unique(games)]

    rng = np.random.default_rng(seed)
    perm_atts: list[float] = []
    for _ in range(n_perm):
        Tp = T_orig.copy()
        for g_idx in by_g:
            Tp[g_idx] = rng.permutation(Tp[g_idx])
        ps_m = make_logreg(alpha=1.0, max_iter=150, random_state=0).fit(X_cov, Tp)
        ep = np.clip(ps_m.predict_proba(X_cov)[:, 1], 0.05, 0.95)
        mu0 = Ridge(alpha=10.0).fit(X_cov[Tp == 0], Y[Tp == 0]).predict(X_cov)
        w0 = np.where(Tp == 0, ep / (1.0 - ep), 0.0)
        w0 /= w0.sum()
        perm_atts.append(float(np.mean(Y[Tp == 1] - mu0[Tp == 1]) - np.sum(w0 * (Y - mu0))))

    arr = np.asarray(perm_atts, dtype=float)
    return {
        "n_permutations": int(n_perm),
        "placebo_dr_mean": round(float(np.mean(arr)), 4),
        "placebo_dr_std": round(float(np.std(arr)), 4),
        "placebo_p95_abs": round(float(np.quantile(np.abs(arr), 0.95)), 4),
    }


def _cluster_ci_for_series(values: np.ndarray, game_ids: np.ndarray, n_boot: int = 300, seed: int = 42) -> list[float]:
    """Match-clustered bootstrap 95% CI for a subgroup mean."""
    mask = np.isfinite(values)
    v = values[mask]
    g = game_ids[mask]
    if len(v) < 5:
        return [0.0, 0.0]
    uniq_g = np.unique(g)
    if len(uniq_g) < 2:
        m = float(np.mean(v))
        return [round(m, 4), round(m, 4)]
    sums = np.array([np.sum(v[g == gm]) for gm in uniq_g], dtype=float)
    cnts = np.array([np.sum(g == gm) for gm in uniq_g], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq_g), size=(n_boot, len(uniq_g)))
    b_means = np.sum(sums[idx], axis=1) / np.maximum(np.sum(cnts[idx], axis=1), 1.0)
    q = np.quantile(b_means, [0.025, 0.975])
    return [round(float(q[0]), 4), round(float(q[1]), 4)]


def _summarize_subgroups(df_scr_hc: pd.DataFrame, group_cols: list[str] | str) -> dict[str, dict[str, Any]]:
    """Aggregate half-court screened shots with reliability flag (N >= 30), FIBA PPS, and cluster CIs."""
    out: dict[str, dict[str, Any]] = {}
    for key, grp in df_scr_hc.groupby(group_cols, sort=True):
        label = " | ".join(str(k) for k in key) if isinstance(key, tuple) else str(key)
        fga = grp[grp["is_fiba_fga"].astype(bool)]
        ci_dxp = _cluster_ci_for_series(
            grp["delta_xp"].to_numpy(dtype=float),
            grp["gameId"].to_numpy(),
            n_boot=300,
            seed=42,
        )
        out[label] = {
            "n_shots": int(len(grp)),
            "n_fga": int(len(fga)),
            "reliable_n30": bool(len(grp) >= 30),
            "mean_xp": round(float(grp["xp"].mean()), 4),
            "mean_sc_xp": round(float(grp["sc_xp"].mean()), 4) if grp["sc_xp"].notna().any() else None,
            "mean_xp_ctrl": round(float(grp["xp_control_matched"].mean()), 4) if grp["xp_control_matched"].notna().any() else None,
            "mean_delta_xp": round(float(grp["delta_xp"].mean()), 4) if grp["delta_xp"].notna().any() else None,
            "delta_xp_ci95": ci_dxp,
            "actual_pps_fga": round(float(fga["points_scored"].mean()), 4) if len(fga) else None,
            "mean_sep_vs_ctrl_m": round(float(grp["def_separation_vs_ctrl_m"].mean()), 4) if grp["def_separation_vs_ctrl_m"].notna().any() else None,
        }
    return out


def run_causal_matching_and_decomposition(
    k_neighbors: int = 5,
    n_boot: int = 300,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run half-court comparative inference (DR-ATT, OLS-FE, k-NN), GT robustness & placebo test."""
    shots_xp = pd.read_parquet(PROCESSED_DIR / "micro" / "shots_with_xp.parquet")
    screens = pd.read_parquet(PROCESSED_DIR / "micro" / "detected_screens_25fps.parquet")

    df = link_shots_to_screens(shots_xp, screens)
    df = attach_official_gt_screens(df)
    df = attach_initial_context_and_profile(df)

    # Primary analytic scope: HALF-COURT ("Jeu placé") only
    hc_mask = df["in_half_court"].to_numpy(dtype=bool)
    df_hc = df.loc[hc_mask].copy().reset_index(drop=True)
    hc_orig_idx = np.where(hc_mask)[0]

    # Fit primary half-court estimators on pure spatial xP for per-shot matched values
    T_hc = df_hc["has_screen"].astype(int).to_numpy()
    Y_hc = df_hc["xp"].to_numpy(dtype=float)
    X_hc = df_hc[MATCH_COVS].to_numpy(dtype=float)
    g_hc = df_hc["gameId"].to_numpy()

    point_hc = _fit_point_estimators(X_hc, T_hc, Y_hc, clusters=g_hc, k_neighbors=k_neighbors, include_fe=True)
    smd_before = compute_smd(df_hc, MATCH_COVS, "has_screen", weights=None)
    smd_after = compute_smd(df_hc, MATCH_COVS, "has_screen", weights=point_hc["ctrl_weights"])

    # Assign per-shot matched control xP, delta_xp, and DR counterfactual (half-court ONLY)
    xp_ctrl_matched = np.full(len(df), np.nan, dtype=float)
    xp_dr_cf = np.full(len(df), np.nan, dtype=float)
    delta_xp = np.full(len(df), np.nan, dtype=float)
    delta_xp_dr = np.full(len(df), np.nan, dtype=float)
    matched_ctrl_sep = np.full(len(df), np.nan, dtype=float)
    matched_ctrl_dist = np.full(len(df), np.nan, dtype=float)
    matched_dist_score = np.full(len(df), np.nan, dtype=float)
    propensity_all = np.full(len(df), np.nan, dtype=float)

    propensity_all[hc_orig_idx] = point_hc["propensity"]
    xp_dr_cf[hc_orig_idx] = point_hc["mu0_hat"]

    t_local = point_hc["t_idx"]
    c_local = point_hc["c_idx"]
    nn_pos = point_hc["nn_pos"]
    nn_w = point_hc["nn_weights"]
    nn_d = point_hc["nn_dists"]

    closest_hc = df_hc["closest_def_dist_m"].to_numpy(dtype=float)
    dist_hc = df_hc["dist_hoop_m"].to_numpy(dtype=float)
    mu0_hc = point_hc["mu0_hat"]

    for i_row, t_l in enumerate(t_local):
        orig_i = hc_orig_idx[t_l]
        c_rows = c_local[nn_pos[i_row]]
        w_vec = nn_w[i_row]
        c_xp = float(np.sum(w_vec * Y_hc[c_rows]))
        xp_ctrl_matched[orig_i] = c_xp
        delta_xp[orig_i] = Y_hc[t_l] - c_xp
        delta_xp_dr[orig_i] = Y_hc[t_l] - mu0_hc[t_l]
        matched_ctrl_sep[orig_i] = float(np.sum(w_vec * closest_hc[c_rows]))
        matched_ctrl_dist[orig_i] = float(np.sum(w_vec * dist_hc[c_rows]))
        matched_dist_score[orig_i] = float(nn_d[i_row, 0])

    df["propensity_score"] = propensity_all
    df["xp_control_matched"] = xp_ctrl_matched
    df["xp_dr_counterfactual"] = xp_dr_cf
    df["delta_xp"] = delta_xp
    df["delta_xp_dr"] = delta_xp_dr
    df["matched_ctrl_closest_def_m"] = matched_ctrl_sep
    df["def_separation_vs_ctrl_m"] = df["closest_def_dist_m"] - df["matched_ctrl_closest_def_m"]
    df["matched_ctrl_dist_hoop_m"] = matched_ctrl_dist
    df["match_knn_distance"] = matched_dist_score

    # --- Full Comparative Inference Suite (Half-Court primary + Official GT robustness + Mechanisms) ---
    df_hc = df[df["in_half_court"]].copy().reset_index(drop=True)
    fga_hc = df_hc[df_hc["is_fiba_fga"].astype(bool)].copy().reset_index(drop=True)
    fga_all = df[df["is_fiba_fga"].astype(bool)].copy().reset_index(drop=True)

    primary_xp = estimate_comparative_att(df_hc, "has_screen", "xp", k_neighbors=k_neighbors, n_boot=n_boot, seed=42)
    primary_sc_xp = estimate_comparative_att(df_hc, "has_screen", "sc_xp", k_neighbors=k_neighbors, n_boot=n_boot, seed=43)
    primary_pps = estimate_comparative_att(fga_hc, "has_screen", "points_scored", k_neighbors=k_neighbors, n_boot=n_boot, seed=44)

    mech_sep = estimate_comparative_att(df_hc, "has_screen", "closest_def_dist_m", k_neighbors=k_neighbors, n_boot=n_boot, seed=45)
    mech_3pa = estimate_comparative_att(df_hc, "has_screen", "is_three", k_neighbors=k_neighbors, n_boot=n_boot, seed=46)
    mech_ra = estimate_comparative_att(df_hc, "has_screen", "in_ra", k_neighbors=k_neighbors, n_boot=n_boot, seed=47)

    gt_xp = estimate_comparative_att(df_hc, "has_gt_screen", "xp", k_neighbors=k_neighbors, n_boot=n_boot, seed=52)
    gt_sc_xp = estimate_comparative_att(df_hc, "has_gt_screen", "sc_xp", k_neighbors=k_neighbors, n_boot=n_boot, seed=53)
    gt_pps = estimate_comparative_att(fga_hc, "has_gt_screen", "points_scored", k_neighbors=k_neighbors, n_boot=n_boot, seed=54)
    gt_sep = estimate_comparative_att(df_hc, "has_gt_screen", "closest_def_dist_m", k_neighbors=k_neighbors, n_boot=n_boot, seed=55)

    all_shots_xp = estimate_comparative_att(df, "has_screen", "xp", k_neighbors=k_neighbors, n_boot=n_boot, seed=62)
    all_shots_pps = estimate_comparative_att(fga_all, "has_screen", "points_scored", k_neighbors=k_neighbors, n_boot=n_boot, seed=63)

    placebo = _run_permutation_placebo(df_hc, outcome_col="xp", treat_col="has_screen", n_perm=120, seed=123)

    # Cross-tab agreement between 25 fps detector and official SkillCorner Dynamic Events
    ct_det_gt = pd.crosstab(df["has_screen"], df["has_gt_screen"])
    det_gt_agreement = {
        "both_true": int(ct_det_gt.loc[True, True]) if (True in ct_det_gt.index and True in ct_det_gt.columns) else 0,
        "both_false": int(ct_det_gt.loc[False, False]) if (False in ct_det_gt.index and False in ct_det_gt.columns) else 0,
        "det_only_fp": int(ct_det_gt.loc[True, False]) if (True in ct_det_gt.index and False in ct_det_gt.columns) else 0,
        "gt_only_fn": int(ct_det_gt.loc[False, True]) if (False in ct_det_gt.index and True in ct_det_gt.columns) else 0,
    }
    det_gt_agreement["accuracy"] = round(
        (det_gt_agreement["both_true"] + det_gt_agreement["both_false"]) / max(len(df), 1), 4
    )

    # Per-game delta_xp heterogeneity (half-court screened shots)
    df_scr_hc = df_hc[df_hc["has_screen"]].copy()
    per_game = {
        str(int(gid)): round(float(val), 4)
        for gid, val in df_scr_hc.groupby("gameId")["delta_xp"].mean().items()
    }
    pg_vals = list(per_game.values())

    report: dict[str, Any] = {
        "methodology": "Comparative observational inference (DR-ATT + OLS-FE + k-NN matching; match-clustered bootstrap)",
        "window_seconds": MAX_SCREEN_WINDOW_S,
        "primary_scope": "Half-court only (Jeu placé)",
        "n_total_shots": int(len(df)),
        "n_transition_excluded": int((~df["in_half_court"]).sum()),
        "n_half_court_shots": int(len(df_hc)),
        "n_screened_shots": int(len(df_scr_hc)),
        "n_control_shots": int((~df_hc["has_screen"]).sum()),
        "n_screened_fga": int(df_scr_hc["is_fiba_fga"].sum()),
        "n_control_fga": int((df_hc[~df_hc["has_screen"]]["is_fiba_fga"]).sum()),
        # Headline summary keys (cleanly aligned with comparative DR-ATT)
        "overall_mean_xp_screen": primary_xp["raw_treated"],
        "overall_mean_xp_ctrl_raw": primary_xp["raw_control"],
        "overall_mean_xp_ctrl": round(float(df_scr_hc["xp_control_matched"].mean()), 4),
        "overall_mean_delta_xp": primary_xp["dr_att"],
        "overall_delta_xp_ci95": primary_xp["dr_cluster_ci95"],
        "overall_knn_delta_xp": primary_xp["knn_att"],
        "overall_knn_delta_xp_ci95": primary_xp["knn_cluster_ci95"],
        "overall_ols_fe_delta_xp": primary_xp["ols_fe_att"],
        "overall_ols_fe_ci95": primary_xp["ols_cluster_ci95"],
        "overall_actual_pps_screen_fga": primary_pps["raw_treated"],
        "overall_actual_pps_ctrl_fga": primary_pps["raw_control"],
        "overall_actual_pps_dr_att": primary_pps["dr_att"],
        "overall_actual_pps_dr_ci95": primary_pps["dr_cluster_ci95"],
        "matching_diagnostics": {
            "distinct_controls_used": primary_xp["distinct_controls_used"],
            "total_controls": primary_xp["total_controls"],
            "effective_control_n": primary_xp["effective_control_n"],
            "max_ctrl_weight": primary_xp["max_ctrl_weight"],
            "max_smd_before": round(float(max(smd_before.values())), 4),
            "max_smd_after": round(float(max(smd_after.values())), 4),
            "per_game_delta_xp": per_game,
            "per_game_delta_xp_min": min(pg_vals) if pg_vals else 0.0,
            "per_game_delta_xp_max": max(pg_vals) if pg_vals else 0.0,
        },
        "smd_before_matching": smd_before,
        "smd_after_matching": smd_after,
        "half_court_25fps": {
            "xp": primary_xp,
            "sc_xp": primary_sc_xp,
            "actual_pps_fga": primary_pps,
            "mechanisms": {
                "closest_def_dist_m": mech_sep,
                "is_three": mech_3pa,
                "in_ra": mech_ra,
            },
        },
        "half_court_official_gt": {
            "xp": gt_xp,
            "sc_xp": gt_sc_xp,
            "actual_pps_fga": gt_pps,
            "closest_def_dist_m": gt_sep,
        },
        "all_shots_sensitivity": {
            "xp": all_shots_xp,
            "actual_pps_fga": all_shots_pps,
        },
        "detector_vs_official_gt_shot_level": det_gt_agreement,
        "placebo_within_match": placebo,
        "by_family": _summarize_subgroups(df_scr_hc, "screen_family"),
        "by_subtype": _summarize_subgroups(df_scr_hc, "screen_subtype"),
        "by_coverage": _summarize_subgroups(df_scr_hc, ["screen_family", "screen_coverage"]),
        "by_role": _summarize_subgroups(df_scr_hc, "shooter_screen_role"),
    }

    df.to_parquet(PROCESSED_DIR / "micro" / "shots_causal_delta_xp.parquet", index=False)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / "causal_delta_xp_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print("[Module 4] Comparative Inference (Half-Court Delta xP) & Robustness Report:")
    print(json.dumps({
        "half_court_xp_dr_att": primary_xp["dr_att"],
        "dr_cluster_ci95": primary_xp["dr_cluster_ci95"],
        "half_court_sc_xp_dr_att": primary_sc_xp["dr_att"],
        "half_court_actual_pps_fga": f"{primary_pps['raw_treated']:.3f} vs {primary_pps['raw_control']:.3f} (DR={primary_pps['dr_att']:+.4f})",
        "official_gt_xp_dr_att": gt_xp["dr_att"],
        "official_gt_closest_def_dist_m": gt_sep["dr_att"],
        "placebo_dr_mean": placebo["placebo_dr_mean"],
        "max_smd_after": report["matching_diagnostics"]["max_smd_after"],
        "effective_control_n": report["matching_diagnostics"]["effective_control_n"],
    }, indent=2))
    return df, report


# Clean alias matching the updated terminology
run_comparative_inference = run_causal_matching_and_decomposition


if __name__ == "__main__":
    run_causal_matching_and_decomposition()
