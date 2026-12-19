"""Module 6: Delayed Advantage & Post-Screen Pass-Chain Attribution (10 games @ 25 fps).

Reconstructs chronological pass chains between a preceding screen (``detected_screens_25fps``)
and a shot (``shots_causal_delta_xp``) within the same ``chanceId`` and the **exact same
6.0 s (150-frame) window** as Module 4, using ``passes`` and ``touches`` (strictly avoiding
``passes.toReceiverId``, which holds the intercepting defender per KNOWN_ISSUES.md).

Methodological note: stratifying by post-screen pass count conditions on a post-treatment
variable. Reported profiles are descriptive conditional shot-quality summaries, not causal
pass effects.

Also computes FIBA-compliant FGA flags (excluding missed shots with ``fouled == True``) and
links ``free_throws`` points directly by ``shotId`` / ``foulId`` (never ``chances.ptsScored``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FPS, PROCESSED_DIR

MAX_SCREEN_WINDOW_S: float = 6.0
MAX_SCREEN_WINDOW_FRAMES: int = int(round(MAX_SCREEN_WINDOW_S * FPS))  # 150 frames

# Canonical English category labels used across pipeline, UI & tests
CAT_DIRECT = "Direct (0 passes)"
CAT_TWO_MAN_1P = "Two-Man Action (1 pass: Handler <-> Screener)"
CAT_DELAYED_1 = "Short Delayed (1 pass to 3rd player)"
CAT_DELAYED_2 = "Extended Delayed (2 passes / Swing)"
CAT_OTHER = "3+ passes / Outside window"
CAT_NO_SCREEN = "No preceding screen"

CORE_DELAY_CATS: list[str] = [CAT_DIRECT, CAT_TWO_MAN_1P, CAT_DELAYED_1, CAT_DELAYED_2]


def compute_wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, float(center - half)), 4), round(min(1.0, float(center + half)), 4))


def _cluster_ci_mean(values: np.ndarray, game_ids: np.ndarray, n_boot: int = 300, seed: int = 42) -> tuple[float, float]:
    """Match-clustered bootstrap 95% CI for a mean across games."""
    mask = np.isfinite(values)
    v = values[mask]
    g = game_ids[mask]
    if len(v) < 5:
        return (0.0, 0.0)
    uniq_g = np.unique(g)
    if len(uniq_g) < 2:
        m = float(np.mean(v))
        return (round(m, 4), round(m, 4))
    sums = np.array([np.sum(v[g == gm]) for gm in uniq_g], dtype=float)
    cnts = np.array([np.sum(g == gm) for gm in uniq_g], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq_g), size=(n_boot, len(uniq_g)))
    b_means = np.sum(sums[idx], axis=1) / np.maximum(np.sum(cnts[idx], axis=1), 1.0)
    q = np.quantile(b_means, [0.025, 0.975])
    return (round(float(q[0]), 4), round(float(q[1]), 4))


def _attach_fiba_pps_and_ft(
    df_shots: pd.DataFrame,
    df_ft: pd.DataFrame,
) -> pd.DataFrame:
    """Attach FIBA FGA indicator and linked free-throw points without using chances.ptsScored."""
    out = df_shots.copy()
    outcome_bool = out["outcome"].fillna(False).astype(bool)
    fouled_bool = out["fouled"].fillna(False).astype(bool)
    out["is_fiba_fga"] = (~fouled_bool) | outcome_bool

    ft_clean = df_ft.copy()
    ft_clean["ft_pts"] = ft_clean["outcome"].fillna(False).astype(float)

    ft_by_shot = (
        ft_clean[ft_clean["shotId"].notna()]
        .groupby("shotId", as_index=True)["ft_pts"]
        .sum()
        .to_dict()
    )
    ft_by_foul = (
        ft_clean[ft_clean["foulId"].notna()]
        .groupby("foulId", as_index=True)["ft_pts"]
        .sum()
        .to_dict()
    )

    foul_col = out["foulId"] if "foulId" in out.columns else pd.Series(pd.NA, index=out.index)
    ft_pts_list: list[float] = []
    for sid, fid in zip(out["id"].tolist(), foul_col.tolist()):
        if sid in ft_by_shot:
            ft_pts_list.append(float(ft_by_shot[sid]))
        elif pd.notna(fid) and fid in ft_by_foul:
            ft_pts_list.append(float(ft_by_foul[fid]))
        else:
            ft_pts_list.append(0.0)

    out["ft_points_linked"] = ft_pts_list
    out["points_field"] = out["points_scored"].fillna(0.0).astype(float)
    out["points_with_ft"] = out["points_field"] + out["ft_points_linked"]
    return out


def _reconstruct_passes_in_window(
    passes_c: pd.DataFrame | None,
    touches_c: pd.DataFrame | None,
    screen_frame: int,
    shot_frame: int,
) -> tuple[int, list[int]]:
    """Reconstruct valid passes between screen_frame and shot_frame using passes + touches.

    Never reads ``passes.toReceiverId``. Uses complete passes (``complete == True``,
    ``passerId != receiverId``), falling back to distinct-player consecutive ``touches``.
    """
    player_chain: list[int] = []
    if passes_c is not None and not passes_c.empty:
        p_win = passes_c[
            (passes_c["startFrame"] >= screen_frame - 2)
            & (passes_c["startFrame"] <= shot_frame)
            & (passes_c["complete"] == True)  # noqa: E712
            & (passes_c["passerId"].notna())
            & (passes_c["receiverId"].notna())
            & (passes_c["passerId"] != passes_c["receiverId"])
        ].sort_values("startFrame")

        if not p_win.empty:
            passers = p_win["passerId"].astype(int).tolist()
            receivers = p_win["receiverId"].astype(int).tolist()
            player_chain = [passers[0]] + receivers
            return len(passers), player_chain

    if touches_c is not None and not touches_c.empty:
        t_win = touches_c[
            (touches_c["startFrame"] >= screen_frame - 2)
            & (touches_c["startFrame"] <= shot_frame)
            & (touches_c["playerId"].notna())
        ].sort_values("startFrame")
        dedup: list[int] = []
        for pid in t_win["playerId"].astype(int).tolist():
            if not dedup or dedup[-1] != pid:
                dedup.append(pid)
        if len(dedup) >= 2:
            return len(dedup) - 1, dedup

    return 0, player_chain


def build_delayed_advantage_dataset(
    df_shots: pd.DataFrame | None = None,
    df_screens: pd.DataFrame | None = None,
    df_passes: pd.DataFrame | None = None,
    df_touches: pd.DataFrame | None = None,
    df_ft: pd.DataFrame | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """Classify every shot by post-screen pass chain depth (0, 1, or 2 passes) within 6.0 s."""
    micro = PROCESSED_DIR / "micro"
    if df_shots is None:
        df_shots = pd.read_parquet(micro / "shots_causal_delta_xp.parquet")
    if df_screens is None:
        df_screens = pd.read_parquet(micro / "detected_screens_25fps.parquet")
    if df_passes is None:
        df_passes = pd.read_parquet(micro / "passes.parquet")
    if df_touches is None:
        df_touches = pd.read_parquet(micro / "touches.parquet")
    if df_ft is None:
        df_ft = pd.read_parquet(micro / "free_throws.parquet")

    df = _attach_fiba_pps_and_ft(df_shots, df_ft)
    if "sc_xp" not in df.columns and "shotQuality" in df.columns:
        df["sc_xp"] = (df["shotQuality"].astype(float) / 100.0) * df["shot_value"].astype(float)

    screens_by_c = {str(cid): grp.sort_values("frame") for cid, grp in df_screens.groupby("chanceId", sort=False)}
    passes_by_c = {str(cid): grp.sort_values("startFrame") for cid, grp in df_passes.groupby("chanceId", sort=False)}
    touches_by_c = {str(cid): grp.sort_values("startFrame") for cid, grp in df_touches.groupby("chanceId", sort=False)}

    n_passes_col: list[int] = []
    delay_cat_col: list[str] = []
    dt_screen_col: list[float] = []
    chain_str_col: list[str] = []
    is_3rd_player_col: list[bool] = []

    for shot in df.itertuples(index=False):
        cid = str(shot.chanceId)
        sf = int(shot.startFrame)
        shooter_id = int(shot.shooterId)

        sc_c = screens_by_c.get(cid)
        if sc_c is None or sc_c.empty:
            n_passes_col.append(0)
            delay_cat_col.append(CAT_NO_SCREEN)
            dt_screen_col.append(np.nan)
            chain_str_col.append("")
            is_3rd_player_col.append(False)
            continue

        # Unified 6.0 s (150 frames) window matching Module 4 exactly
        prior = sc_c[(sc_c["frame"] <= sf) & ((sf - sc_c["frame"]) <= MAX_SCREEN_WINDOW_FRAMES)]
        if prior.empty:
            n_passes_col.append(0)
            delay_cat_col.append(CAT_NO_SCREEN)
            dt_screen_col.append(np.nan)
            chain_str_col.append("")
            is_3rd_player_col.append(False)
            continue

        direct_hits = prior[(prior["beneficiaryId"] == shooter_id) | (prior["screenerId"] == shooter_id)]
        chosen = direct_hits.iloc[-1] if not direct_hits.empty else prior.iloc[-1]

        sc_frame = int(chosen["frame"])
        dt_s = float((sf - sc_frame) / FPS)
        ben_id = int(chosen["beneficiaryId"])
        scr_id = int(chosen["screenerId"])
        is_direct_actor = shooter_id in (ben_id, scr_id)

        n_p, chain = _reconstruct_passes_in_window(
            passes_by_c.get(cid),
            touches_by_c.get(cid),
            sc_frame,
            sf,
        )

        if is_direct_actor and n_p == 0 and dt_s <= 4.0:
            cat = CAT_DIRECT
        elif (not is_direct_actor) and n_p == 1 and dt_s <= 5.0:
            cat = CAT_DELAYED_1
        elif is_direct_actor and n_p == 1 and dt_s <= 5.0:
            cat = CAT_TWO_MAN_1P
        elif n_p == 2 and dt_s <= MAX_SCREEN_WINDOW_S:
            cat = CAT_DELAYED_2
        else:
            cat = CAT_OTHER

        n_passes_col.append(n_p)
        delay_cat_col.append(cat)
        dt_screen_col.append(dt_s)
        chain_str_col.append("->".join(str(p) for p in chain))
        is_3rd_player_col.append(not is_direct_actor)

    df["n_passes_post_screen"] = n_passes_col
    df["delay_category"] = delay_cat_col
    df["dt_post_screen_s"] = dt_screen_col
    df["pass_chain_ids"] = chain_str_col
    df["is_third_player_shot"] = is_3rd_player_col

    if save:
        out_path = micro / "shots_delayed_advantage.parquet"
        df.to_parquet(out_path, index=False)

    return df


def compute_delay_profile_summary(
    df_delayed: pd.DataFrame,
    categories: list[str] | None = None,
    half_court_only: bool = True,
) -> pd.DataFrame:
    """Summarize N, Spatial xP, SkillCorner SQ×V, Actual FIBA PPS, ΔxP (cluster CI), and Corner 3 stats."""
    cats = categories if categories is not None else CORE_DELAY_CATS
    base = df_delayed.copy()
    if half_court_only and "in_half_court" in base.columns:
        base = base[base["in_half_court"].astype(bool)]

    rows: list[dict] = []
    for cat in cats:
        sub = base[base["delay_category"] == cat]
        n = int(len(sub))
        if n == 0:
            rows.append({
                "Category": cat,
                "N": 0,
                "N_FGA": 0,
                "Spatial xP": np.nan,
                "SkillCorner SQ×V": np.nan,
                "Actual PPS (FIBA FGA)": np.nan,
                "ΔxP (vs matched ctrl)": np.nan,
                "ΔxP CI95 Lo": np.nan,
                "ΔxP CI95 Hi": np.nan,
                "3PA Share (%)": 0.0,
                "Corner 3 Share (%)": 0.0,
                "Corner 3 FG": "0/0",
                "Corner 3 FG%": np.nan,
                "Corner 3 CI95": "—",
                "Avg Time Post-Screen (s)": np.nan,
            })
            continue

        fga = sub[sub["is_fiba_fga"].astype(bool)]
        n_fga = int(len(fga))
        c3_fga = fga[fga["is_corner_3"].astype(bool)]
        c3_att = int(len(c3_fga))
        c3_made = int(c3_fga["outcome"].fillna(False).astype(bool).sum())
        c3_ci = compute_wilson_ci(c3_made, c3_att) if c3_att > 0 else (0.0, 0.0)

        dxp_vals = sub["delta_xp"].to_numpy(dtype=float) if "delta_xp" in sub.columns else np.array([])
        g_ids = sub["gameId"].to_numpy()
        has_dxp = np.isfinite(dxp_vals).any()
        dxp_mean = float(np.nanmean(dxp_vals)) if has_dxp else np.nan
        ci_lo, ci_hi = _cluster_ci_mean(dxp_vals, g_ids) if has_dxp else (np.nan, np.nan)

        sc_xp_mean = (
            float(sub["sc_xp"].mean())
            if ("sc_xp" in sub.columns and sub["sc_xp"].notna().any())
            else np.nan
        )

        rows.append({
            "Category": cat,
            "N": n,
            "N_FGA": n_fga,
            "Spatial xP": round(float(sub["xp"].mean()), 3),
            "SkillCorner SQ×V": round(sc_xp_mean, 3) if np.isfinite(sc_xp_mean) else np.nan,
            "Actual PPS (FIBA FGA)": round(float(fga["points_field"].mean()), 3) if n_fga > 0 else np.nan,
            "ΔxP (vs matched ctrl)": round(dxp_mean, 4) if np.isfinite(dxp_mean) else np.nan,
            "ΔxP CI95 Lo": round(ci_lo, 4) if np.isfinite(ci_lo) else np.nan,
            "ΔxP CI95 Hi": round(ci_hi, 4) if np.isfinite(ci_hi) else np.nan,
            "3PA Share (%)": round(float(sub["is_three"].mean() * 100.0), 1),
            "Corner 3 Share (%)": round(float(sub["is_corner_3"].mean() * 100.0), 1),
            "Corner 3 FG": f"{c3_made}/{c3_att}",
            "Corner 3 FG%": round(c3_made / c3_att * 100.0, 1) if c3_att > 0 else np.nan,
            "Corner 3 CI95": f"[{c3_ci[0]*100:.1f}%, {c3_ci[1]*100:.1f}%]" if c3_att > 0 else "—",
            "Avg Time Post-Screen (s)": round(float(sub["dt_post_screen_s"].mean()), 2) if sub["dt_post_screen_s"].notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out_df = build_delayed_advantage_dataset(save=True)
    print("Saved shots_delayed_advantage.parquet:", len(out_df))
    print(out_df["delay_category"].value_counts().to_string())
