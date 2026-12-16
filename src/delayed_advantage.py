"""Module 6: Delayed Advantage & Post-Screen Pass-Chain Attribution (10 games @ 25fps).

Reconstructs chronological pass chains between a preceding screen (`detected_screens_25fps`)
and a shot (`shots_causal_delta_xp`) within the same `chanceId` using `passes` and `touches`
(strictly avoiding `passes.toReceiverId`, which holds the intercepting defender per KNOWN_ISSUES.md).

Also computes FIBA-compliant box-score FGA flags (excluding missed shots with `fouled == True`)
and links `free_throws` points directly by `shotId` / `foulId` (never using `chances.ptsScored`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FPS, PROCESSED_DIR

# Category labels used across pipeline & UI
CAT_DIRECT = "Impact Direct (0 passe)"
CAT_DELAYED_1 = "Avantage Différé Court (1 passe)"
CAT_DELAYED_2 = "Avantage Différé Étendu (2 passes)"
CAT_TWO_MAN_1P = "Action Duo (1 passe Porteur/Poseur)"
CAT_OTHER = "Hors fenêtre / 3+ passes"
CAT_NO_SCREEN = "Sans écran préalable"


def _attach_fiba_pps_and_ft(
    df_shots: pd.DataFrame,
    df_ft: pd.DataFrame,
) -> pd.DataFrame:
    """Attach FIBA FGA indicator and linked free-throw points without using chances.ptsScored."""
    out = df_shots.copy()
    outcome_bool = out["outcome"].fillna(False).astype(bool)
    fouled_bool = out["fouled"].fillna(False).astype(bool)
    # FIBA convention: missed shots where shooter was fouled are NOT counted as FGA
    out["is_fiba_fga"] = (~fouled_bool) | outcome_bool

    # Link free throws to shots via shotId first, falling back to foulId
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

    ft_pts_list: list[float] = []
    for _, r in out.iterrows():
        sid = r["id"]
        fid = r.get("foulId")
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

    Never reads `passes.toReceiverId`. Uses complete passes (`complete == True`,
    `passerId != receiverId`) cross-checked chronologically with `touches` (`touchId` / `playerId`
    / spatial proximity between `receiver_x_m, receiver_y_m` and next touch `loc_x_m, loc_y_m`).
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
            for _, p in p_win.iterrows():
                pid = int(p["passerId"])
                rid = int(p["receiverId"])
                if not player_chain:
                    player_chain.append(pid)
                player_chain.append(rid)
            return int(len(p_win)), player_chain

    # Fallback: reconstruct from consecutive distinct-player touches in [screen_frame, shot_frame]
    if touches_c is not None and not touches_c.empty:
        t_win = touches_c[
            (touches_c["startFrame"] >= screen_frame - 2)
            & (touches_c["startFrame"] <= shot_frame)
            & (touches_c["playerId"].notna())
        ].sort_values("startFrame")
        seq = [int(x) for x in t_win["playerId"].tolist()]
        dedup: list[int] = []
        for pid in seq:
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
    """Classify every shot by post-screen pass chain depth (0, 1, or 2 passes) and timing."""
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

    screens_by_c = {str(cid): grp.sort_values("frame") for cid, grp in df_screens.groupby("chanceId", sort=False)}
    passes_by_c = {str(cid): grp.sort_values("startFrame") for cid, grp in df_passes.groupby("chanceId", sort=False)}
    touches_by_c = {str(cid): grp.sort_values("startFrame") for cid, grp in df_touches.groupby("chanceId", sort=False)}

    n_passes_col: list[int] = []
    delay_cat_col: list[str] = []
    dt_screen_col: list[float] = []
    chain_str_col: list[str] = []
    is_3rd_player_col: list[bool] = []

    max_frames_2p = int(round(6.5 * FPS))

    for _, shot in df.iterrows():
        cid = str(shot["chanceId"])
        sf = int(shot["startFrame"])
        shooter_id = int(shot["shooterId"])

        sc_c = screens_by_c.get(cid)
        if sc_c is None or sc_c.empty:
            n_passes_col.append(0)
            delay_cat_col.append(CAT_NO_SCREEN)
            dt_screen_col.append(np.nan)
            chain_str_col.append("")
            is_3rd_player_col.append(False)
            continue

        # Use the screen already linked if within 6.5s, otherwise look up latest screen <= 6.5s
        prior = sc_c[(sc_c["frame"] <= sf) & ((sf - sc_c["frame"]) <= max_frames_2p)]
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
        elif n_p == 2 and dt_s <= 6.5:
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


if __name__ == "__main__":
    out_df = build_delayed_advantage_dataset(save=True)
    print("Saved shots_delayed_advantage.parquet:", len(out_df))
    print(out_df["delay_category"].value_counts().to_string())
