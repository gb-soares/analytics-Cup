"""Module 1: Macro (Season Aggregates) & Micro (10-Game Events + 25fps Tracking) Data Pipeline.

Handles:
- Player ID alias resolution (player_id_aliases.csv)
- Traded player deduplication ('total' rows)
- Separate Ball-Handler vs Screener season tables + Team aggregates
- Type fixes (e.g., closeouts.touchWallClock string -> Int64)
- Coordinate conversion from SkillCorner feet -> FIBA meters
- Offensive orientation alignment using possessions.leftHoop
- Per-game normalized 25fps tracking Parquet cache
- Automated sanity checks (official score reconciliation, IDs, FIBA bounds)
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ALIASES_CSV,
    DRIVES_AGG_CSV,
    FT_TO_M,
    HOOP_X_M,
    HOOP_Y_M,
    MATCHES_DIR,
    MATCHES_JSON,
    PICKS_AGG_CSV,
    PROCESSED_DIR,
    SHOTS_AGG_CSV,
    classify_fiba_zone,
    ensure_dirs,
)


def load_alias_map() -> dict[int, tuple[int, str]]:
    """Return mapping player_id -> (canonical_player_id, canonical_player_name)."""
    df = pd.read_csv(ALIASES_CSV)
    return {
        int(row["player_id"]): (int(row["canonical_player_id"]), str(row["canonical_player_name"]))
        for _, row in df.iterrows()
    }


def apply_canonical_ids(
    df: pd.DataFrame,
    id_col: str,
    alias_map: dict[int, tuple[int, str]],
    name_col: str | None = None,
) -> pd.DataFrame:
    """Replace duplicate player_ids with canonical_player_id (and optionally canonical name)."""
    if id_col not in df.columns:
        return df
    out = df.copy()
    mask = out[id_col].notna()
    if mask.any():
        vals = out.loc[mask, id_col].astype("Int64")
        mapped_ids = vals.map(lambda pid: alias_map[int(pid)][0] if pd.notna(pid) and int(pid) in alias_map else pid)
        out.loc[mask, id_col] = mapped_ids
        if name_col and name_col in out.columns:
            mapped_names = vals.map(lambda pid: alias_map[int(pid)][1] if pd.notna(pid) and int(pid) in alias_map else None)
            name_mask = mask & mapped_names.notna()
            out.loc[name_mask, name_col] = mapped_names.loc[name_mask]
    return out


def _is_rate_or_avg_col(col: str) -> bool:
    """Identify non-additive columns (rates, percentages, averages, ratios)."""
    tokens = ("_pct", "_rate", "_percentage", "avg_", "_ppp", "points_per_", "_per_")
    return any(tok in col for tok in tokens)


def _aggregate_table(
    df: pd.DataFrame,
    group_cols: list[str],
    alias_map: dict[int, tuple[int, str]],
    weight_col: str | None = None,
    avg_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate an ACB season aggregate CSV safely without double-counting traded players."""
    clean = df[df["team_name"] != "total"].copy()
    clean = apply_canonical_ids(clean, "player_id", alias_map, name_col="player_name")

    id_meta_cols = {
        "competition_id",
        "competition_name",
        "season_id",
        "season_name",
        "player_id",
        "player_name",
        "team_id",
        "team_name",
    }
    numeric_cols = [
        c for c in clean.columns
        if c not in id_meta_cols and pd.api.types.is_numeric_dtype(clean[c])
    ]
    count_cols = [c for c in numeric_cols if not _is_rate_or_avg_col(c)]
    avg_cols = avg_cols or []

    # Sum all additive count columns
    agg_dict: dict[str, Any] = {c: "sum" for c in count_cols}
    if "player_name" in clean.columns and "player_name" not in group_cols and "player_id" in group_cols:
        agg_dict["player_name"] = "first"
    if "team_name" in clean.columns and "team_name" not in group_cols:
        if "team_id" in group_cols:
            agg_dict["team_name"] = "first"
        else:
            agg_dict["team_name"] = lambda s: " / ".join(pd.unique(s.dropna().astype(str)))

    # Handle weighted averages before groupby
    w_cols_dict: dict[str, pd.Series] = {}
    if weight_col and weight_col in clean.columns:
        w = clean[weight_col].fillna(0.0)
        for ac in avg_cols:
            if ac in clean.columns:
                w_col = f"__w_{ac}"
                w_cols_dict[w_col] = clean[ac].fillna(0.0) * w
                agg_dict[w_col] = "sum"
    if w_cols_dict:
        clean = pd.concat([clean, pd.DataFrame(w_cols_dict, index=clean.index)], axis=1)

    grouped = clean.groupby(group_cols, dropna=False, as_index=False).agg(agg_dict).copy()

    if weight_col and weight_col in grouped.columns:
        denom = grouped[weight_col].replace(0, np.nan)
        drop_w_cols: list[str] = []
        for ac in avg_cols:
            w_col = f"__w_{ac}"
            if w_col in grouped.columns:
                grouped[ac] = grouped[w_col] / denom
                drop_w_cols.append(w_col)
        if drop_w_cols:
            grouped = grouped.drop(columns=drop_w_cols)

    return grouped


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.replace(0, np.nan)


def _recompute_shots_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute key shooting rates and metric conversions on aggregated shots counts."""
    out = df.copy()
    out["fg_percentage"] = _safe_div(out["mades"], out["attempts"])
    out["two_pt_percentage"] = _safe_div(out["two_mades"], out["two_attempts"])
    out["three_pt_percentage"] = _safe_div(out["three_mades"], out["three_attempts"])
    out["efg_percentage"] = _safe_div(out["mades"] + 0.5 * out["three_mades"], out["attempts"])
    out["points_per_shot"] = _safe_div(out["total_points"], out["attempts"])
    out["three_pa_rate"] = _safe_div(out["three_attempts"], out["attempts"])
    if "avg_attempts_distance" in out.columns:
        out["avg_attempts_distance_m"] = out["avg_attempts_distance"] * FT_TO_M

    # Contest levels & C&S / Off-dribble
    for prefix in ("cns", "od", "contested", "uncontested"):
        if f"{prefix}_attempts" in out.columns:
            out[f"{prefix}_attempt_rate"] = _safe_div(out[f"{prefix}_attempts"], out["attempts"])
            out[f"{prefix}_fg_percentage"] = _safe_div(out[f"{prefix}_mades"], out[f"{prefix}_attempts"])
            out[f"{prefix}_efg_percentage"] = _safe_div(
                out[f"{prefix}_mades"] + 0.5 * out[f"{prefix}_three_mades"],
                out[f"{prefix}_attempts"],
            )
            out[f"{prefix}_points_per_shot"] = _safe_div(out[f"{prefix}_total_points"], out[f"{prefix}_attempts"])

    for cl in ("open", "light", "average", "plus", "blocked"):
        att_col = f"cl_{cl}_attempts"
        mad_col = f"cl_{cl}_mades"
        pts_col = f"cl_{cl}_total_points"
        if att_col in out.columns:
            out[f"cl_{cl}_attempt_rate"] = _safe_div(out[att_col], out["attempts"])
            out[f"cl_{cl}_fg_percentage"] = _safe_div(out[mad_col], out[att_col])
            out[f"cl_{cl}_points_per_shot"] = _safe_div(out[pts_col], out[att_col])

    if {"cl_open_attempts", "cl_light_attempts"}.issubset(out.columns):
        out["open_or_light_attempts"] = out["cl_open_attempts"] + out["cl_light_attempts"]
        out["open_or_light_rate"] = _safe_div(out["open_or_light_attempts"], out["attempts"])

    return out


def _recompute_drives_rates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["successful_drives_rate"] = _safe_div(out["successful_drives"], out["total_drives"])
    out["blowby_rate"] = _safe_div(out["blowby_count"], out["total_drives"])
    out["points_per_drive"] = _safe_div(out["points"], out["total_drives"])
    out["category_pick_rate"] = _safe_div(out["category_pick_count"], out["total_drives"])
    out["category_off_ball_screen_rate"] = _safe_div(out["category_off_ball_screen_count"], out["total_drives"])
    out["category_handoff_rate"] = _safe_div(out["category_handoff_count"], out["total_drives"])
    return out


def _recompute_picks_rates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for role in ("handler", "screener"):
        tot = out[f"{role}_total_picks"]
        out[f"{role}_ppp"] = _safe_div(out[f"{role}_points"], tot)
        out[f"{role}_successful_pick_pct"] = _safe_div(out[f"{role}_successful_pick"], tot)
        out[f"{role}_score_rate"] = _safe_div(out[f"{role}_score"], tot)
        out[f"{role}_shot_taken_pct"] = _safe_div(out[f"{role}_shot_taken"], tot)
        out[f"{role}_assist_rate"] = _safe_div(out[f"{role}_assist"], tot)
        out[f"{role}_assist_opportunity_pct"] = _safe_div(out[f"{role}_assist_opportunity"], tot)
        out[f"{role}_turnover_rate"] = _safe_div(out[f"{role}_turnover"], tot)
        out[f"{role}_foul_pct"] = _safe_div(out[f"{role}_foul"], tot)
        out[f"{role}_fg2_pct"] = _safe_div(
            out[f"{role}_score_2pt"],
            out[f"{role}_score_2pt"] + out[f"{role}_miss_2pt"],
        )
        out[f"{role}_fg3_pct"] = _safe_div(
            out[f"{role}_score_3pt"],
            out[f"{role}_score_3pt"] + out[f"{role}_miss_3pt"],
        )
        out[f"{role}_points_per_shot_in_pick"] = _safe_div(
            out[f"{role}_field_points_in_pick"],
            out[f"{role}_fga_in_pick"],
        )
        # Recompute coverage-specific PPP & usage share
        covs = (
            ("blitz", "ice", "over", "switch", "under")
            if role == "handler"
            else ("blitz", "ice", "show", "soft", "switch")
        )
        for cov in covs:
            c_tot = out[f"{role}_picks_vs_{cov}"]
            out[f"{role}_points_per_pick_vs_{cov}"] = _safe_div(out[f"{role}_points_vs_{cov}"], c_tot)
            out[f"{role}_share_vs_{cov}"] = _safe_div(c_tot, tot)
        for loc in ("middle", "wing", "stepUp"):
            l_tot = out[f"{role}_picks_at_{loc}"]
            out[f"{role}_ppp_at_{loc}"] = _safe_div(out[f"{role}_points_at_{loc}"], l_tot)
            out[f"{role}_pick_rate_at_{loc}"] = _safe_div(l_tot, tot)
    return out


def build_season_aggregates(alias_map: dict[int, tuple[int, str]]) -> dict[str, pd.DataFrame]:
    """Build sanitized season-level player (separated by role) and team tables."""
    shots_raw = pd.read_csv(SHOTS_AGG_CSV)
    drives_raw = pd.read_csv(DRIVES_AGG_CSV)
    picks_raw = pd.read_csv(PICKS_AGG_CSV)

    # 1. Player-level aggregation (merge aliases & traded stints)
    p_shots = _recompute_shots_rates(
        _aggregate_table(shots_raw, ["player_id"], alias_map, weight_col="attempts", avg_cols=["avg_attempts_distance"])
    ).rename(columns={"player_id": "canonical_player_id"})

    p_drives = _recompute_drives_rates(
        _aggregate_table(drives_raw, ["player_id"], alias_map)
    ).rename(columns={"player_id": "canonical_player_id"})

    p_picks = _recompute_picks_rates(
        _aggregate_table(picks_raw, ["player_id"], alias_map)
    ).rename(columns={"player_id": "canonical_player_id"})

    # Separate Ball-Handler vs Screener cleanly
    id_cols = ["canonical_player_id", "player_name", "team_name", "games_played", "possessions_played"]
    handler_cols = [c for c in p_picks.columns if c.startswith("handler_")]
    screener_cols = [c for c in p_picks.columns if c.startswith("screener_")]

    df_ball_handler = p_picks[id_cols + handler_cols].copy()
    df_ball_handler = df_ball_handler[df_ball_handler["handler_total_picks"] > 0].reset_index(drop=True)

    df_screener = p_picks[id_cols + screener_cols].copy()
    df_screener = df_screener[df_screener["screener_total_picks"] > 0].reset_index(drop=True)

    # Combined player master table (outer join on canonical_player_id)
    shots_keep = p_shots.copy()
    drives_drop = [c for c in ("player_name", "team_name", "games_played") if c in p_drives.columns]
    picks_drop = [c for c in ("player_name", "team_name", "games_played") if c in p_picks.columns]
    df_players_combined = (
        shots_keep
        .merge(p_drives.drop(columns=drives_drop), on="canonical_player_id", how="outer", suffixes=("", "_drv"))
        .merge(p_picks.drop(columns=picks_drop), on="canonical_player_id", how="outer", suffixes=("", "_pck"))
    )
    # Fill player_name if missing in shots
    if "player_name" in df_players_combined.columns:
        name_lookup = (
            pd.concat([
                p_shots[["canonical_player_id", "player_name"]],
                p_drives[["canonical_player_id", "player_name"]],
                p_picks[["canonical_player_id", "player_name"]],
            ])
            .dropna()
            .drop_duplicates("canonical_player_id")
            .set_index("canonical_player_id")["player_name"]
        )
        df_players_combined["player_name"] = df_players_combined["player_name"].fillna(
            df_players_combined["canonical_player_id"].map(name_lookup)
        )

    # Derived combined screen-vs-scoring metrics
    h_tot = df_players_combined.get("handler_total_picks", pd.Series(0, index=df_players_combined.index)).fillna(0)
    s_tot = df_players_combined.get("screener_total_picks", pd.Series(0, index=df_players_combined.index)).fillna(0)
    df_players_combined["total_direct_picks_involved"] = h_tot + s_tot
    df_players_combined["handler_share_of_picks"] = _safe_div(h_tot, h_tot + s_tot)
    df_players_combined["screener_share_of_picks"] = _safe_div(s_tot, h_tot + s_tot)
    gp = df_players_combined["games_played"].replace(0, np.nan)
    df_players_combined["handler_picks_per_game"] = h_tot / gp
    df_players_combined["screener_picks_per_game"] = s_tot / gp
    df_players_combined["attempts_per_game"] = df_players_combined["attempts"].fillna(0) / gp

    # 2. Team-level aggregation (note: games_played summed across players is player-games, so keep team max or distinct games)
    t_shots = _recompute_shots_rates(
        _aggregate_table(shots_raw, ["team_id"], alias_map, weight_col="attempts", avg_cols=["avg_attempts_distance"])
    )
    t_drives = _recompute_drives_rates(_aggregate_table(drives_raw, ["team_id"], alias_map))
    t_picks = _recompute_picks_rates(_aggregate_table(picks_raw, ["team_id"], alias_map))

    team_games = shots_raw[shots_raw["team_name"] != "total"].groupby("team_id")["games_played"].max().rename("team_games_approx")
    df_teams = (
        t_shots
        .merge(t_drives.drop(columns=["team_name", "games_played"], errors="ignore"), on="team_id", how="outer", suffixes=("", "_drv"))
        .merge(t_picks.drop(columns=["team_name", "games_played"], errors="ignore"), on="team_id", how="outer", suffixes=("", "_pck"))
        .merge(team_games, on="team_id", how="left")
    )
    df_teams["handler_picks_per_game"] = _safe_div(df_teams["handler_total_picks"], df_teams["team_games_approx"])
    df_teams["screener_picks_per_game"] = _safe_div(df_teams["screener_total_picks"], df_teams["team_games_approx"])
    df_teams["off_ball_drive_share"] = _safe_div(df_teams["category_off_ball_screen_count"], df_teams["total_drives"])
    df_teams["pick_drive_share"] = _safe_div(df_teams["category_pick_count"], df_teams["total_drives"])

    # Save Parquet outputs
    df_players_combined.to_parquet(PROCESSED_DIR / "season_players_combined.parquet", index=False)
    df_ball_handler.to_parquet(PROCESSED_DIR / "season_players_ball_handler.parquet", index=False)
    df_screener.to_parquet(PROCESSED_DIR / "season_players_screener.parquet", index=False)
    df_teams.to_parquet(PROCESSED_DIR / "season_teams.parquet", index=False)

    return {
        "players_combined": df_players_combined,
        "ball_handler": df_ball_handler,
        "screener": df_screener,
        "teams": df_teams,
    }


def _extract_xy_m(df: pd.DataFrame, col: str, prefix: str) -> pd.DataFrame:
    """Extract [x, y] in feet from list column and convert to FIBA meters."""
    if col not in df.columns:
        return df
    xs = np.full(len(df), np.nan, dtype=float)
    ys = np.full(len(df), np.nan, dtype=float)
    for i, val in enumerate(df[col].values):
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            xs[i] = float(val[0]) * FT_TO_M
            ys[i] = float(val[1]) * FT_TO_M
    df[f"{prefix}_x_m"] = xs
    df[f"{prefix}_y_m"] = ys
    return df


def build_micro_events(alias_map: dict[int, tuple[int, str]]) -> dict[str, pd.DataFrame]:
    """Load, sanitize, join, and convert to FIBA meters all dynamic event tables across the 10 games."""
    with open(MATCHES_JSON, "r", encoding="utf-8") as fh:
        matches_meta = pd.DataFrame(json.load(fh))

    rosters: list[dict[str, Any]] = []
    raw_tables: dict[str, list[dict[str, Any]]] = {}

    for match_dir in sorted(MATCHES_DIR.iterdir()):
        if not match_dir.is_dir():
            continue
        gid = match_dir.name
        with open(match_dir / f"{gid}_game_data.json", "r", encoding="utf-8") as fh:
            gd = json.load(fh)
        for side, team_key in (("home", "homeTeam"), ("away", "awayTeam")):
            team = gd[team_key]
            for p in team["players"]:
                pid = int(p["playerId"])
                can_id, can_name = alias_map.get(pid, (pid, f"{p['firstName']} {p['lastName']}"))
                rosters.append({
                    "gameId": int(gd["gameId"]),
                    "teamId": int(team["teamId"]),
                    "teamName": team["teamName"],
                    "side": side,
                    "rawPlayerId": pid,
                    "playerId": can_id,
                    "playerName": can_name,
                    "jersey": str(p["jersey"]),
                })

        with open(match_dir / f"{gid}_dynamic_events.json", "r", encoding="utf-8") as fh:
            ev = json.load(fh)
        for k, rows in ev.items():
            raw_tables.setdefault(k, []).extend(rows)

    df_rosters = pd.DataFrame(rosters).drop_duplicates(subset=["gameId", "playerId"])

    player_id_cols = [
        "shooterId", "passerId", "blockerId", "closestDefId", "ballhandlerId",
        "screenerId", "ballhandlerDefId", "screenerDefId", "cutterId", "cutterDefId",
        "setterId", "receiverId", "setterDefId", "receiverDefId", "playerId",
        "defenderId", "rebounderId", "turnedOverId", "stealerId", "foulerId",
        "fouledId", "defPlayerId", "offPlayerId", "startMatchupId", "endMatchupId",
    ]
    loc_cols = [
        ("location", "loc"), ("endLoc", "end_loc"), ("passerLoc", "passer"),
        ("receiverLoc", "receiver"), ("closestDefLoc", "closest_def"),
        ("startLoc", "start"), ("touchLoc", "touch"),
    ]

    dfs: dict[str, pd.DataFrame] = {}
    for k, rows in raw_tables.items():
        df = pd.DataFrame(rows)
        # Fix documented type quirks
        if k == "closeouts" and "touchWallClock" in df.columns:
            df["touchWallClock"] = pd.to_numeric(df["touchWallClock"], errors="coerce").astype("Int64")
        if k == "chances" and "gameId" in df.columns:
            df["gameId"] = df["gameId"].astype(int)

        # Canonical player IDs
        for pcol in player_id_cols:
            if pcol in df.columns:
                df = apply_canonical_ids(df, pcol, alias_map)

        # Convert coordinate arrays to FIBA meters
        for raw_col, prefix in loc_cols:
            if raw_col in df.columns:
                df = _extract_xy_m(df, raw_col, prefix)

        # Convert distance columns from feet to meters
        for dcol in ("distance", "closestDefDist", "startDistance", "touchDistance", "endDistance"):
            if dcol in df.columns:
                df[f"{dcol}_m"] = pd.to_numeric(df[dcol], errors="coerce") * FT_TO_M

        dfs[k] = df

    # Enrich possessions & chances
    df_poss = dfs["possessions"][["id", "leftHoop"]].rename(columns={"id": "possessionId"})
    df_chances = dfs["chances"].merge(df_poss, on="possessionId", how="left")
    dfs["chances"] = df_chances

    # Enrich shots with chance context & FIBA zones
    df_shots = dfs["shots"].copy()
    df_shots = df_shots.merge(
        df_chances[["id", "transition", "startType", "homeStartScore", "awayStartScore", "usable", "qualityIndex", "leftHoop"]]
        .rename(columns={"id": "chanceId"}),
        on="chanceId",
        how="left",
    )
    df_shots["fiba_zone"] = [classify_fiba_zone(x, y) for x, y in zip(df_shots["loc_x_m"], df_shots["loc_y_m"])]
    df_shots["shot_value"] = np.where(df_shots["three"].astype(bool), 3, 2)
    df_shots["points_scored"] = np.where(df_shots["outcome"].astype(bool), df_shots["shot_value"], 0)
    # Angle to hoop in degrees (0 = straight on, +/-90 = baseline)
    df_shots["angle_deg"] = np.degrees(np.arctan2(df_shots["loc_y_m"] - HOOP_Y_M, df_shots["loc_x_m"] - HOOP_X_M))
    dfs["shots"] = df_shots

    # Save core micro tables
    micro_dir = PROCESSED_DIR / "micro"
    micro_dir.mkdir(parents=True, exist_ok=True)
    df_rosters.to_parquet(micro_dir / "rosters.parquet", index=False)
    matches_meta.to_parquet(micro_dir / "matches.parquet", index=False)
    for k in (
        "possessions", "chances", "shots", "free_throws", "picks",
        "off_ball_screens", "handoffs", "drives", "touches", "passes",
        "closeouts", "matchups", "chance_players",
    ):
        if k in dfs:
            dfs[k].to_parquet(micro_dir / f"{k}.parquet", index=False)

    return {"rosters": df_rosters, "matches": matches_meta, **dfs}


def build_tracking_cache(
    micro: dict[str, pd.DataFrame],
    alias_map: dict[int, tuple[int, str]],
    overwrite: bool = False,
) -> pd.DataFrame:
    """Convert raw 25fps .jsonl.gz tracking files into normalized FIBA-meter Parquet caches per game.

    Each tracking row contains:
    - frameIdx, period, gameClock, shotClock, gameClockStopped, chanceId, possessionId, leftHoop
    - entity_type ('home', 'away', 'ball'), teamId, playerId (canonical, -1 for ball), jersey
    - x_m, y_m, z_m (raw broadcast coordinates in meters, center origin)
    - x_off_m, y_off_m (oriented so offensive hoop is at (-12.4206, 0.0) m when leftHoop known)
    - speed_mps, isDetected, predError_m
    """
    tr_dir = PROCESSED_DIR / "tracking"
    tr_dir.mkdir(parents=True, exist_ok=True)

    df_chances = micro["chances"]
    df_rosters = micro["rosters"]
    stats_rows: list[dict[str, Any]] = []

    for match_dir in sorted(MATCHES_DIR.iterdir()):
        if not match_dir.is_dir():
            continue
        gid = int(match_dir.name)
        out_path = tr_dir / f"{gid}.parquet"

        with open(match_dir / f"{gid}_game_data.json", "r", encoding="utf-8") as fh:
            gd = json.load(fh)
        home_team_id = int(gd["homeTeam"]["teamId"])
        away_team_id = int(gd["awayTeam"]["teamId"])

        if out_path.exists() and not overwrite:
            tmp = pd.read_parquet(out_path, columns=["frameIdx", "entity_type", "x_m", "y_m"])
            stats_rows.append({
                "gameId": gid,
                "n_rows": len(tmp),
                "n_active_frames": tmp["frameIdx"].nunique(),
                "x_min_m": float(tmp["x_m"].min()),
                "x_max_m": float(tmp["x_m"].max()),
                "y_min_m": float(tmp["y_m"].min()),
                "y_max_m": float(tmp["y_m"].max()),
            })
            continue

        # Build frame -> chance context map for this game
        g_chances = df_chances[df_chances["gameId"] == gid].sort_values("startFrame")
        # Map frameIdx -> (chanceId, possessionId, offTeamId, defTeamId, leftHoop)
        max_frame_est = int(g_chances["endFrame"].max()) + 5000 if len(g_chances) else 200000
        frame_to_chance: dict[int, tuple[str, str, int, int, bool]] = {}
        for _, ch in g_chances.iterrows():
            sf = int(ch["startFrame"])
            ef = int(ch["endFrame"])
            if ef < sf:
                continue
            lh = bool(ch["leftHoop"]) if pd.notna(ch["leftHoop"]) else True
            val = (str(ch["id"]), str(ch["possessionId"]), int(ch["offTeamId"]), int(ch["defTeamId"]), lh)
            for f_idx in range(sf, ef + 1):
                frame_to_chance[f_idx] = val

        # Parse tracking JSONL.GZ in columnar lists (much faster than list of dicts -> DataFrame)
        col_frame: list[int] = []
        col_period: list[int] = []
        col_gc: list[float] = []
        col_sc: list[float] = []
        col_stopped: list[bool] = []
        col_etype: list[str] = []
        col_team: list[int] = []
        col_pid: list[int] = []
        col_jersey: list[str] = []
        col_x: list[float] = []
        col_y: list[float] = []
        col_z: list[float] = []
        col_x_off: list[float] = []
        col_y_off: list[float] = []
        col_spd: list[float] = []
        col_det: list[bool] = []
        col_err: list[float] = []
        col_cid: list[str | None] = []
        col_posid: list[str | None] = []
        col_offteam: list[int] = []
        col_lh: list[bool | None] = []

        gz_path = match_dir / f"{gid}_tracking_data.jsonl.gz"
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                hp = obj["homePlayers"]
                ap = obj["awayPlayers"]
                if not hp and not ap:
                    continue
                fidx = int(obj["frameIdx"])
                per = int(obj["period"])
                gc = float(obj["gameClock"]) if obj["gameClock"] is not None else np.nan
                sc = float(obj["shotClock"]) if obj["shotClock"] is not None else np.nan
                stp = bool(obj["gameClockStopped"])

                ctx = frame_to_chance.get(fidx)
                if ctx is not None:
                    cid, posid, off_tid, _, lh = ctx
                    sign = 1.0 if lh else -1.0
                else:
                    cid, posid, off_tid, lh = None, None, -1, None
                    sign = 1.0

                for etype, tid, plist in (("home", home_team_id, hp), ("away", away_team_id, ap)):
                    for p in plist:
                        raw_pid = int(p["playerId"])
                        can_pid = alias_map[raw_pid][0] if raw_pid in alias_map else raw_pid
                        xm = float(p["xyz"][0]) * FT_TO_M
                        ym = float(p["xyz"][1]) * FT_TO_M
                        zm = float(p["xyz"][2]) * FT_TO_M
                        col_frame.append(fidx)
                        col_period.append(per)
                        col_gc.append(gc)
                        col_sc.append(sc)
                        col_stopped.append(stp)
                        col_etype.append(etype)
                        col_team.append(tid)
                        col_pid.append(can_pid)
                        col_jersey.append(str(p["jersey"]))
                        col_x.append(xm)
                        col_y.append(ym)
                        col_z.append(zm)
                        col_x_off.append(xm * sign)
                        col_y_off.append(ym * sign)
                        col_spd.append(float(p["speed"]) * FT_TO_M if p["speed"] is not None else np.nan)
                        col_det.append(bool(int(p["isDetected"])))
                        col_err.append(float(p["predError"]) * FT_TO_M if p["predError"] is not None else np.nan)
                        col_cid.append(cid)
                        col_posid.append(posid)
                        col_offteam.append(off_tid)
                        col_lh.append(lh)

                ball = obj.get("ball")
                if ball and "xyz" in ball:
                    bx = float(ball["xyz"][0]) * FT_TO_M
                    by = float(ball["xyz"][1]) * FT_TO_M
                    bz = float(ball["xyz"][2]) * FT_TO_M
                    col_frame.append(fidx)
                    col_period.append(per)
                    col_gc.append(gc)
                    col_sc.append(sc)
                    col_stopped.append(stp)
                    col_etype.append("ball")
                    col_team.append(-1)
                    col_pid.append(-1)
                    col_jersey.append("BALL")
                    col_x.append(bx)
                    col_y.append(by)
                    col_z.append(bz)
                    col_x_off.append(bx * sign)
                    col_y_off.append(by * sign)
                    col_spd.append(float(ball["speed"]) * FT_TO_M if ball["speed"] is not None else np.nan)
                    col_det.append(bool(float(ball["isDetected"]) > 0.5))
                    col_err.append(float(ball["predError"]) * FT_TO_M if ball["predError"] is not None else np.nan)
                    col_cid.append(cid)
                    col_posid.append(posid)
                    col_offteam.append(off_tid)
                    col_lh.append(lh)

        df_tr = pd.DataFrame({
            "frameIdx": np.array(col_frame, dtype=np.int32),
            "period": np.array(col_period, dtype=np.int8),
            "gameClock": np.array(col_gc, dtype=np.float32),
            "shotClock": np.array(col_sc, dtype=np.float32),
            "gameClockStopped": np.array(col_stopped, dtype=bool),
            "entity_type": pd.Categorical(col_etype, categories=["home", "away", "ball"]),
            "teamId": np.array(col_team, dtype=np.int32),
            "playerId": np.array(col_pid, dtype=np.int32),
            "jersey": col_jersey,
            "x_m": np.array(col_x, dtype=np.float32),
            "y_m": np.array(col_y, dtype=np.float32),
            "z_m": np.array(col_z, dtype=np.float32),
            "x_off_m": np.array(col_x_off, dtype=np.float32),
            "y_off_m": np.array(col_y_off, dtype=np.float32),
            "speed_mps": np.array(col_spd, dtype=np.float32),
            "isDetected": np.array(col_det, dtype=bool),
            "predError_m": np.array(col_err, dtype=np.float32),
            "chanceId": col_cid,
            "possessionId": col_posid,
            "offTeamId": np.array(col_offteam, dtype=np.int32),
            "leftHoop": pd.Series(col_lh, dtype="boolean"),
        })
        df_tr.to_parquet(out_path, index=False)
        stats_rows.append({
            "gameId": gid,
            "n_rows": len(df_tr),
            "n_active_frames": int(df_tr["frameIdx"].nunique()),
            "x_min_m": float(df_tr["x_m"].min()),
            "x_max_m": float(df_tr["x_m"].max()),
            "y_min_m": float(df_tr["y_m"].min()),
            "y_max_m": float(df_tr["y_m"].max()),
        })

    return pd.DataFrame(stats_rows)


def run_sanity_checks(
    season: dict[str, pd.DataFrame],
    micro: dict[str, pd.DataFrame],
    tr_stats: pd.DataFrame,
) -> dict[str, Any]:
    """Run coherence checks across season tables, micro events, and tracking caches."""
    report: dict[str, Any] = {}

    # 1. Alias uniqueness in combined player season table
    p_comb = season["players_combined"]
    dup_pids = int(p_comb["canonical_player_id"].duplicated().sum())
    assert dup_pids == 0, f"Found {dup_pids} duplicate canonical_player_id rows!"
    report["season_unique_players"] = len(p_comb)
    report["season_ball_handlers"] = len(season["ball_handler"])
    report["season_screeners"] = len(season["screener"])
    report["season_teams"] = len(season["teams"])

    # 2. Score reconciliation across all 10 games (shots + free_throws == matches.json)
    df_matches = micro["matches"]
    df_shots = micro["shots"]
    df_ft = micro["free_throws"]

    fg_pts = df_shots.groupby(["gameId", "offTeamId"])["points_scored"].sum()
    ft_pts = df_ft[df_ft["outcome"].astype(bool)].groupby(["gameId", "offTeamId"]).size()

    max_score_diff = 0
    for _, m in df_matches.iterrows():
        gid = int(m["id"])
        hid = int(m["home_team"]["id"])
        aid = int(m["away_team"]["id"])
        h_calc = int(fg_pts.get((gid, hid), 0) + ft_pts.get((gid, hid), 0))
        a_calc = int(fg_pts.get((gid, aid), 0) + ft_pts.get((gid, aid), 0))
        diff = max(abs(h_calc - int(m["home_score"])), abs(a_calc - int(m["away_score"])))
        max_score_diff = max(max_score_diff, diff)
    assert max_score_diff == 0, f"Score mismatch detected: max_diff={max_score_diff}"
    report["score_reconciliation_max_diff"] = max_score_diff

    # 3. Coordinate distance consistency in shots (FIBA meters vs SkillCorner distance_m)
    valid_shots = df_shots.dropna(subset=["loc_x_m", "loc_y_m", "distance_m"])
    calc_dist = np.hypot(valid_shots["loc_x_m"] - HOOP_X_M, valid_shots["loc_y_m"] - HOOP_Y_M)
    max_dist_err_m = float(np.max(np.abs(calc_dist - valid_shots["distance_m"])))
    assert max_dist_err_m < 0.01, f"FIBA hoop coordinate mismatch: max_err={max_dist_err_m} m"
    report["shots_total"] = len(df_shots)
    report["shots_valid_loc"] = len(valid_shots)
    report["shots_distance_max_err_m"] = max_dist_err_m

    # 4. Tracking bounds sanity
    assert len(tr_stats) == 10, f"Expected 10 tracking games, got {len(tr_stats)}"
    report["tracking_games"] = len(tr_stats)
    report["tracking_total_active_frames"] = int(tr_stats["n_active_frames"].sum())
    return report


def main(overwrite_tracking: bool = False) -> None:
    ensure_dirs()
    alias_map = load_alias_map()
    print("[Module 1] Building season aggregates (Macro)...")
    season = build_season_aggregates(alias_map)
    print("[Module 1] Building 10-game dynamic events (Micro)...")
    micro = build_micro_events(alias_map)
    print("[Module 1] Building 25fps FIBA-meter tracking cache...")
    tr_stats = build_tracking_cache(micro, alias_map, overwrite=overwrite_tracking)
    print("[Module 1] Running sanity checks...")
    report = run_sanity_checks(season, micro, tr_stats)
    print("Sanity checks PASSED:", json.dumps(report, indent=2))
    print(tr_stats.to_string(index=False))


if __name__ == "__main__":
    main()
