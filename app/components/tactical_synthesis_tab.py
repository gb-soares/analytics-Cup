"""Tab 7: Tactical Synthesis, Automated Insights & Guided Drill-Down."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.delayed_advantage_tab import CORE_CATS, compute_delayed_advantage_summary
from app.components.duo_synergy_scouting_tab import prepare_duo_synergy_tables
from app.components.shot_quality_matrix_tab import prepare_macro_matrix_data, prepare_micro_matrix_data
from src.delayed_advantage import CAT_DELAYED_1, CAT_DELAYED_2, CAT_DIRECT


def _build_lookup_maps(rosters: pd.DataFrame, matches: pd.DataFrame) -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
    """Build player_id -> playerName, team_id -> teamName, and game_id -> match label maps."""
    p_map = rosters.drop_duplicates("playerId").set_index("playerId")["playerName"].to_dict()
    t_map: dict[int, str] = {}
    g_map: dict[int, str] = {}
    for _, m in matches.iterrows():
        hid, aid = int(m["home_team"]["id"]), int(m["away_team"]["id"])
        hname, aname = str(m["home_team"]["name"]), str(m["away_team"]["name"])
        t_map[hid] = hname
        t_map[aid] = aname
        g_map[int(m["id"])] = f"{hname} vs {aname}"
    return p_map, t_map, g_map


@st.cache_data(show_spinner=False)
def compute_tactical_synthesis(
    df_delayed: pd.DataFrame,
    df_screens: pd.DataFrame,
    season_players: pd.DataFrame,
    season_teams: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
) -> dict:
    """Compute all 4 tactical insight pillars dynamically from processed data."""
    p_map, t_map, g_map = _build_lookup_maps(rosters, matches)

    df = df_delayed.copy()
    df["shooter_name"] = df["shooterId"].map(p_map).fillna(df["shooterId"].astype(str))
    df["screener_name"] = df["screener_id"].map(
        lambda x: p_map.get(int(x), str(int(x))) if pd.notna(x) else "Aucun"
    )
    df["ball_handler_name"] = df.apply(
        lambda r: p_map.get(int(r["beneficiary_id"]), str(int(r["beneficiary_id"])))
        if pd.notna(r.get("beneficiary_id"))
        else (p_map.get(int(r["passerId"]), str(int(r["passerId"]))) if pd.notna(r.get("passerId")) else r["shooter_name"]),
        axis=1,
    )
    df["off_team_name"] = df["offTeamId"].map(t_map).fillna(df["offTeamId"].astype(str))
    df["def_team_name"] = df["defTeamId"].map(t_map).fillna(df["defTeamId"].astype(str))
    df["match_label"] = df["gameId"].map(g_map).fillna(df["gameId"].astype(str))

    scr = df[df["has_screen"].astype(bool)].copy()
    ctrl = df[~df["has_screen"].astype(bool)].copy()

    # 1. Net Causal Effect (Delta xP) & maximizing contexts
    xp_scr = float(scr["xp"].mean()) if not scr.empty else 0.0
    xp_ctrl = float(ctrl["xp"].mean()) if not ctrl.empty else 0.0
    dxp_mean = float(scr["delta_xp"].mean()) if not scr.empty else 0.0
    dxp_creation = float(scr["delta_xp_screen_creation"].mean()) if not scr.empty else 0.0
    dxp_read = float(scr["delta_xp_offensive_read"].mean()) if not scr.empty else 0.0

    def _agg_context(col: str, min_n: int = 15) -> pd.DataFrame:
        if col not in scr.columns or scr.empty:
            return pd.DataFrame()
        g = (
            scr.groupby(col, as_index=False)
            .agg(
                n=("id", "count"),
                xp=("xp", "mean"),
                delta_xp=("delta_xp", "mean"),
                delta_creation=("delta_xp_screen_creation", "mean"),
                delta_read=("delta_xp_offensive_read", "mean"),
                pps=("points_field", "mean"),
            )
            .rename(columns={col: "Contexte"})
        )
        g = g[g["n"] >= min_n].sort_values("delta_xp", ascending=False)
        return g

    ctx_family = _agg_context("screen_family", min_n=10)
    ctx_subtype = _agg_context("screen_subtype", min_n=15)
    ctx_coverage = _agg_context("screen_coverage", min_n=15)
    ctx_role = _agg_context("shooter_screen_role", min_n=15)

    # 2. Direct vs Delayed Advantage (0, 1, 2 passes)
    delay_summary = compute_delayed_advantage_summary(df, CORE_CATS)

    # 3. Shot Quality vs Shot Making (Micro 10 games post-screen & Macro 293 games)
    m_teams_micro = prepare_micro_matrix_data(df_delayed, rosters, matches, entity="Équipes", role_filter=None)
    m_players_micro = prepare_micro_matrix_data(df_delayed, rosters, matches, entity="Joueurs", role_filter=None)
    m_teams_macro = prepare_macro_matrix_data(season_teams, entity="Équipes")
    m_players_macro = prepare_macro_matrix_data(season_players, entity="Joueurs")

    # Classify tactical over-performers (high xP, negative/low PPS - xP) vs shot-making dependent (low xP, high PPS - xP)
    def _extract_profiles(mat_df: pd.DataFrame, min_vol: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        sub = mat_df[mat_df["volume"] >= min_vol].copy()
        if sub.empty:
            return pd.DataFrame(), pd.DataFrame()
        x_med = float(sub["shot_quality"].median())
        tactical_over = (
            sub[(sub["shot_quality"] >= x_med) & (sub["shot_making"] < 0)]
            .sort_values("shot_quality", ascending=False)
            .head(5)
        )
        shot_makers = (
            sub[(sub["shot_quality"] < x_med) & (sub["shot_making"] > 0)]
            .sort_values("shot_making", ascending=False)
            .head(5)
        )
        return tactical_over, shot_makers

    tac_teams_micro, sm_teams_micro = _extract_profiles(m_teams_micro, min_vol=15)
    tac_players_micro, sm_players_micro = _extract_profiles(m_players_micro, min_vol=8)
    tac_teams_macro, sm_teams_macro = _extract_profiles(m_teams_macro, min_vol=500)
    tac_players_macro, sm_players_macro = _extract_profiles(m_players_macro, min_vol=120)

    # 4. Scouting & Matchups: Top Duos & Defensive Vulnerabilities (defTeamId x coverage x fiba_zone)
    _, duos_all = prepare_duo_synergy_tables(df_delayed, season_players, rosters)
    top_duos = (
        duos_all[duos_all["n_shots"] >= 4]
        .sort_values(["mean_delta_xp", "n_shots"], ascending=[False, False])
        .head(8)
    )

    def_vuln = (
        scr.groupby(["defTeamId", "def_team_name", "screen_coverage", "fiba_zone"], as_index=False)
        .agg(
            n_shots=("id", "count"),
            delta_xp_conceded=("delta_xp", "mean"),
            xp_conceded=("xp", "mean"),
            pps_conceded=("points_field", "mean"),
        )
    )
    def_vuln = (
        def_vuln[def_vuln["n_shots"] >= 5]
        .sort_values(["delta_xp_conceded", "n_shots"], ascending=[False, False])
        .head(12)
    )

    return {
        "df_enriched": df,
        "scr_enriched": scr,
        "causal": {
            "n_scr": len(scr),
            "n_ctrl": len(ctrl),
            "xp_scr": xp_scr,
            "xp_ctrl": xp_ctrl,
            "dxp_mean": dxp_mean,
            "dxp_creation": dxp_creation,
            "dxp_read": dxp_read,
            "ctx_family": ctx_family,
            "ctx_subtype": ctx_subtype,
            "ctx_coverage": ctx_coverage,
            "ctx_role": ctx_role,
        },
        "delay_summary": delay_summary,
        "matrix": {
            "tac_teams_micro": tac_teams_micro,
            "sm_teams_micro": sm_teams_micro,
            "tac_players_micro": tac_players_micro,
            "sm_players_micro": sm_players_micro,
            "tac_teams_macro": tac_teams_macro,
            "sm_teams_macro": sm_teams_macro,
            "tac_players_macro": tac_players_macro,
            "sm_players_macro": sm_players_macro,
        },
        "scouting": {
            "top_duos": top_duos,
            "def_vuln": def_vuln,
        },
    }


def _send_possession_to_explorers(row: pd.Series) -> None:
    """Store selected possession in st.session_state and sync Tab 1 & Tab 2 widget keys."""
    gid = int(row["gameId"])
    cid = row["chanceId"]
    shooter = str(row.get("shooter_name", row.get("shooterId", "")))
    off_team = str(row.get("off_team_name", row.get("offTeamId", "")))
    def_team = str(row.get("def_team_name", row.get("defTeamId", "")))
    dxp = float(row["delta_xp"]) if pd.notna(row.get("delta_xp")) else None

    st.session_state["focused_possession"] = {
        "gameId": gid,
        "chanceId": cid,
        "shot_id": row.get("id"),
        "shooter_name": shooter,
        "off_team_name": off_team,
        "def_team_name": def_team,
        "delta_xp": dxp,
        "xp": float(row["xp"]) if pd.notna(row.get("xp")) else None,
        "screen_subtype": str(row.get("screen_subtype", "—")),
        "screen_coverage": str(row.get("screen_coverage", "—")),
        "period": int(row["period"]) if pd.notna(row.get("period")) else None,
        "startGameClock": float(row["startGameClock"]) if pd.notna(row.get("startGameClock")) else None,
    }
    # Sync Tab 2 (25 fps viewer)
    st.session_state["anim_gid"] = gid
    st.session_state["anim_cid"] = cid
    st.session_state["anim_interesting"] = bool(row.get("has_screen", False))
    st.session_state["anim_outlier_mode"] = "Toutes les séquences"

    # Sync Tab 1 (FIBA explorer)
    st.session_state["exp_off_team"] = off_team
    st.session_state["exp_def_team"] = def_team
    st.session_state["exp_shooter"] = "Tous"
    st.session_state["exp_stype"] = "Tous"
    st.session_state["exp_cov"] = "Tous"
    st.session_state["exp_role"] = "Tous"


def render_tactical_synthesis_tab(
    df_delayed: pd.DataFrame,
    df_screens: pd.DataFrame,
    season_players: pd.DataFrame,
    season_teams: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
    causal_report: dict | None = None,
) -> None:
    """Render Tab 7: Automated Tactical Insights & Guided Investigation Drill-Down."""
    st.subheader("Synthèse & Insights Tactiques (Investigation guidée)")
    st.caption(
        "Vue exécutive reliant les 6 onglets de l'étude : génère automatiquement les principaux constats tactiques "
        "et permet d'envoyer une possession représentative vers les **Onglets 1 & 2** pour validation visuelle à 25 fps."
    )

    with st.expander("Comment interpréter cette vue ?", expanded=False):
        st.markdown(
            "- **Rôle tactique** : point d'entrée de l'étude. Agrège l'inférence comparative (`ΔxP`), la chaîne de passes "
            "post-écran, la dissociation création/adresse et le scouting des duos & défenses.\n"
            "- **Workflow recommandé** : identifiez une anomalie ou un constat ci-dessous, sélectionnez un cas représentatif "
            "dans le **Drill-down**, puis cliquez sur **Envoyer vers Onglets 1 & 2** pour inspecter l'angle d'écran, "
            "le timing et le *spacing*."
        )

    syn = compute_tactical_synthesis(
        df_delayed=df_delayed,
        df_screens=df_screens,
        season_players=season_players,
        season_teams=season_teams,
        rosters=rosters,
        matches=matches,
    )

    # =========================================================================
    # PART 1: Automated Tactical Findings (4 Pillars)
    # =========================================================================
    st.markdown("### 1. Constats tactiques automatiques")

    c_res = syn["causal"]
    d_sum = syn["delay_summary"]
    ci = (causal_report or {}).get("overall_delta_xp_ci95")

    # Top KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "xP avec écran vs sans écran",
        f"{c_res['xp_scr']:.3f} vs {c_res['xp_ctrl']:.3f}",
        f"N={c_res['n_scr']} / {c_res['n_ctrl']}",
    )
    k2.metric(
        "Effet causal net (ΔxP)",
        f"{c_res['dxp_mean']:+.4f} pts/tir",
        f"IC95% [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "Appariement k-NN",
    )
    k3.metric(
        "Création spatiale vs Lecture",
        f"{c_res['dxp_creation']:+.4f} / {c_res['dxp_read']:+.4f}",
        "Décomposition additive ΔxP",
    )
    if not d_sum.empty:
        r_1p = d_sum[d_sum["Catégorie"] == CAT_DELAYED_1]
        r_0p = d_sum[d_sum["Catégorie"] == CAT_DIRECT]
        c3_1p = float(r_1p["Part Corner 3 (%)"].iloc[0]) if not r_1p.empty else 0.0
        c3_0p = float(r_0p["Part Corner 3 (%)"].iloc[0]) if not r_0p.empty else 0.0
        k4.metric(
            "Corner 3 (1 passe vs 0 passe)",
            f"{c3_1p:.1f}% vs {c3_0p:.1f}%",
            f"{c3_1p - c3_0p:+.1f} pts de part Corner 3",
        )

    p1, p2 = st.columns(2)

    # Pillar A: Net Causal Effect (Delta xP) maximizing contexts
    with p1:
        st.markdown("#### A. Contextes maximisant l'effet causal (`ΔxP`)")
        ctx_tabs = st.tabs(["Par type d'écran", "Par couverture", "Par famille", "Par rôle"])
        for t_obj, df_ctx, label in [
            (ctx_tabs[0], c_res["ctx_subtype"], "Type d'écran"),
            (ctx_tabs[1], c_res["ctx_coverage"], "Couverture"),
            (ctx_tabs[2], c_res["ctx_family"], "Famille"),
            (ctx_tabs[3], c_res["ctx_role"], "Rôle tireur"),
        ]:
            with t_obj:
                if df_ctx.empty:
                    st.info("Données insuffisantes.")
                else:
                    best = df_ctx.iloc[0]
                    st.success(
                        f"**Levier maximal ({label})** : `{best['Contexte']}` — "
                        f"ΔxP **`{best['delta_xp']:+.4f}`** (Création `{best['delta_creation']:+.4f}`, "
                        f"Lecture `{best['delta_read']:+.4f}`, N={int(best['n'])})"
                    )
                    st.dataframe(
                        df_ctx.style.format({
                            "xp": "{:.3f}",
                            "delta_xp": "{:+.4f}",
                            "delta_creation": "{:+.4f}",
                            "delta_read": "{:+.4f}",
                            "pps": "{:.3f}",
                        }),
                        width="stretch",
                        hide_index=True,
                        height=210,
                    )

    # Pillar B: Direct vs Delayed Advantage
    with p2:
        st.markdown("#### B. Avantage Direct (0 passe) vs Différé (1–2 passes)")
        if not d_sum.empty:
            best_del = d_sum.sort_values("ΔxP moyen", ascending=False).iloc[0]
            st.info(
                f"**Chaîne la plus créatrice** : `{best_del['Catégorie']}` — "
                f"`xP` **{best_del['xP moyen']:.3f}**, `PPS` FIBA **{best_del['PPS réel (FGA)']:.3f}**, "
                f"`ΔxP` **`{best_del['ΔxP moyen']:+.4f}`**, Corner 3 **{best_del['Part Corner 3 (%)']:.1f}%**."
            )
            fig_del = go.Figure()
            fig_del.add_trace(go.Bar(
                name="xP moyen", x=d_sum["Catégorie"], y=d_sum["xP moyen"], marker_color="#38bdf8",
            ))
            fig_del.add_trace(go.Bar(
                name="PPS réel (FGA)", x=d_sum["Catégorie"], y=d_sum["PPS réel (FGA)"], marker_color="#10b981",
            ))
            fig_del.update_layout(
                barmode="group",
                template="plotly_dark",
                height=240,
                margin=dict(l=15, r=15, t=25, b=30),
                yaxis_title="Points / tir",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_del, width="stretch")
            st.dataframe(
                d_sum[["Catégorie", "N", "xP moyen", "PPS réel (FGA)", "ΔxP moyen", "Part Corner 3 (%)"]].style.format({
                    "xP moyen": "{:.3f}",
                    "PPS réel (FGA)": "{:.3f}",
                    "ΔxP moyen": "{:+.4f}",
                    "Part Corner 3 (%)": "{:.1f}%",
                }),
                width="stretch",
                hide_index=True,
            )

    p3, p4 = st.columns(2)

    # Pillar C: Shot Quality vs Shot Making
    with p3:
        st.markdown("#### C. Dissociation Création (`xP`) vs Adresse (`PPS − xP`)")
        mat = syn["matrix"]
        scope_m = st.radio(
            "Périmètre",
            ["Micro 25 fps (10 matchs, après écran)", "Macro Saison (293 matchs)"],
            horizontal=True,
            key="tab7_mat_scope",
        )
        if scope_m.startswith("Micro"):
            tac_t, sm_t = mat["tac_teams_micro"], mat["sm_teams_micro"]
            tac_p, sm_p = mat["tac_players_micro"], mat["sm_players_micro"]
            sq_lbl = "xP"
        else:
            tac_t, sm_t = mat["tac_teams_macro"], mat["sm_teams_macro"]
            tac_p, sm_p = mat["tac_players_macro"], mat["sm_players_macro"]
            sq_lbl = "eFG% att."

        c_m1, c_m2 = st.columns(2)
        with c_m1:
            st.markdown("**Sur-performeurs tactiques** *(haut SQ, PPS − SQ < 0)*")
            comb_tac = pd.concat([tac_t.assign(Type="Équipe"), tac_p.assign(Type="Joueur")], ignore_index=True)
            if comb_tac.empty:
                st.caption("Aucun profil détecté.")
            else:
                st.dataframe(
                    comb_tac[["Type", "label", "volume", "shot_quality", "shot_making"]]
                    .rename(columns={"label": "Nom", "volume": "N", "shot_quality": sq_lbl, "shot_making": "PPS−SQ"})
                    .style.format({sq_lbl: "{:.3f}", "PPS−SQ": "{:+.3f}"}),
                    width="stretch",
                    hide_index=True,
                    height=220,
                )
        with c_m2:
            st.markdown("**Dépendants du Shot Making** *(bas SQ, PPS − SQ > 0)*")
            comb_sm = pd.concat([sm_t.assign(Type="Équipe"), sm_p.assign(Type="Joueur")], ignore_index=True)
            if comb_sm.empty:
                st.caption("Aucun profil détecté.")
            else:
                st.dataframe(
                    comb_sm[["Type", "label", "volume", "shot_quality", "shot_making"]]
                    .rename(columns={"label": "Nom", "volume": "N", "shot_quality": sq_lbl, "shot_making": "PPS−SQ"})
                    .style.format({sq_lbl: "{:.3f}", "PPS−SQ": "{:+.3f}"}),
                    width="stretch",
                    hide_index=True,
                    height=220,
                )

    # Pillar D: Scouting & Matchups
    with p4:
        st.markdown("#### D. Scouting Duos & Vulnérabilités Défensives")
        sc_t1, sc_t2 = st.tabs(["Top Duos (Porteur × Poseur)", "Failles Défensives (Équipe × Couv. × Zone)"])
        with sc_t1:
            top_duos = syn["scouting"]["top_duos"]
            if top_duos.empty:
                st.info("Aucun duo ≥ 4 tirs.")
            else:
                st.dataframe(
                    top_duos[["Duo", "Équipe", "handler_archetype", "screener_archetype", "n_shots", "mean_delta_xp"]]
                    .rename(columns={"handler_archetype": "Porteur", "screener_archetype": "Poseur", "n_shots": "N", "mean_delta_xp": "ΔxP"})
                    .style.format({"ΔxP": "{:+.4f}"}),
                    width="stretch",
                    hide_index=True,
                    height=250,
                )
        with sc_t2:
            def_vuln = syn["scouting"]["def_vuln"]
            if def_vuln.empty:
                st.info("Aucune vulnérabilité ≥ 5 tirs.")
            else:
                st.dataframe(
                    def_vuln[["def_team_name", "screen_coverage", "fiba_zone", "n_shots", "delta_xp_conceded", "xp_conceded"]]
                    .rename(columns={
                        "def_team_name": "Défense",
                        "screen_coverage": "Couverture",
                        "fiba_zone": "Zone FIBA",
                        "n_shots": "N",
                        "delta_xp_conceded": "ΔxP concédé",
                        "xp_conceded": "xP concédé",
                    })
                    .style.format({"ΔxP concédé": "{:+.4f}", "xP concédé": "{:.3f}"}),
                    width="stretch",
                    hide_index=True,
                    height=250,
                )

    # =========================================================================
    # PART 2: Guided Investigation Drill-Down -> Send to Tabs 1 & 2
    # =========================================================================
    st.markdown("---")
    st.markdown("### 2. Investigation guidée (Drill-down vers les Onglets 1 & 2)")
    st.caption(
        "Sélectionnez un constat ou une anomalie pour extraire les possessions représentatives (meilleurs et pires `ΔxP`), "
        "puis envoyez une possession directement vers l'**Explorateur Tirs & Écrans (Onglet 1)** et le **Visualiseur 25 fps (Onglet 2)**."
    )

    scr_df = syn["scr_enriched"]

    # Build dynamic anomaly/insight scenarios
    scenarios: list[str] = [
        "1. Fort ΔxP à 1 passe (Avantage différé court)",
        "2. Avantage différé étendu (2 passes / renversement Corner 3)",
        "3. Impact direct (0 passe) — meilleures vs pires lectures",
    ]
    if not c_res["ctx_coverage"].empty:
        top_cov = str(c_res["ctx_coverage"].iloc[0]["Contexte"])
        scenarios.append(f"4. Couverture la plus exploitée : {top_cov}")
    if not c_res["ctx_subtype"].empty:
        top_st = str(c_res["ctx_subtype"].iloc[0]["Contexte"])
        scenarios.append(f"5. Type d'écran le plus créateur : {top_st}")
    if not syn["scouting"]["def_vuln"].empty:
        dv0 = syn["scouting"]["def_vuln"].iloc[0]
        scenarios.append(
            f"6. Faille défensive majeure : {dv0['def_team_name']} sur {dv0['screen_coverage']} ({dv0['fiba_zone']})"
        )

    c_sc1, c_sc2 = st.columns([2.2, 1.0])
    with c_sc1:
        sel_scen = st.selectbox("Constat / Anomalie à investiguer", scenarios, key="tab7_scenario")
    with c_sc2:
        n_examples = st.slider("Possessions par pôle (Top / Flop)", 3, 5, 3, key="tab7_n_ex")

    # Filter scr_df according to scenario
    if sel_scen.startswith("1."):
        sub_scen = scr_df[scr_df["delay_category"] == CAT_DELAYED_1]
    elif sel_scen.startswith("2."):
        sub_scen = scr_df[scr_df["delay_category"] == CAT_DELAYED_2]
    elif sel_scen.startswith("3."):
        sub_scen = scr_df[scr_df["delay_category"] == CAT_DIRECT]
    elif sel_scen.startswith("4."):
        cov_name = sel_scen.split(": ", 1)[1]
        sub_scen = scr_df[scr_df["screen_coverage"] == cov_name]
    elif sel_scen.startswith("5."):
        st_name = sel_scen.split(": ", 1)[1]
        sub_scen = scr_df[scr_df["screen_subtype"] == st_name]
    elif sel_scen.startswith("6.") and not syn["scouting"]["def_vuln"].empty:
        dv0 = syn["scouting"]["def_vuln"].iloc[0]
        sub_scen = scr_df[
            (scr_df["def_team_name"] == dv0["def_team_name"])
            & (scr_df["screen_coverage"] == dv0["screen_coverage"])
            & (scr_df["fiba_zone"] == dv0["fiba_zone"])
        ]
    else:
        sub_scen = scr_df

    if sub_scen.empty:
        st.warning("Aucune possession trouvée pour ce scénario.")
        return

    top_pos = sub_scen.sort_values("delta_xp", ascending=False).head(n_examples).assign(Pôle="🟢 Meilleur ΔxP")
    bot_pos = sub_scen.sort_values("delta_xp", ascending=True).head(n_examples).assign(Pôle="🔴 Pire ΔxP")
    rep_df = pd.concat([top_pos, bot_pos], ignore_index=True).drop_duplicates(subset=["id"])

    disp_cols = [
        "Pôle", "match_label", "period", "startGameClock", "off_team_name", "def_team_name",
        "ball_handler_name", "screener_name", "shooter_name", "screen_subtype", "screen_coverage",
        "fiba_zone", "xp", "delta_xp", "points_field", "gameId", "chanceId",
    ]
    disp_cols = [c for c in disp_cols if c in rep_df.columns]
    st.dataframe(
        rep_df[disp_cols].rename(columns={
            "match_label": "Match",
            "period": "QT",
            "startGameClock": "Chrono",
            "off_team_name": "Attaque",
            "def_team_name": "Défense",
            "ball_handler_name": "Porteur",
            "screener_name": "Poseur",
            "shooter_name": "Tireur",
            "screen_subtype": "Écran",
            "screen_coverage": "Couverture",
            "fiba_zone": "Zone",
            "xp": "xP",
            "delta_xp": "ΔxP",
            "points_field": "Pts",
        }).round(3),
        width="stretch",
        hide_index=True,
    )

    # Interactive selector + Cross-tab action button
    rep_options = list(rep_df.index)
    def _fmt_rep(idx: int) -> str:
        r = rep_df.loc[idx]
        return (
            f"{r['Pôle']} | {r['match_label']} (Q{int(r['period'])} {r['startGameClock']:.1f}s) | "
            f"{r['shooter_name']} ({r['screen_subtype']} / {r['screen_coverage']}) | ΔxP={r['delta_xp']:+.3f}"
        )

    c_act1, c_act2 = st.columns([2.6, 1.0])
    with c_act1:
        sel_idx = st.selectbox("Choisir une possession à inspecter visuellement", rep_options, format_func=_fmt_rep, key="tab7_pick_pos")
    with c_act2:
        st.write("")  # vertical alignment
        if st.button("🎯 Envoyer vers Onglets 1 & 2", type="primary", width="stretch", key="tab7_send_btn"):
            _send_possession_to_explorers(rep_df.loc[sel_idx])
            st.rerun()

    if "focused_possession" in st.session_state:
        fp = st.session_state["focused_possession"]
        st.success(
            f"Possession chargée dans les Onglets 1 & 2 : **{fp['off_team_name']} vs {fp['def_team_name']}** "
            f"(Q{fp['period']} {fp['startGameClock']:.1f}s — Tireur : **{fp['shooter_name']}**, "
            f"`chanceId={fp['chanceId']}`, `ΔxP={fp['delta_xp']:+.3f}`). "
            "Cliquez sur l'onglet **1. Explorateur Tirs & Écrans** ou **2. Visualiseur Séquences 25 fps** pour l'inspecter."
        )
