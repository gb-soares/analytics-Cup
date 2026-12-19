"""Tab 5: Tactical Creation (Shot Quality) vs Individual Finishing (Shot Making) 4-Quadrant Matrix."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROLE_LABELS = {
    "Tous (tirs après écran)": None,
    "Porteur (beneficiary)": "beneficiary",
    "Poseur (screener)": "screener",
    "Bénéficiaire après passe (kickout)": "kickout_teammate",
}

MACRO_ZONES = [
    "restricted_area",
    "paint_non_ra",
    "mid_range",
    "corner_3",
    "above_break_3",
]


@st.cache_data(show_spinner=False)
def prepare_micro_matrix_data(
    df_delayed: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
    entity: str,
    role_filter: str | None,
) -> pd.DataFrame:
    """Aggregate Shot Quality (xP) and Shot Making (PPS_real - xP) on post-screen shots (10 games)."""
    sub = df_delayed[df_delayed["has_screen"].astype(bool)].copy()
    if role_filter is not None:
        sub = sub[sub["shooter_screen_role"] == role_filter]
    # Use FIBA FGA for unbiased PPS vs xP comparison
    sub = sub[sub["is_fiba_fga"].astype(bool)].copy()
    if sub.empty:
        return pd.DataFrame()

    if entity == "Joueurs":
        p_map = rosters.drop_duplicates("playerId").set_index("playerId")["playerName"].to_dict()
        t_map = rosters.drop_duplicates("playerId").set_index("playerId")["teamName"].to_dict()
        grp = sub.groupby("shooterId", as_index=False).agg(
            volume=("id", "count"),
            shot_quality=("xp", "mean"),
            pps_real=("points_field", "mean"),
            delta_xp=("delta_xp", "mean"),
        ).rename(columns={"shooterId": "entity_id"})
        grp["label"] = grp["entity_id"].map(p_map).fillna(grp["entity_id"].astype(str))
        grp["team_name"] = grp["entity_id"].map(t_map).fillna("Inconnu")
    else:
        t_map: dict[int, str] = {}
        for _, m in matches.iterrows():
            t_map[int(m["home_team"]["id"])] = str(m["home_team"]["name"])
            t_map[int(m["away_team"]["id"])] = str(m["away_team"]["name"])
        grp = sub.groupby("offTeamId", as_index=False).agg(
            volume=("id", "count"),
            shot_quality=("xp", "mean"),
            pps_real=("points_field", "mean"),
            delta_xp=("delta_xp", "mean"),
        ).rename(columns={"offTeamId": "entity_id"})
        grp["label"] = grp["entity_id"].map(t_map).fillna(grp["entity_id"].astype(str))
        grp["team_name"] = grp["label"]

    grp["shot_making"] = grp["pps_real"] - grp["shot_quality"]
    return grp


@st.cache_data(show_spinner=False)
def prepare_macro_matrix_data(
    season_df: pd.DataFrame,
    entity: str,
) -> pd.DataFrame:
    """Compute macro Shot Quality (expected eFG% from league zone averages) vs Shot Making (eFG% - exp_eFG%)."""
    df = season_df.copy()
    # Compute league-average eFG% (total_points / (2 * attempts)) per zone across all rows
    zone_lg_efg: dict[str, float] = {}
    for z in MACRO_ZONES:
        att_col = f"zone_{z}_attempts"
        pts_col = f"zone_{z}_total_points"
        if att_col in df.columns and pts_col in df.columns:
            tot_att = float(df[att_col].sum())
            tot_pts = float(df[pts_col].sum())
            zone_lg_efg[z] = (tot_pts / (2.0 * tot_att)) if tot_att > 0 else 0.50

    num = np.zeros(len(df), dtype=float)
    den = np.zeros(len(df), dtype=float)
    for z, lg_efg in zone_lg_efg.items():
        att = df[f"zone_{z}_attempts"].fillna(0.0).to_numpy(dtype=float)
        num += att * lg_efg
        den += att

    df["expected_efg"] = np.where(den > 0, num / den, np.nan)
    df["shot_quality"] = df["expected_efg"]
    df["pps_real"] = df["efg_percentage"]
    df["shot_making"] = df["efg_percentage"] - df["expected_efg"]
    df["volume"] = df["attempts"].fillna(0).astype(int)

    if entity == "Joueurs":
        df["label"] = df["player_name"]
    else:
        df["label"] = df["team_name"]

    out = df[df["shot_quality"].notna() & df["shot_making"].notna() & (df["volume"] > 0)].copy()
    return out[["label", "team_name", "volume", "shot_quality", "pps_real", "shot_making"]]


def _build_quadrant_figure(
    df_plot: pd.DataFrame,
    x_label: str,
    y_label: str,
    focus_label: str,
    title: str,
    ref_mode: str = "Médiane ligue",
) -> go.Figure:
    """Build 4-quadrant Plotly scatter with explicit zone annotations and Focus highlight."""
    x_ref = float(df_plot["shot_quality"].median() if ref_mode == "Médiane ligue" else df_plot["shot_quality"].mean())
    y_ref = 0.0  # PPS_real == xP (or eFG == exp_eFG) is the exact neutral Shot Making threshold

    # Assign quadrant
    def _quad(r: pd.Series) -> str:
        hi_x = r["shot_quality"] >= x_ref
        hi_y = r["shot_making"] >= y_ref
        if hi_x and hi_y:
            return "1. Système performant + Finition solide"
        if hi_x and not hi_y:
            return "2. Système performant, maladresse / malchance"
        if (not hi_x) and hi_y:
            return "3. Tirs difficiles sauvés par le talent"
        return "4. Impasse tactique"

    df_plot = df_plot.copy()
    df_plot["quadrant"] = df_plot.apply(_quad, axis=1)

    q_colors = {
        "1. Système performant + Finition solide": "#10b981",
        "2. Système performant, maladresse / malchance": "#f59e0b",
        "3. Tirs difficiles sauvés par le talent": "#38bdf8",
        "4. Impasse tactique": "#ef4444",
    }

    fig = go.Figure()

    # Quadrant background shading
    x_min, x_max = float(df_plot["shot_quality"].min()), float(df_plot["shot_quality"].max())
    y_min, y_max = float(df_plot["shot_making"].min()), float(df_plot["shot_making"].max())
    x_pad = max(0.03, (x_max - x_min) * 0.14)
    y_pad = max(0.05, (y_max - y_min) * 0.16)
    x0, x1 = x_min - x_pad, x_max + x_pad
    y0, y1 = min(y_min - y_pad, -0.05), max(y_max + y_pad, 0.05)

    shapes = [
        dict(type="rect", x0=x_ref, x1=x1, y0=y_ref, y1=y1, fillcolor="rgba(16,185,129,0.07)", line_width=0, layer="below"),
        dict(type="rect", x0=x_ref, x1=x1, y0=y0, y1=y_ref, fillcolor="rgba(245,158,11,0.07)", line_width=0, layer="below"),
        dict(type="rect", x0=x0, x1=x_ref, y0=y_ref, y1=y1, fillcolor="rgba(56,189,248,0.07)", line_width=0, layer="below"),
        dict(type="rect", x0=x0, x1=x_ref, y0=y0, y1=y_ref, fillcolor="rgba(239,68,68,0.07)", line_width=0, layer="below"),
    ]

    for q_name, color in q_colors.items():
        sub_q = df_plot[(df_plot["quadrant"] == q_name) & (df_plot["label"] != focus_label)]
        if sub_q.empty:
            continue
        sizes = np.clip(np.sqrt(sub_q["volume"].to_numpy()) * 2.6, 8, 28)
        fig.add_trace(go.Scatter(
            x=sub_q["shot_quality"],
            y=sub_q["shot_making"],
            mode="markers+text" if len(df_plot) <= 25 else "markers",
            name=q_name,
            text=sub_q["label"] if len(df_plot) <= 25 else None,
            textposition="top center",
            textfont=dict(size=9.5, color="#cbd5e1"),
            marker=dict(size=sizes, color=color, opacity=0.82, line=dict(width=1, color="#0f172a")),
            customdata=np.stack([sub_q["label"], sub_q["team_name"], sub_q["volume"], sub_q["pps_real"]], axis=1),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                "Volume : %{customdata[2]} tirs<br>"
                f"{x_label} : %{{x:.3f}}<br>"
                "Réel : %{customdata[3]:.3f}<br>"
                f"{y_label} : %{{y:+.3f}}<extra></extra>"
            ),
        ))

    # Highlighted Focus point
    if focus_label != "Aucun":
        foc = df_plot[df_plot["label"] == focus_label]
        if not foc.empty:
            fig.add_trace(go.Scatter(
                x=foc["shot_quality"],
                y=foc["shot_making"],
                mode="markers+text",
                name=f"Focus : {focus_label}",
                text=foc["label"],
                textposition="top center",
                textfont=dict(size=12, color="#fde047", family="Arial Black"),
                marker=dict(size=19, color="#fde047", symbol="star", line=dict(width=1.8, color="#0f172a")),
                customdata=np.stack([foc["label"], foc["team_name"], foc["volume"], foc["pps_real"]], axis=1),
                hovertemplate=(
                    "<b>★ %{customdata[0]}</b> (%{customdata[1]})<br>"
                    "Volume : %{customdata[2]} tirs<br>"
                    f"{x_label} : %{{x:.3f}}<br>"
                    "Réel : %{customdata[3]:.3f}<br>"
                    f"{y_label} : %{{y:+.3f}}<extra></extra>"
                ),
            ))

    fig.add_vline(x=x_ref, line_dash="dash", line_color="#94a3b8", line_width=1.3)
    fig.add_hline(y=y_ref, line_dash="dash", line_color="#94a3b8", line_width=1.3)

    annotations = [
        dict(x=x1 - x_pad * 0.1, y=y1 - y_pad * 0.1, text="<b>1. Système performant + Finition solide</b>", showarrow=False, xanchor="right", yanchor="top", font=dict(color="#34d399", size=11)),
        dict(x=x1 - x_pad * 0.1, y=y0 + y_pad * 0.1, text="<b>2. Système performant, maladresse / malchance</b>", showarrow=False, xanchor="right", yanchor="bottom", font=dict(color="#fbbf24", size=11)),
        dict(x=x0 + x_pad * 0.1, y=y1 - y_pad * 0.1, text="<b>3. Tirs difficiles sauvés par le talent</b>", showarrow=False, xanchor="left", yanchor="top", font=dict(color="#38bdf8", size=11)),
        dict(x=x0 + x_pad * 0.1, y=y0 + y_pad * 0.1, text="<b>4. Impasse tactique</b>", showarrow=False, xanchor="left", yanchor="bottom", font=dict(color="#f87171", size=11)),
    ]

    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=600,
        xaxis=dict(title=x_label, range=[x0, x1]),
        yaxis=dict(title=y_label, range=[y0, y1]),
        shapes=shapes,
        annotations=annotations,
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=55, b=80),
    )
    return fig


def render_shot_quality_matrix_tab(
    df_delayed: pd.DataFrame,
    season_players: pd.DataFrame,
    season_teams: pd.DataFrame,
    rosters: pd.DataFrame,
    matches: pd.DataFrame,
) -> None:
    """Render Tab 5 UI."""
    st.subheader("Matrice Création Tactique (Shot Quality) vs Adresse Individuelle (Shot Making)")
    st.caption(
        "Dissocie la qualité des situations créées par le système d'écran (`xP` ou `eFG% attendu`) "
        "de l'adresse pure des tireurs (`PPS réel − xP` ou `eFG% réel − eFG% attendu`)."
    )
    with st.expander("Comment interpréter cette vue ?", expanded=False):
        st.markdown(
            "- **Biais de sélection & `ΔxP`** : un joueur ou une équipe peut afficher un `PPS` élevé simplement grâce à une adresse "
            "exceptionnelle sur des tirs difficiles (Quadrant 3), ou au contraire sous-performer malgré d'excellents tirs créés "
            "par les écrans (Quadrant 2 — *sur-performeur tactique*).\n"
            "- **Actionnable** : croisez le `xP` (axe X) et le `ΔxP` moyen (infobulle/tableau) avec l'adresse (`PPS − xP`, axe Y) "
            "avant de conclure à l'efficacité d'un système."
        )

    c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.1, 1.1])
    with c1:
        scope = st.selectbox(
            "Périmètre d'analyse",
            ["Tracking 25 fps (10 matchs — après écran)", "Saison complète (293 matchs — SQ macro)"],
            key="tab5_scope",
        )
    with c2:
        entity = st.radio("Entité", ["Équipes", "Joueurs"], horizontal=True, key="tab5_entity")
    with c3:
        is_micro = scope.startswith("Tracking")
        role_choice = st.selectbox(
            "Rôle après écran",
            list(ROLE_LABELS.keys()),
            disabled=not is_micro,
            key="tab5_role",
        )
    with c4:
        ref_mode = st.selectbox("Ligne de référence X", ["Médiane ligue", "Moyenne ligue"], key="tab5_ref")

    if is_micro:
        df_m = prepare_micro_matrix_data(
            df_delayed=df_delayed,
            rosters=rosters,
            matches=matches,
            entity=entity,
            role_filter=ROLE_LABELS[role_choice],
        )
        x_label = "Création Tactique (xP moyen après écran)"
        y_label = "Adresse / Finition (PPS réel − xP)"
        default_min = 15 if entity == "Équipes" else 8
    else:
        src_df = season_players if entity == "Joueurs" else season_teams
        df_m = prepare_macro_matrix_data(src_df, entity=entity)
        x_label = "Création Tactique (eFG% attendu par zone)"
        y_label = "Adresse / Finition (eFG% réel − eFG% attendu)"
        default_min = 500 if entity == "Équipes" else 80

    if df_m.empty:
        st.warning("Aucune donnée disponible pour cette combinaison de filtres.")
        return

    max_vol = int(df_m["volume"].max())
    s1, s2 = st.columns([1.2, 1.2])
    with s1:
        min_vol = st.slider(
            "Volume minimum de tirs (FGA)",
            min_value=1,
            max_value=max(2, max_vol),
            value=min(default_min, max(1, max_vol)),
            key="tab5_min_vol",
        )
    df_filt = df_m[df_m["volume"] >= min_vol].copy()

    with s2:
        focus_opts = ["Aucun"] + sorted(df_filt["label"].unique().tolist())
        focus_label = st.selectbox("Focus (mettre en évidence)", options=focus_opts, key="tab5_focus")

    if df_filt.empty:
        st.warning("Aucune entité ne dépasse le volume minimum sélectionné.")
        return

    fig = _build_quadrant_figure(
        df_plot=df_filt,
        x_label=x_label,
        y_label=y_label,
        focus_label=focus_label,
        title=f"Matrice 4 Quadrants — {entity} ({'10 matchs 25 fps' if is_micro else '293 matchs saison'})",
        ref_mode=ref_mode,
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Tableau détaillé des entités filtrées"):
        show_cols = ["label", "team_name", "volume", "shot_quality", "pps_real", "shot_making"]
        st.dataframe(
            df_filt[show_cols].sort_values("shot_making", ascending=False).style.format({
                "shot_quality": "{:.3f}",
                "pps_real": "{:.3f}",
                "shot_making": "{:+.3f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
