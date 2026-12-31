"""
app.py — Tennis Analytics Dashboard
-----------------------------------
Run with: streamlit run app.py
"""

import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from data import load_matches
from features import build_state
from model import (
    load_data, 
    predict_match, 
    train_and_select, 
    explain_prediction
)

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "matches.csv")
GREEN, RED = "#2ecc71", "#e74c3c"

st.set_page_config(page_title="Tennis Analytics", page_icon="🎾", layout="wide")


# Streamlit >= 1.50 uses width="stretch"; older versions use use_container_width=True.
def _version_tuple(v):
    parts = []
    for p in v.split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


STRETCH = (
    {"width": "stretch"}
    if _version_tuple(st.__version__) >= (1, 50)
    else {"use_container_width": True}
)


# ── Data & model ─────────────────────────────────────────────────────────────
@st.cache_data
def get_matches() -> pd.DataFrame:
    return load_matches(DATA_PATH)


@st.cache_resource
def get_model():
    X, y, groups, dates = load_data(DATA_PATH)
    return train_and_select(X, y, groups, dates)


try:
    raw_df = get_matches()
except (FileNotFoundError, ValueError) as err:
    st.error(f"Could not load match data: {err}")
    st.stop()

players = sorted(set(raw_df["winner_name"]).union(raw_df["loser_name"]))
surfaces = sorted(raw_df["surface"].unique())

if len(players) < 2:
    st.error("The dataset needs at least two players.")
    st.stop()

model, model_name, model_results = get_model()

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("🎾 Tennis Analytics")
page = st.sidebar.radio(
    "Navigate",
    ["Player Stats", "Head-to-Head", "Predict a Match", "Model Performance", "Data Explorer"],
)
st.sidebar.caption(f"{len(raw_df)} matches · {len(players)} players")


# ═════════════════════════════════════════════════════════════════════════════
# Player Stats
# ═════════════════════════════════════════════════════════════════════════════
if page == "Player Stats":
    st.title("Player Statistics")
    player = st.selectbox("Select a player", players)

    won = raw_df[raw_df["winner_name"] == player]
    lost = raw_df[raw_df["loser_name"] == player]
    total = len(won) + len(lost)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Wins", len(won))
    c2.metric("Losses", len(lost))
    c3.metric("Win Rate", f"{len(won) / total:.0%}" if total else "—")
    c4.metric("Matches", total)
    st.divider()

    st.subheader("Record by Surface")
    surf_df = pd.DataFrame(
        {
            "Surface": surfaces,
            "Wins": [(won["surface"] == s).sum() for s in surfaces],
            "Losses": [(lost["surface"] == s).sum() for s in surfaces],
        }
    )
    fig = px.bar(
        surf_df, x="Surface", y=["Wins", "Losses"], barmode="group",
        color_discrete_map={"Wins": GREEN, "Losses": RED},
        title=f"{player} — Wins & Losses by Surface",
    )
    fig.update_layout(yaxis_title="Matches", legend_title_text="")
    st.plotly_chart(fig, **STRETCH)

    ##Look at recent form
    st.divider()
    st.subheader("Recent Form")

    recent_count = st.selectbox(
        "Number of recent matches",
        [5, 10, 20],
        index=0
    )

    # Create a match history containing only this player's matches.
    player_matches = raw_df.reset_index(names="source_order")

    player_matches = player_matches[
        (player_matches["winner_name"] == player)
        | (player_matches["loser_name"] == player)
    ].copy()

    # Identify the result and opponent from the player's perspective.
    player_matches["Result"] = "L"

    player_matches.loc[
        player_matches["winner_name"] == player,
        "Result"
    ] = "W"

    player_matches["Opponent"] = player_matches["winner_name"].where(
        player_matches["loser_name"] == player,
        player_matches["loser_name"]
    )

    # Convert tournament dates into actual pandas dates.
    player_matches["Date"] = pd.to_datetime(
        player_matches["tourney_date"].astype(str),
        format="mixed",
        errors="coerce"
    )

    # Give each tournament round an ordering value.
    round_order = {
        "Round Robin": 0,
        "1st Round": 1,
        "2nd Round": 2,
        "3rd Round": 3,
        "4th Round": 4,
        "Quarterfinals": 5,
        "Semifinals": 6,
        "Finals": 7
    }

    player_matches["round_order"] = (
        player_matches["round"].map(round_order).fillna(0)
    )

    # Sort from oldest to newest.
    player_matches = player_matches.sort_values(
        ["tourney_date", "round_order", "source_order"],
        kind="stable"
    )

    # Select the most recent matches.
    recent = player_matches.tail(recent_count).copy()

    if len(recent) == 0:
        st.info("No match history available.")
    else:
        recent_wins = (recent["Result"] == "W").sum()
        recent_losses = (recent["Result"] == "L").sum()
        recent_win_rate = recent_wins / len(recent)

        # Display recent performance metrics.
        c1, c2, c3 = st.columns(3)

        c1.metric("Recent Wins", recent_wins)
        c2.metric("Recent Losses", recent_losses)
        c3.metric("Recent Win Rate", f"{recent_win_rate:.1%}")

        # Prepare data for the chart.
        recent["Match"] = range(1, len(recent) + 1)
        recent["Win"] = (recent["Result"] == "W").astype(int)

        fig_recent = px.bar(
            recent,
            x="Match",
            y="Win",
            color="Result",
            color_discrete_map={
                "W": GREEN,
                "L": RED
            },
            hover_data=[
                "Opponent",
                "tourney_name",
                "round",
                "surface",
                "score"
            ],
            title=f"{player} — Recent Match Results"
        )

        fig_recent.update_layout(
            yaxis=dict(
                tickmode="array",
                tickvals=[0, 1],
                ticktext=["Loss", "Win"],
                range=[0, 1.1]
            ),
            showlegend=False
        )

        st.plotly_chart(fig_recent, **STRETCH)

        # Display recent match history.
        st.dataframe(
            recent[
                [
                    "Date",
                    "Result",
                    "Opponent",
                    "tourney_name",
                    "round",
                    "surface",
                    "score"
                ]
            ].rename(columns={
                "tourney_name": "Tournament",
                "round": "Round",
                "surface": "Surface",
                "score": "Score"
            }),
            hide_index=True,
            **STRETCH
        )

    st.caption(
        "Match ordering uses tournament dates and round information. "
        "Exact match dates are not available in this dataset."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Beaten")
        beaten = won["loser_name"].value_counts().reset_index()
        beaten.columns = ["Opponent", "Times"]
        st.dataframe(beaten, hide_index=True, **STRETCH)
    with col_b:
        st.subheader("Lost To")
        lost_to = lost["winner_name"].value_counts().reset_index()
        lost_to.columns = ["Opponent", "Times"]
        st.dataframe(lost_to, hide_index=True, **STRETCH)


# ═════════════════════════════════════════════════════════════════════════════
# Head-to-Head
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Head-to-Head":
    st.title("Head-to-Head")
    col1, col2 = st.columns(2)
    p1 = col1.selectbox("Player A", players, index=0)
    p2 = col2.selectbox("Player B", players, index=1)

    if p1 == p2:
        st.warning("Select two different players.")
        st.stop()

    h2h = raw_df[
        ((raw_df["winner_name"] == p1) & (raw_df["loser_name"] == p2))
        | ((raw_df["winner_name"] == p2) & (raw_df["loser_name"] == p1))
    ]
    p1_wins = int((h2h["winner_name"] == p1).sum())
    p2_wins = int((h2h["winner_name"] == p2).sum())

    st.subheader(f"{p1} vs {p2}")
    if p1_wins + p2_wins == 0:
        st.info("These two players have not met in this dataset.")
        st.stop()

    c1, c2, c3 = st.columns([2, 1, 2])
    c1.metric(p1, f"{p1_wins} wins")
    c2.markdown("<div style='text-align:center;padding-top:28px'>vs</div>", unsafe_allow_html=True)
    c3.metric(p2, f"{p2_wins} wins")

    fig = go.Figure(
        go.Bar(x=[p1_wins, p2_wins], y=[p1, p2], orientation="h",
               marker_color=[GREEN, RED], text=[p1_wins, p2_wins], textposition="inside")
    )
    fig.update_layout(title="Head-to-Head Record", xaxis_title="Wins", showlegend=False, height=220)
    st.plotly_chart(fig, **STRETCH)

    st.subheader("By Surface")
    rows = [
        {"Surface": s,
         f"{p1} Wins": int(((h2h["surface"] == s) & (h2h["winner_name"] == p1)).sum()),
         f"{p2} Wins": int(((h2h["surface"] == s) & (h2h["winner_name"] == p2)).sum())}
        for s in surfaces
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)

    # ── Match History ─────────────────────────────────────────────────────
    st.divider()
    st.subheader("Match History")

    # Create a separate copy of the head-to-head matches.
    h2h_history = h2h.reset_index(drop=True).copy()
    h2h_history["source_order"] = range(len(h2h_history))

    # Convert tournament dates, supporting both date formats.
    h2h_history["Date"] = pd.to_datetime(
        h2h_history["tourney_date"].astype(str),
        format="mixed",
        errors="coerce"
    )

    # Assign an order to tournament rounds.
    round_order = {
        "Round Robin": 0,
        "1st Round": 1,
        "2nd Round": 2,
        "3rd Round": 3,
        "4th Round": 4,
        "Quarterfinals": 5,
        "Semifinals": 6,
        "The Final": 7
    }

    h2h_history["round_order"] = (
        h2h_history["round"].map(round_order).fillna(0)
    )

    # Sort matches from oldest to newest.
    h2h_history = h2h_history.sort_values(
        ["tourney_date", "round_order", "source_order"],
        kind="stable"
    ).reset_index(drop=True)

    # Number the matches chronologically.
    h2h_history["Match"] = range(1, len(h2h_history) + 1)

    # Calculate each player's cumulative wins.
    h2h_history[f"{p1} Wins"] = (
        h2h_history["winner_name"] == p1
    ).cumsum()

    h2h_history[f"{p2} Wins"] = (
        h2h_history["winner_name"] == p2
    ).cumsum()

    # Create the cumulative record chart.
    fig_history = go.Figure()

    fig_history.add_trace(
        go.Scatter(
            x=h2h_history["Match"],
            y=h2h_history[f"{p1} Wins"],
            mode="lines+markers",
            name=p1,
            line=dict(color=GREEN, width=3)
        )
    )

    fig_history.add_trace(
        go.Scatter(
            x=h2h_history["Match"],
            y=h2h_history[f"{p2} Wins"],
            mode="lines+markers",
            name=p2,
            line=dict(color=RED, width=3)
        )
    )

    fig_history.update_layout(
        title="How the Head-to-Head Record Has Developed",
        xaxis_title="Match Number (Oldest to Newest)",
        yaxis_title="Cumulative Wins",
        hovermode="x unified"
    )

    st.plotly_chart(fig_history, **STRETCH)

    # Display the actual match results.
    history_display = h2h_history[
        [
            "Date",
            "tourney_name",
            "round",
            "surface",
            "winner_name",
            "score"
        ]
    ].rename(columns={
        "tourney_name": "Tournament",
        "round": "Round",
        "surface": "Surface",
        "winner_name": "Winner",
        "score": "Score"
    })

    st.dataframe(
        history_display,
        hide_index=True,
        **STRETCH
    )

    st.caption(
        "Matches are ordered using tournament dates and round information. "
        "Exact match dates are not available in this dataset."
    )

    
    # ── Surface Performance ───────────────────────────────────────────────
    st.divider()
    st.subheader("Surface Performance")

    surface_rows = []

    for s in surfaces:
        surface_matches = h2h[h2h["surface"] == s]

        total = len(surface_matches)

        p1_surface_wins = int(
            (surface_matches["winner_name"] == p1).sum()
        )

        p2_surface_wins = int(
            (surface_matches["winner_name"] == p2).sum()
        )

        surface_rows.append({
            "Surface": s,
            f"{p1} Wins": p1_surface_wins,
            f"{p2} Wins": p2_surface_wins,
            "Total Matches": total,
            f"{p1} Win Rate": (
                f"{p1_surface_wins / total:.1%}" if total else "—"
            ),
            f"{p2} Win Rate": (
                f"{p2_surface_wins / total:.1%}" if total else "—"
            )
        })

    surface_comparison = pd.DataFrame(surface_rows)

    st.dataframe(
        surface_comparison,
        hide_index=True,
        **STRETCH
    )

    # ── Recent Meetings ───────────────────────────────────────────────────
    st.divider()
    st.subheader("Recent Meetings")

    recent_h2h = h2h_history.tail(5).copy()

    recent_p1_wins = int(
        (recent_h2h["winner_name"] == p1).sum()
    )

    recent_p2_wins = int(
        (recent_h2h["winner_name"] == p2).sum()
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Recent Meetings", len(recent_h2h))
    c2.metric(f"{p1} Wins", recent_p1_wins)
    c3.metric(f"{p2} Wins", recent_p2_wins)

    recent_display = recent_h2h[
        [
            "Date",
            "tourney_name",
            "round",
            "surface",
            "winner_name",
            "score"
        ]
    ].rename(columns={
        "tourney_name": "Tournament",
        "round": "Round",
        "surface": "Surface",
        "winner_name": "Winner",
        "score": "Score"
    })

    st.dataframe(
        recent_display,
        hide_index=True,
        **STRETCH
    )


# ═════════════════════════════════════════════════════════════════════════════
# Predict a Match
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Predict a Match":
    st.title("🔮 Match Predictor")
    st.write("Select two players and a surface " 
    "to estimate their chances of winning based on historical performance.")


    st.divider()

    # ── Prediction Inputs ─────────────────────────────────────────────────
    st.subheader("Match Setup")

    col1, col2, col3 = st.columns(3)

    player_a = col1.selectbox("Player A", players, index=0)
    player_b = col2.selectbox("Player B", players, index=1)
    surface = col3.selectbox("Surface", surfaces)

    prediction_date = st.date_input(
        "Prediction Date",
        value=pd.Timestamp.today().date()
    )

    if player_a == player_b:
        st.warning("Please select two different players.")
        st.stop()

    st.divider()

    # ── Run Prediction ────────────────────────────────────────────────────
    if st.button("Predict Match", type="primary"):

        try:
            with st.spinner("Analyzing historical match data..."):
                result = predict_match(
                    model,
                    raw_df,
                    player_a,
                    player_b,
                    surface,
                    prediction_date
                )
                explanation, _, _ = explain_prediction(
                model,
                raw_df,
                player_a,
                player_b,
                surface,
                prediction_date
                )

            a_prob = result["player_a_prob"]
            b_prob = result["player_b_prob"]
            winner = result["predicted_winner"]

            # Validate returned probabilities.
            if not (
                0 <= a_prob <= 1
                and 0 <= b_prob <= 1
            ):
                raise ValueError("The model returned invalid probabilities.")

            if abs(a_prob + b_prob - 1) > 0.001:
                raise ValueError("The predicted probabilities do not sum to 100%.")

        except Exception as err:
            st.error(f"Could not generate prediction: {err}")

        else:
            # ── Prediction Result ─────────────────────────────────────────
            st.subheader("Prediction Result")

            st.success(f"🏆 Model favors: {winner}")

            c1, c2 = st.columns(2)

            c1.metric(
                f"{player_a} Win Probability",
                f"{a_prob:.1%}"
            )

            c2.metric(
                f"{player_b} Win Probability",
                f"{b_prob:.1%}"
            )

            # ── Probability Chart ─────────────────────────────────────────
            fig = go.Figure(
                go.Bar(
                    x=[a_prob, b_prob],
                    y=[player_a, player_b],
                    orientation="h",
                    marker_color=[
                        GREEN if player_a == winner else RED,
                        GREEN if player_b == winner else RED
                    ],
                    text=[f"{a_prob:.1%}", f"{b_prob:.1%}"],
                    textposition="inside"
                )
            )

            fig.update_layout(
                title=f"Estimated Win Probabilities — {surface}",
                xaxis=dict(
                    title="Probability",
                    range=[0, 1],
                    tickformat=".0%"
                ),
                yaxis_title="Player",
                showlegend=False,
                height=250
            )

            st.plotly_chart(fig, **STRETCH)

            # ── Historical Data Context ───────────────────────────────────
            historical_matches = raw_df[
                raw_df["tourney_date"] < pd.Timestamp(prediction_date)
            ]

            st.caption(
                f"Prediction based on {len(historical_matches):,} "
                f"historical matches available before "
                f"{prediction_date.strftime('%B %d, %Y')}."
            )

            # ── Prediction Explanation ────────────────────────────────────
            with st.expander("📐 Understand this prediction"):

                state = build_state(historical_matches)

                feat_df = pd.DataFrame({
                    "Feature": [
                        "Overall win rate",
                        f"Win rate ({surface})",
                        "Head-to-head rate"
                    ],
                    player_a: [
                        f"{state.win_rate(player_a):.1%}",
                        f"{state.surface_rate(player_a, surface):.1%}",
                        f"{state.h2h_rate(player_a, player_b):.1%}"
                    ],
                    player_b: [
                        f"{state.win_rate(player_b):.1%}",
                        f"{state.surface_rate(player_b, surface):.1%}",
                        f"{state.h2h_rate(player_b, player_a):.1%}"
                    ]
                })

                st.write(
                    "The following statistics provide context for the "
                    "model's prediction:"
                )

                st.dataframe(
                    feat_df,
                    hide_index=True,
                    **STRETCH
                )

                st.divider()

                st.subheader("What Influenced the Prediction?")

                st.write(
                    "The table below shows how the predicted probability changes "
                    "when each feature is individually neutralized."
                )

                display_explanation = explanation.copy()

                display_explanation["Change (percentage points)"] = (
                    display_explanation["Change (percentage points)"].map(
                        lambda x: f"{x:+.2f} pp"
                    )
                )

                st.dataframe(
                    display_explanation,
                    hide_index=True,
                    **STRETCH
                )

                st.caption(
                    "A positive change means the original feature information "
                    "increased Player A's predicted probability. A negative change "
                    "means it decreased Player A's probability. These are individual "
                    "sensitivity tests, not causal effects. Features may overlap, "
                    "so their changes should not be added together."
                )

                st.caption(
                    f"Model used: {model_name}. "
                    "These statistics are contextual features, not separate "
                    "predictions or proof of which feature caused the result. "
                    "Rates are smoothed toward 50% when historical data is limited."
                )

# ═════════════════════════════════════════════════════════════════════════════
# Model Performance
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Model Performance":
    st.title("Model Performance")
    st.write(
        "Models are compared using chronological cross-validation. "
        "Both perspectives of each match stay in the same fold, and "
        "features are calculated using only results available before "
        "each match date."
    )
    st.metric("Selected model", model_name)

    shown = model_results.copy()
    shown["Accuracy"] = shown["Accuracy"].map("{:.1%}".format)
    shown["Accuracy ±"] = shown["Accuracy ±"].map("{:.1%}".format)
    shown["Log loss"] = shown["Log loss"].map("{:.3f}".format)
    shown["Log loss ±"] = shown["Log loss ±"].map("{:.3f}".format)
    st.dataframe(shown, hide_index=True, **STRETCH)

    st.caption("A coin flip scores 50% accuracy and a log loss of 0.693. Lower log loss is better.")
    if len(raw_df) < 200:
        st.warning(
            f"Only {len(raw_df)} matches are loaded, so these estimates are very noisy. "
            "Add more match data (see the README) for meaningful results."
        )


# ═════════════════════════════════════════════════════════════════════════════
# Data Explorer
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Data Explorer":
    st.title("Match Data")
    col1, col2 = st.columns(2)
    filter_player = col1.multiselect("Filter by player", players)
    filter_surface = col2.multiselect("Filter by surface", surfaces)

    filtered = raw_df
    if filter_player:
        filtered = filtered[
            filtered["winner_name"].isin(filter_player) | filtered["loser_name"].isin(filter_player)
        ]
    if filter_surface:
        filtered = filtered[filtered["surface"].isin(filter_surface)]

    st.metric("Matches shown", len(filtered))
    st.dataframe(filtered, **STRETCH, hide_index=True)
    st.download_button("Download filtered data (CSV)", filtered.to_csv(index=False),
                       file_name="matches_filtered.csv", mime="text/csv")

    if len(filtered):
        st.subheader("Surface Distribution")
        fig = px.pie(filtered, names="surface", title="Matches by Surface",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, **STRETCH)
    else:
        st.info("No matches for the selected filters.")
