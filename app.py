import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson

st.set_page_config(page_title="Value Betting Dashboard", layout="wide")

st.title("⚽ Value Betting Dashboard")

df = pd.read_csv("matches.csv")

league_avg_home_goals = df['FTHG'].mean()
league_avg_away_goals = df['FTAG'].mean()

teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).unique()
team_stats = {}

for team in teams:
    home_games = df[df['HomeTeam'] == team]
    away_games = df[df['AwayTeam'] == team]

    attack = home_games['FTHG'].mean() / league_avg_home_goals
    defense = away_games['FTAG'].mean() / league_avg_away_goals

    team_stats[team] = {"attack": attack, "defense": defense}

def predict(home, away):
    λ_home = team_stats[home]["attack"] * team_stats[away]["defense"] * league_avg_home_goals
    λ_away = team_stats[away]["attack"] * team_stats[home]["defense"] * league_avg_away_goals

    max_goals = 5
    home_probs = [poisson.pmf(i, λ_home) for i in range(max_goals)]
    away_probs = [poisson.pmf(i, λ_away) for i in range(max_goals)]

    home_win, draw, away_win = 0, 0, 0

    for i in range(max_goals):
        for j in range(max_goals):
            p = home_probs[i] * away_probs[j]
            if i > j:
                home_win += p
            elif i == j:
                draw += p
            else:
                away_win += p

    return home_win, draw, away_win

threshold = st.slider("Value Threshold (%)", 0.0, 10.0, 3.0) / 100

rows = []

for _, row in df.iterrows():
    home, away = row['HomeTeam'], row['AwayTeam']
    odds_home, odds_draw, odds_away = row['B365H'], row['B365D'], row['B365A']

    p_home, p_draw, p_away = predict(home, away)

    implied_home = 1 / odds_home
    implied_draw = 1 / odds_draw
    implied_away = 1 / odds_away

    rows.append({
        "Match": f"{home} vs {away}",
        "Home %": round(p_home * 100, 2),
        "Draw %": round(p_draw * 100, 2),
        "Away %": round(p_away * 100, 2),
        "Odds H": odds_home,
        "Odds D": odds_draw,
        "Odds A": odds_away,
        "Value H": round((p_home - implied_home) * 100, 2),
        "Value D": round((p_draw - implied_draw) * 100, 2),
        "Value A": round((p_away - implied_away) * 100, 2),
    })

results = pd.DataFrame(rows)
results["Best Value"] = results[["Value H","Value D","Value A"]].max(axis=1)
results = results.sort_values("Best Value", ascending=False)

st.dataframe(results)
