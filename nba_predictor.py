#!/usr/bin/env python3
"""
NBA Game Winner Predictor
=========================
Pulls NBA box scores for the 2025-26 season using nba_api (free, no key needed),
then from game N onward, asks an LLM to predict each game's winner based solely
on the two teams' prior box score history. Evaluates accuracy vs. actual results.

Usage:
    pip install nba_api openai pandas
    export OPENAI_API_KEY="sk-..."
    python nba_predictor.py

Settings are at the top of this file or can be overridden with env vars.
"""

import json
import os
import pickle
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI
from nba_api.stats.endpoints import leaguegamelog


# ============================================================
# CONFIGURATION — change these to adjust behavior
# ============================================================

# NBA season string
SEASON = os.getenv("NBA_SEASON", "2025-26")

# Both teams must have played at least this many games before we predict
MIN_GAMES_HISTORY = int(os.getenv("MIN_GAMES_HISTORY", "10"))

# How many qualifying games to evaluate. 0 = all games (full season).
# Default is 50 for a quick test run. Set NUM_GAMES_TO_PREDICT=0 to run everything.
NUM_GAMES_TO_PREDICT = int(os.getenv("NUM_GAMES_TO_PREDICT", "50"))

# OpenAI model to use
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Seconds to sleep between nba_api calls (avoid rate limiting / IP ban)
REQUEST_DELAY = float(os.getenv("REQUEST_DELAY", "1.5"))

# Local cache file for the season game log (avoids re-fetching every run)
CACHE_FILE = os.getenv("CACHE_FILE", f"nba_game_log_{SEASON.replace('-', '_')}.pkl")

# Output file for prediction results
RESULTS_FILE = os.getenv("RESULTS_FILE", f"predictions_{SEASON.replace('-', '_')}.json")


# ============================================================
# DATA FETCHING
# ============================================================

def fetch_season_game_log(season: str, cache_file: str, force_refresh: bool = False) -> pd.DataFrame:
    """
    Fetch all team-level game logs for the season from stats.nba.com.
    Results are cached locally as a pickle file.

    Each row is one team's performance in one game:
      GAME_ID, GAME_DATE, TEAM_ABBREVIATION, MATCHUP, WL,
      PTS, REB, AST, STL, BLK, TOV, FG_PCT, FG3_PCT, FT_PCT, PLUS_MINUS, ...
    """
    cache_path = Path(cache_file)

    if cache_path.exists() and not force_refresh:
        print(f"[cache] Loading season data from {cache_file}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    print(f"[nba_api] Fetching {season} Regular Season game log (this may take a moment)...")
    log = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="T",   # T = team rows (not player rows)
        league_id="00",
    )
    time.sleep(REQUEST_DELAY)

    df = log.get_data_frames()[0]
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df = df.sort_values("GAME_DATE").reset_index(drop=True)

    with open(cache_path, "wb") as f:
        pickle.dump(df, f)

    print(f"[nba_api] Fetched {len(df)} team-game records for {season}")
    return df


def build_matchup_list(df: pd.DataFrame) -> list[dict]:
    """
    Build a chronological list of unique games (matchups) from the game log.
    Each game appears twice in the log (once per team), so we deduplicate by GAME_ID.

    Returns a list of dicts:
        game_id, date, home_team, away_team,
        home_pts, away_pts, winner (team abbreviation)
    """
    matchups = []
    seen_game_ids: set[str] = set()

    for _, row in df.sort_values("GAME_DATE").iterrows():
        gid = row["GAME_ID"]
        if gid in seen_game_ids:
            continue
        seen_game_ids.add(gid)

        game_rows = df[df["GAME_ID"] == gid]
        if len(game_rows) != 2:
            # In-progress or postponed games may have incomplete data
            continue

        # Identify home vs. away from the MATCHUP column:
        #   Home team row:  "LAL vs. GSW"
        #   Away team row:  "GSW @ LAL"
        # A handful of neutral-site or mislabeled games have both rows as "@".
        # In those cases, treat the first row as home (arbitrary but safe to skip anyway).
        home_candidates = game_rows[game_rows["MATCHUP"].str.contains(" vs. ")]
        away_candidates = game_rows[game_rows["MATCHUP"].str.contains(" @ ")]

        if len(home_candidates) > 0 and len(away_candidates) > 0:
            home_row = home_candidates.iloc[0]
            away_row = away_candidates.iloc[0]
        elif len(away_candidates) == 2:
            # Both rows show "@" — neutral-site or data quirk; pick arbitrarily
            home_row = game_rows.iloc[0]
            away_row = game_rows.iloc[1]
        else:
            continue  # Can't determine teams, skip

        winner = (
            home_row["TEAM_ABBREVIATION"]
            if home_row["WL"] == "W"
            else away_row["TEAM_ABBREVIATION"]
            if away_row["WL"] == "W"
            else None  # game not yet completed
        )

        matchups.append({
            "game_id": gid,
            "date": home_row["GAME_DATE"],
            "home_team": home_row["TEAM_ABBREVIATION"],
            "away_team": away_row["TEAM_ABBREVIATION"],
            "home_pts": int(home_row["PTS"]) if pd.notna(home_row["PTS"]) else None,
            "away_pts": int(away_row["PTS"]) if pd.notna(away_row["PTS"]) else None,
            "winner": winner,
        })

    return sorted(matchups, key=lambda x: x["date"])


def get_team_history_before(df: pd.DataFrame, team: str, before_date: pd.Timestamp) -> pd.DataFrame:
    """Return all completed games for `team` played strictly before `before_date`."""
    mask = (df["TEAM_ABBREVIATION"] == team) & (df["GAME_DATE"] < before_date) & df["WL"].notna()
    return df[mask].sort_values("GAME_DATE").reset_index(drop=True)


# ============================================================
# PROMPT FORMATTING
# ============================================================

def format_team_history(team_abbr: str, history: pd.DataFrame, is_home: bool) -> str:
    """
    Format a team's game log into a readable table for the LLM prompt.
    Includes a per-game breakdown and season averages.
    """
    role = "HOME" if is_home else "AWAY"
    if len(history) == 0:
        return f"{team_abbr} ({role}): No games played yet this season.\n"

    wins = (history["WL"] == "W").sum()
    losses = (history["WL"] == "L").sum()

    lines = [
        f"--- {team_abbr} ({role}) | Record: {wins}W-{losses}L | {len(history)} games played ---",
        f"{'Date':<8}  {'Matchup':<22}  {'W/L':<3}  {'PTS':>4}  {'REB':>4}  {'AST':>4}  "
        f"{'STL':>4}  {'BLK':>4}  {'TOV':>4}  {'FG%':>6}  {'3P%':>6}  {'FT%':>6}  {'+/-':>5}",
        "-" * 100,
    ]

    for _, row in history.iterrows():
        date_str = row["GAME_DATE"].strftime("%m/%d")
        matchup = row["MATCHUP"]
        wl = row["WL"]

        def fmt_int(val):
            return str(int(val)) if pd.notna(val) else "-"

        def fmt_pct(val):
            return f"{val*100:.1f}" if pd.notna(val) else "  -  "

        def fmt_pm(val):
            return f"{int(val):+d}" if pd.notna(val) else "  -  "

        lines.append(
            f"{date_str:<8}  {matchup:<22}  {wl:<3}  "
            f"{fmt_int(row.get('PTS')):>4}  {fmt_int(row.get('REB')):>4}  "
            f"{fmt_int(row.get('AST')):>4}  {fmt_int(row.get('STL')):>4}  "
            f"{fmt_int(row.get('BLK')):>4}  {fmt_int(row.get('TOV')):>4}  "
            f"{fmt_pct(row.get('FG_PCT')):>6}  {fmt_pct(row.get('FG3_PCT')):>6}  "
            f"{fmt_pct(row.get('FT_PCT')):>6}  {fmt_pm(row.get('PLUS_MINUS')):>5}"
        )

    # Season averages footer
    num = lambda col: history[col].mean() if col in history.columns and history[col].notna().any() else float("nan")
    avg_pts = num("PTS")
    avg_reb = num("REB")
    avg_ast = num("AST")
    avg_stl = num("STL")
    avg_blk = num("BLK")
    avg_tov = num("TOV")
    avg_pm = num("PLUS_MINUS")
    avg_fg = num("FG_PCT")
    avg_3p = num("FG3_PCT")
    avg_ft = num("FT_PCT")

    lines.append("-" * 100)
    lines.append(
        f"{'AVERAGES':<8}  {'':<22}  {'':3}  "
        f"{avg_pts:>4.1f}  {avg_reb:>4.1f}  {avg_ast:>4.1f}  "
        f"{avg_stl:>4.1f}  {avg_blk:>4.1f}  {avg_tov:>4.1f}  "
        f"{avg_fg*100:>6.1f}  {avg_3p*100:>6.1f}  {avg_ft*100:>6.1f}  {avg_pm:>+5.1f}"
    )
    lines.append("")
    return "\n".join(lines)


def build_prompt(home_team: str, away_team: str, home_history_str: str, away_history_str: str) -> str:
    return f"""You are an NBA analyst. Below are the full box score logs for two teams for the 2025-26 NBA regular season, showing every game they have played so far this season.

Your task: Predict which team will win their upcoming head-to-head matchup.

=== TEAM BOX SCORE HISTORIES ===

{home_history_str}
{away_history_str}

=== UPCOMING GAME ===
{away_team} (away) @ {home_team} (home)

Analyze the statistical trends — offensive efficiency (points, FG%, 3P%), defensive indicators (steals, blocks, opponent turnovers), recent form (win/loss pattern), and point differential (+/-). Home court advantage may provide a slight edge.

Respond in EXACTLY this format (no other text):
WINNER: <team abbreviation>
REASON: <2-3 sentences explaining your key factors>"""


# ============================================================
# PREDICTION
# ============================================================

def predict_winner(
    client: OpenAI,
    home_team: str,
    away_team: str,
    home_history_str: str,
    away_history_str: str,
    model: str,
) -> tuple[str, str]:
    """
    Call the LLM with both teams' box score histories and parse the predicted winner.
    Returns (predicted_winner_abbreviation, reasoning).
    """
    prompt = build_prompt(home_team, away_team, home_history_str, away_history_str)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert NBA analyst. You predict game outcomes "
                    "based only on statistical performance data. Always respond "
                    "in the exact format requested."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        max_completion_tokens=300,
        temperature=0.2,  # low temp for more consistent predictions
    )

    text = response.choices[0].message.content.strip()

    winner = None
    reason = ""
    for line in text.split("\n"):
        if line.upper().startswith("WINNER:"):
            winner = line.split(":", 1)[1].strip().upper()
        elif line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()

    # Normalize: match to known team abbreviations
    if winner not in (home_team, away_team):
        # Try to salvage from free text
        if home_team in text.upper():
            winner = home_team
        elif away_team in text.upper():
            winner = away_team
        else:
            winner = "UNKNOWN"

    return winner, reason


# ============================================================
# MAIN
# ============================================================

def main():
    # --- OpenAI client ---
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "ERROR: OPENAI_API_KEY environment variable is not set.\n"
            "  export OPENAI_API_KEY='sk-...'"
        )
    client = OpenAI(api_key=api_key)

    print("=" * 60)
    print("NBA GAME WINNER PREDICTOR")
    print("=" * 60)
    print(f"  Season:              {SEASON}")
    print(f"  Min games history:   {MIN_GAMES_HISTORY}")
    print(f"  Games to evaluate:   {NUM_GAMES_TO_PREDICT if NUM_GAMES_TO_PREDICT else 'ALL'}")
    print(f"  LLM model:           {OPENAI_MODEL}")
    print(f"  Cache file:          {CACHE_FILE}")
    print(f"  Results file:        {RESULTS_FILE}")
    print()

    # --- Fetch season data ---
    df = fetch_season_game_log(SEASON, CACHE_FILE)
    matchups = build_matchup_list(df)
    completed = [m for m in matchups if m["winner"] is not None]
    print(f"[data] {len(matchups)} total games in log, {len(completed)} completed\n")

    # --- Find qualifying games: both teams must have >= MIN_GAMES_HISTORY prior games ---
    qualifying = []
    for game in completed:
        home_hist = get_team_history_before(df, game["home_team"], game["date"])
        away_hist = get_team_history_before(df, game["away_team"], game["date"])
        if len(home_hist) >= MIN_GAMES_HISTORY and len(away_hist) >= MIN_GAMES_HISTORY:
            qualifying.append((game, home_hist, away_hist))

    print(f"[filter] {len(qualifying)} games where both teams had >= {MIN_GAMES_HISTORY} prior games")

    if NUM_GAMES_TO_PREDICT:
        qualifying = qualifying[:NUM_GAMES_TO_PREDICT]
        print(f"[filter] Capped to first {len(qualifying)} qualifying games")

    if not qualifying:
        raise SystemExit(
            f"No qualifying games found. The season may not have enough games yet, "
            f"or try lowering MIN_GAMES_HISTORY (currently {MIN_GAMES_HISTORY})."
        )

    print()

    # --- Run predictions ---
    results = []
    correct = 0
    total = 0

    for idx, (game, home_hist, away_hist) in enumerate(qualifying):
        tag = f"[{idx+1:3d}/{len(qualifying)}]"
        date_str = game["date"].strftime("%Y-%m-%d")
        matchup_str = f"{game['away_team']} @ {game['home_team']}"
        actual_score = f"{game['away_pts']}-{game['home_pts']}"

        print(f"{tag} {date_str}  {matchup_str}")
        print(f"         Actual: {game['winner']} wins ({actual_score})")

        home_history_str = format_team_history(game["home_team"], home_hist, is_home=True)
        away_history_str = format_team_history(game["away_team"], away_hist, is_home=False)

        try:
            predicted, reason = predict_winner(
                client,
                game["home_team"],
                game["away_team"],
                home_history_str,
                away_history_str,
                OPENAI_MODEL,
            )
        except Exception as exc:
            print(f"         ERROR: {exc}\n")
            results.append({
                "game_id": game["game_id"],
                "date": date_str,
                "home_team": game["home_team"],
                "away_team": game["away_team"],
                "home_pts": game["home_pts"],
                "away_pts": game["away_pts"],
                "actual_winner": game["winner"],
                "predicted_winner": "ERROR",
                "correct": False,
                "reason": str(exc),
                "home_games_in_history": len(home_hist),
                "away_games_in_history": len(away_hist),
            })
            continue

        is_correct = predicted == game["winner"]
        if is_correct:
            correct += 1
        total += 1

        verdict = "✓ CORRECT" if is_correct else "✗ WRONG  "
        print(f"         Predicted: {predicted}  {verdict}")
        print(f"         Reason: {reason}\n")

        results.append({
            "game_id": game["game_id"],
            "date": date_str,
            "home_team": game["home_team"],
            "away_team": game["away_team"],
            "home_pts": game["home_pts"],
            "away_pts": game["away_pts"],
            "actual_winner": game["winner"],
            "predicted_winner": predicted,
            "correct": is_correct,
            "reason": reason,
            "home_games_in_history": len(home_hist),
            "away_games_in_history": len(away_hist),
        })

    # --- Summary ---
    home_wins = sum(
        1 for r in results
        if r.get("actual_winner") == r.get("home_team") and r.get("actual_winner") is not None
    )
    errors = sum(1 for r in results if r.get("predicted_winner") == "ERROR")

    print("=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Games evaluated:        {total}")
    print(f"  Errors (skipped):       {errors}")
    print(f"  Correct predictions:    {correct}")
    print(
        f"  LLM accuracy:           {correct/total*100:.1f}%"
        if total > 0 else "  LLM accuracy:           N/A"
    )
    print(
        f"  Baseline (home always): {home_wins/total*100:.1f}%"
        if total > 0 else "  Baseline (home always): N/A"
    )
    print()

    # --- Save results ---
    output = {
        "config": {
            "season": SEASON,
            "min_games_history": MIN_GAMES_HISTORY,
            "num_games_to_predict": NUM_GAMES_TO_PREDICT,
            "model": OPENAI_MODEL,
        },
        "summary": {
            "total_games_evaluated": total,
            "errors": errors,
            "correct_predictions": correct,
            "llm_accuracy": round(correct / total, 4) if total > 0 else None,
            "home_team_baseline": round(home_wins / total, 4) if total > 0 else None,
        },
        "predictions": results,
    }

    with open(RESULTS_FILE, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to: {RESULTS_FILE}")

    report_path = generate_report(RESULTS_FILE)
    print(f"Report saved to:  {report_path}")


# ============================================================
# REPORT GENERATION
# ============================================================

def generate_report(json_path: str) -> str:
    """
    Read a predictions JSON file and write a summary Markdown report alongside it.
    Returns the path to the generated .md file.
    """
    from collections import defaultdict
    from datetime import datetime

    with open(json_path) as f:
        data = json.load(f)

    cfg = data["config"]
    s = data["summary"]
    predictions = [p for p in data["predictions"] if p.get("predicted_winner") != "ERROR"]

    season = cfg["season"]
    model = cfg["model"]
    min_hist = cfg["min_games_history"]
    total = s["total_games_evaluated"]
    correct = s["correct_predictions"]
    errors = s.get("errors", 0)
    llm_acc = s["llm_accuracy"]
    home_base = s["home_team_baseline"]
    edge = llm_acc - home_base if llm_acc is not None and home_base is not None else None

    lines = []

    # ── Header ──────────────────────────────────────────────────────────────
    lines += [
        f"# NBA Game Winner Predictions — {season}",
        "",
        f"> **Model:** `{model}` &nbsp;|&nbsp; "
        f"**Min games history:** {min_hist} &nbsp;|&nbsp; "
        f"**Games evaluated:** {total} &nbsp;|&nbsp; "
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d')}",
        "",
    ]

    # ── Overall scorecard ────────────────────────────────────────────────────
    lines += [
        "## Overall Results",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Games evaluated | {total} |",
        f"| Errors / skipped | {errors} |",
        f"| Correct predictions | {correct} |",
        f"| **LLM accuracy** | **{llm_acc*100:.1f}%** |" if llm_acc is not None else "| LLM accuracy | N/A |",
        f"| Baseline (always pick home) | {home_base*100:.1f}% |" if home_base is not None else "| Baseline | N/A |",
        f"| **Edge over baseline** | **{edge*100:+.1f}pp** |" if edge is not None else "| Edge over baseline | N/A |",
        "",
    ]

    # ── Home vs Away accuracy ────────────────────────────────────────────────
    home_correct = sum(1 for p in predictions if p.get("correct") and p.get("actual_winner") == p.get("home_team"))
    home_total   = sum(1 for p in predictions if p.get("actual_winner") == p.get("home_team"))
    away_correct = sum(1 for p in predictions if p.get("correct") and p.get("actual_winner") == p.get("away_team"))
    away_total   = sum(1 for p in predictions if p.get("actual_winner") == p.get("away_team"))

    lines += [
        "## Home vs Away Accuracy",
        "",
        "| Scenario | Games | LLM correct | Accuracy |",
        "|---|---:|---:|---:|",
        f"| Home team won | {home_total} | {home_correct} | {home_correct/home_total*100:.1f}% |" if home_total else "| Home team won | 0 | 0 | — |",
        f"| Away team won | {away_total} | {away_correct} | {away_correct/away_total*100:.1f}% |" if away_total else "| Away team won | 0 | 0 | — |",
        "",
    ]

    # ── Monthly accuracy ─────────────────────────────────────────────────────
    monthly: dict[str, list[bool]] = defaultdict(list)
    for p in predictions:
        month = p["date"][:7]  # "YYYY-MM"
        monthly[month].append(bool(p.get("correct")))

    lines += [
        "## Accuracy by Month",
        "",
        "| Month | Games | Correct | Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for month in sorted(monthly):
        results = monthly[month]
        n = len(results)
        c = sum(results)
        lines.append(f"| {month} | {n} | {c} | {c/n*100:.1f}% |")
    lines.append("")

    # ── Per-team breakdown ───────────────────────────────────────────────────
    # For each team: games played (in evaluated set), LLM accuracy in those games,
    # and how often the LLM picked them (vs. picked against them correctly/incorrectly).
    team_data: dict[str, dict] = defaultdict(lambda: {
        "games": 0,           # games involving this team
        "correct": 0,         # LLM was right in those games
        "actual_wins": 0,     # times this team actually won
        "llm_picked": 0,      # times LLM predicted this team to win
        "llm_picked_right": 0,# times LLM predicted them AND they won
    })

    for p in predictions:
        actual = p.get("actual_winner")
        predicted = p.get("predicted_winner")
        is_correct = bool(p.get("correct"))
        for team in (p["home_team"], p["away_team"]):
            team_data[team]["games"] += 1
            if is_correct:
                team_data[team]["correct"] += 1
            if actual == team:
                team_data[team]["actual_wins"] += 1
            if predicted == team:
                team_data[team]["llm_picked"] += 1
                if actual == team:
                    team_data[team]["llm_picked_right"] += 1

    rows = []
    for team, d in sorted(team_data.items()):
        g = d["games"]
        c = d["correct"]
        aw = d["actual_wins"]
        picked = d["llm_picked"]
        picked_right = d["llm_picked_right"]
        overall_acc = c / g if g else None
        pick_precision = picked_right / picked if picked else None  # when LLM picked them, % correct
        win_recall = picked_right / aw if aw else None              # of their actual wins, % LLM caught
        rows.append((team, g, aw, c, overall_acc, picked, picked_right, pick_precision, win_recall))

    rows.sort(key=lambda x: -(x[4] or 0))  # sort by overall accuracy desc

    lines += [
        "## Per-Team Summary",
        "",
        "- **Overall accuracy**: % of games involving this team the LLM got right",
        "- **Pick precision**: when the LLM predicted this team to win, how often they did",
        "- **Win recall**: of this team's actual wins, how often the LLM correctly predicted it",
        "",
        "| Team | Games | Actual wins | LLM correct | Overall acc | LLM picked | Pick precision | Win recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for team, g, aw, c, oa, picked, pr, pp, wr in rows:
        oa_s  = f"{oa*100:.1f}%"  if oa  is not None else "—"
        pp_s  = f"{pp*100:.1f}%"  if pp  is not None else "—"
        wr_s  = f"{wr*100:.1f}%"  if wr  is not None else "—"
        lines.append(f"| {team} | {g} | {aw} | {c} | {oa_s} | {picked} | {pp_s} | {wr_s} |")
    lines.append("")

    # ── Game log (no reasoning) ──────────────────────────────────────────────
    lines += [
        "## Full Game Log",
        "",
        "| # | Date | Away | Home | Predicted | Actual | Score | ✓/✗ |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    all_preds = data["predictions"]  # include errors in log
    for i, p in enumerate(all_preds, 1):
        pw = p.get("predicted_winner", "?")
        if pw == "ERROR":
            icon = "⚠️"
        elif p.get("correct"):
            icon = "✅"
        else:
            icon = "❌"
        hp = p.get("home_pts")
        ap = p.get("away_pts")
        score = f"{ap}–{hp}" if hp is not None and ap is not None else "?"
        lines.append(
            f"| {i} | {p['date']} | {p['away_team']} | {p['home_team']} "
            f"| {pw} | {p.get('actual_winner','?')} | {score} | {icon} |"
        )
    lines.append("")

    # ── Sample prompt ────────────────────────────────────────────────────────
    sample = next((p for p in predictions), None)
    if sample:
        cache_name = f"nba_game_log_{season.replace('-', '_')}.pkl"
        cache_path = Path(cache_name)

        lines += [
            "## Sample LLM Prompt",
            "",
            f"Exact input sent to `{model}` for **{sample['away_team']} @ {sample['home_team']}** "
            f"on {sample['date']}. All games follow this structure.",
            "",
        ]

        if cache_path.exists():
            with open(cache_path, "rb") as f:
                df_cache = pickle.load(f)

            sample_date = pd.Timestamp(sample["date"])
            home_hist = get_team_history_before(df_cache, sample["home_team"], sample_date)
            away_hist = get_team_history_before(df_cache, sample["away_team"], sample_date)
            home_str = format_team_history(sample["home_team"], home_hist, is_home=True)
            away_str = format_team_history(sample["away_team"], away_hist, is_home=False)
            prompt_text = build_prompt(sample["home_team"], sample["away_team"], home_str, away_str)
            lines += ["```", prompt_text, "```", ""]
        else:
            lines += ["> *(Cache file not found — re-run the predictor to regenerate it.)*", ""]

    # ── Footer ───────────────────────────────────────────────────────────────
    lines += [
        "---",
        f"*Generated by `nba_predictor.py` on {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
    ]

    report_path = json_path.replace(".json", ".md")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))

    return report_path


def report_cli() -> None:
    """Entry point for: uv run report [path/to/predictions.json]"""
    import sys
    json_path = sys.argv[1] if len(sys.argv) > 1 else RESULTS_FILE
    path = generate_report(json_path)
    print(f"Report saved to: {path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        json_path = sys.argv[2] if len(sys.argv) > 2 else RESULTS_FILE
        path = generate_report(json_path)
        print(f"Report saved to: {path}")
    else:
        main()
