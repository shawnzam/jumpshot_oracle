# Jumpshot Oracle

LLM-driven NBA game winner predictions using only each team's prior 2025-26 regular-season box scores.

## Methodology (Summary)

1. Pull team-level game logs from `nba_api` for the target season.
2. Build unique game matchups (home/away, score, true winner) from duplicated team rows.
3. For each completed game, keep it only if both teams have at least `MIN_GAMES_HISTORY` prior games (default: `10`).
4. Build a point-in-time prompt for that matchup using only games strictly before tip date for both teams.
5. Ask `gpt-4o-mini` to pick a winner in a constrained format:
   - `WINNER: <team>`
   - `REASON: <2-3 sentences>`
6. Score prediction vs. actual winner and compare to a naive baseline (always pick home team).
7. Save outputs as:
   - `predictions_2025_26.json` (structured results)
   - `predictions_2025_26.md` (human-readable report)

## Why This Setup

- Prevents data leakage by using only pre-game history for each prediction.
- Uses full recent season context (game-by-game logs + averages), not just one aggregate stat.
- Includes a baseline to measure whether the LLM adds value beyond home-court bias.

## Current Included Run

- Season: `2025-26`
- Model: `gpt-4o-mini`
- Qualifying games evaluated: `50`
- Accuracy: `72.0%`
- Home-team baseline: `52.0%`
- Edge: `+20.0pp`

## Quick Run

```bash
uv run python nba_predictor.py
```

Environment knobs: `NBA_SEASON`, `MIN_GAMES_HISTORY`, `NUM_GAMES_TO_PREDICT`, `OPENAI_MODEL`, `CACHE_FILE`, `RESULTS_FILE`.
