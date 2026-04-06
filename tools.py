import json
import io
import contextlib

import pandas as pd
import duckdb
import plotly.express as px
import plotly.graph_objects as go


# ── Token budget constants ────────────────────────────────
MAX_LLM_RESULT_CHARS = 1500
MAX_TABLE_ROWS = 20


# ── Structured result helpers ─────────────────────────────

def _text(content: str) -> str:
    return json.dumps({"type": "text", "content": content})


def _chart(summary: str, fig) -> str:
    fig.update_layout(template=None)
    return json.dumps({
        "type": "chart",
        "summary": summary,
        "plotly_json": fig.to_json(),
    })


def _truncate(text: str, limit: int = MAX_LLM_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n[... truncated]"


# ── Text-only analysis tools (F1) ────────────────────────

def get_driver_wins(data: dict, driver_name: str, year: int = None) -> str:
    merged = (
        data["results"]
        .merge(data["drivers"][["driverId", "forename", "surname"]], on="driverId")
        .merge(data["races"][["raceId", "year", "name"]], on="raceId")
        .assign(full_name=lambda d: d["forename"] + " " + d["surname"])
    )
    filtered = merged[
        (merged["full_name"].str.lower() == driver_name.lower())
        & (merged["positionOrder"] == 1)
    ]
    if year:
        filtered = filtered[filtered["year"] == year]
    count = len(filtered)
    season_str = f" in {year}" if year else " across all seasons"
    return _text(f"{driver_name} has **{count} win(s)**{season_str}.")


def get_constructor_standings(data: dict, year: int) -> str:
    merged = (
        data["results"]
        .merge(data["races"][["raceId", "year"]], on="raceId")
        .merge(data["constructors"][["constructorId", "name"]], on="constructorId")
    )
    season = merged[merged["year"] == year]
    if season.empty:
        return _text(f"No constructor data found for {year}.")
    standings = (
        season.groupby("name")["points"].sum()
        .sort_values(ascending=False)
        .head(10)
    )
    rows = "\n".join(
        f"{i+1}. **{team}** - {pts:.0f} pts"
        for i, (team, pts) in enumerate(standings.items())
    )
    return _text(f"Constructor standings for **{year}**:\n\n{rows}")


def get_race_winners(data: dict, year: int) -> str:
    merged = (
        data["results"][data["results"]["positionOrder"] == 1]
        .merge(data["races"][["raceId", "year", "name"]], on="raceId")
        .merge(data["drivers"][["driverId", "forename", "surname"]], on="driverId")
    )
    season = merged[merged["year"] == year].copy()
    if season.empty:
        return _text(f"No race data found for {year}.")
    season["driver"] = season["forename"] + " " + season["surname"]
    rows = "\n".join(
        f"- **{row['name']}**: {row['driver']}"
        for _, row in season[["name", "driver"]].iterrows()
    )
    return _text(f"Race winners in **{year}**:\n\n{rows}")


def get_pit_stop_summary(data: dict, year: int) -> str:
    merged = (
        data["pit_stops"]
        .merge(data["races"][["raceId", "year", "name"]], on="raceId")
        .merge(data["drivers"][["driverId", "forename", "surname"]], on="driverId")
    )
    season = merged[merged["year"] == year]
    if season.empty:
        return _text(f"No pit stop data found for {year}.")
    season = season.copy()
    season["full_name"] = season["forename"] + " " + season["surname"]
    season["ms"] = pd.to_numeric(season["milliseconds"], errors="coerce")
    season = season.dropna(subset=["ms"])
    if season.empty:
        return _text(f"No valid pit stop timing data found for {year}.")
    avg = season.groupby("full_name")["ms"].mean()
    overall = season["ms"].mean() / 1000
    return _text(
        f"Pit stop summary for **{year}**:\n\n"
        f"- Average stop: **{overall:.2f}s**\n"
        f"- Fastest avg: **{avg.idxmin()}** ({avg.min()/1000:.2f}s)\n"
        f"- Slowest avg: **{avg.idxmax()}** ({avg.max()/1000:.2f}s)"
    )


def get_head_to_head(data: dict, driver1: str, driver2: str, year: int = None) -> str:
    merged = (
        data["results"]
        .merge(data["drivers"][["driverId", "forename", "surname"]], on="driverId")
        .merge(data["races"][["raceId", "year"]], on="raceId")
        .assign(full_name=lambda d: d["forename"] + " " + d["surname"])
    )
    if year:
        merged = merged[merged["year"] == year]
    d1 = merged[merged["full_name"].str.lower() == driver1.lower()]
    d2 = merged[merged["full_name"].str.lower() == driver2.lower()]
    if d1.empty or d2.empty:
        return _text("Could not find data for one or both drivers.")
    season_str = f" in {year}" if year else " (all-time)"
    return _text(
        f"Head-to-head{season_str}:\n\n"
        f"| | {driver1} | {driver2} |\n"
        f"|---|---|---|\n"
        f"| Wins | {len(d1[d1['positionOrder']==1])} | {len(d2[d2['positionOrder']==1])} |\n"
        f"| Avg Finish | P{d1['positionOrder'].mean():.1f} | P{d2['positionOrder'].mean():.1f} |"
    )


def get_available_years(data: dict) -> str:
    years = sorted(data["races"]["year"].unique())
    return _text(f"Dataset covers {len(years)} seasons: {years[0]}-{years[-1]}.")


def execute_pandas_code(data: dict, code: str) -> str:
    namespace = {k: v for k, v in data.items()}
    namespace["pd"] = pd
    stdout_capture = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_capture):
            exec(code, namespace)  # noqa: S102
        output = stdout_capture.getvalue()
        if not output and "_result" in namespace:
            output = str(namespace["_result"])
        result = output if output else "Code executed — no output."
        return _text(_truncate(result))
    except Exception as e:
        return _text(f"Error: {type(e).__name__}: {e}")


def execute_sql_query(data: dict, query: str) -> str:
    """Execute a SQL query against loaded dataframes using DuckDB."""
    con = duckdb.connect()
    for name, df in data.items():
        con.register(name, df)
    try:
        result_df = con.execute(query).fetchdf()
        if result_df.empty:
            return _text("Query returned no results.")
        if len(result_df) > MAX_TABLE_ROWS:
            note = f"\n\n(Showing first {MAX_TABLE_ROWS} of {len(result_df)} rows)"
            return _text(result_df.head(MAX_TABLE_ROWS).to_markdown(index=False) + note)
        return _text(result_df.to_markdown(index=False))
    except Exception as e:
        return _text(f"SQL error: {type(e).__name__}: {e}")
    finally:
        con.close()


# ── Chart-capable tools (F1) ─────────────────────────────

def plot_wins_by_driver(data: dict, year: int = None) -> str:
    merged = (
        data["results"][data["results"]["positionOrder"] == 1]
        .merge(data["drivers"][["driverId", "forename", "surname"]], on="driverId")
        .merge(data["races"][["raceId", "year"]], on="raceId")
    )
    if year:
        merged = merged[merged["year"] == year]
    merged["driver"] = merged["forename"] + " " + merged["surname"]
    counts = (
        merged.groupby("driver").size()
        .reset_index(name="wins")
        .sort_values("wins", ascending=False)
        .head(10)
    )
    label = str(year) if year else "All Time"
    fig = px.bar(counts, x="driver", y="wins",
                 title=f"Top 10 Drivers by Wins ({label})",
                 labels={"driver": "Driver", "wins": "Wins"})
    fig.update_layout(xaxis_tickangle=-45)
    summary = ", ".join(f"{r['driver']} ({r['wins']})" for _, r in counts.head(5).iterrows())
    return _chart(f"Top drivers by wins ({label}): {summary}", fig)


def plot_constructor_points(data: dict, year: int) -> str:
    merged = (
        data["results"]
        .merge(data["races"][["raceId", "year"]], on="raceId")
        .merge(data["constructors"][["constructorId", "name"]], on="constructorId")
    )
    season = merged[merged["year"] == year]
    if season.empty:
        return _text(f"No constructor data found for {year}.")
    standings = (
        season.groupby("name")["points"].sum()
        .sort_values(ascending=True)
        .tail(10)
    )
    fig = px.bar(standings.reset_index(), x="points", y="name",
                 orientation="h",
                 title=f"Constructor Points - {year}",
                 labels={"name": "Constructor", "points": "Points"})
    top = standings.sort_values(ascending=False).head(3)
    summary = ", ".join(f"{name} ({pts:.0f})" for name, pts in top.items())
    return _chart(f"Constructor points {year}: {summary}", fig)


def get_championship_battle_arc(data: dict, year: int, top_n: int = 3) -> str:
    ds = data["driver_standings"]
    races = data["races"]
    drivers = data["drivers"]
    season_races = races[races["year"] == year][["raceId", "round", "name"]].copy()
    if season_races.empty:
        return _text(f"No race data found for {year}.")
    season_races = season_races.sort_values("round")
    last_race_id = season_races.iloc[-1]["raceId"]
    final_standings = ds[ds["raceId"] == last_race_id].sort_values("position")
    top_driver_ids = final_standings.head(top_n)["driverId"].tolist()
    season_ds = ds[
        (ds["raceId"].isin(season_races["raceId"]))
        & (ds["driverId"].isin(top_driver_ids))
    ].merge(season_races, on="raceId").merge(
        drivers[["driverId", "forename", "surname"]], on="driverId"
    )
    season_ds["driver"] = season_ds["forename"] + " " + season_ds["surname"]
    season_ds = season_ds.sort_values("round")
    fig = px.line(season_ds, x="round", y="points", color="driver",
                  markers=True,
                  title=f"{year} Championship Battle (Top {top_n})",
                  labels={"round": "Round", "points": "Points", "driver": "Driver"})
    final = season_ds.groupby("driver")["points"].max().sort_values(ascending=False)
    summary = f"{year} championship final: " + ", ".join(
        f"{drv} ({pts:.0f})" for drv, pts in final.items()
    )
    return _chart(summary, fig)


def get_circuit_stats(data: dict, circuit_name: str) -> str:
    circuits = data["circuits"]
    races = data["races"]
    results = data["results"]
    drivers = data["drivers"]
    match = circuits[circuits["name"].str.lower().str.contains(circuit_name.lower())]
    if match.empty:
        match = races[races["name"].str.lower().str.contains(circuit_name.lower())]
        if match.empty:
            return _text(f"No circuit found matching '{circuit_name}'.")
        circuit_ids = match["circuitId"].unique()
    else:
        circuit_ids = match["circuitId"].unique()
    circuit_races = races[races["circuitId"].isin(circuit_ids)]
    if circuit_races.empty:
        return _text(f"No races found for '{circuit_name}'.")
    circuit_name_display = match.iloc[0].get("name", circuit_name)
    race_count = len(circuit_races)
    year_range = f"{circuit_races['year'].min()}-{circuit_races['year'].max()}"
    winners = (
        results[results["raceId"].isin(circuit_races["raceId"])]
        .pipe(lambda d: d[d["positionOrder"] == 1])
        .merge(drivers[["driverId", "forename", "surname"]], on="driverId")
        .assign(driver=lambda d: d["forename"] + " " + d["surname"])
    )
    win_counts = winners.groupby("driver").size().sort_values(ascending=False)
    top3 = ", ".join(f"{drv} ({w})" for drv, w in win_counts.head(3).items())
    return _text(f"**{circuit_name_display}**: {race_count} races ({year_range}). Top winners: {top3}")


def get_driver_career_trajectory(data: dict, driver_name: str) -> str:
    results = data["results"]
    races = data["races"]
    drivers = data["drivers"]
    merged = (
        results
        .merge(drivers[["driverId", "forename", "surname"]], on="driverId")
        .merge(races[["raceId", "year"]], on="raceId")
        .assign(full_name=lambda d: d["forename"] + " " + d["surname"])
    )
    driver_data = merged[merged["full_name"].str.lower() == driver_name.lower()]
    if driver_data.empty:
        return _text(f"No data found for '{driver_name}'.")
    yearly = driver_data.groupby("year").agg(
        races=("raceId", "nunique"),
        wins=("positionOrder", lambda x: (x == 1).sum()),
        podiums=("positionOrder", lambda x: (x <= 3).sum()),
        points=("points", "sum"),
        avg_finish=("positionOrder", "mean"),
    ).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yearly["year"], y=yearly["wins"], mode="lines+markers", name="Wins"))
    fig.add_trace(go.Scatter(x=yearly["year"], y=yearly["podiums"], mode="lines+markers", name="Podiums"))
    fig.add_trace(go.Scatter(x=yearly["year"], y=yearly["points"], mode="lines+markers", name="Points", yaxis="y2"))
    fig.update_layout(
        title=f"{driver_name} — Career",
        xaxis_title="Year", yaxis_title="Count",
        yaxis2=dict(title="Points", overlaying="y", side="right"),
        legend=dict(x=0, y=1.15, orientation="h"),
    )
    total_wins = int(yearly["wins"].sum())
    total_podiums = int(yearly["podiums"].sum())
    career_span = f"{int(yearly['year'].min())}-{int(yearly['year'].max())}"
    best_yr = int(yearly.loc[yearly["wins"].idxmax(), "year"])
    summary = (
        f"{driver_name} ({career_span}): {total_wins} wins, {total_podiums} podiums, "
        f"best season {best_yr} ({int(yearly['wins'].max())} wins)"
    )
    return _chart(summary, fig)


# ── Legacy F1-only helpers (not registered with the unified agent) ──
# The app uses only execute_sql_query + execute_pandas_code for all data.

TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "get_driver_wins", "description": "Get win count for an F1 driver, optionally by year.", "parameters": {"type": "object", "properties": {"driver_name": {"type": "string", "description": "Full name e.g. 'Lewis Hamilton'"}, "year": {"type": "integer"}}, "required": ["driver_name"]}}},
    {"type": "function", "function": {"name": "get_constructor_standings", "description": "Constructor points standings for a year.", "parameters": {"type": "object", "properties": {"year": {"type": "integer"}}, "required": ["year"]}}},
    {"type": "function", "function": {"name": "get_race_winners", "description": "All race winners in a season.", "parameters": {"type": "object", "properties": {"year": {"type": "integer"}}, "required": ["year"]}}},
    {"type": "function", "function": {"name": "get_pit_stop_summary", "description": "Pit stop stats for a season.", "parameters": {"type": "object", "properties": {"year": {"type": "integer"}}, "required": ["year"]}}},
    {"type": "function", "function": {"name": "get_head_to_head", "description": "Compare two drivers on wins and avg finish.", "parameters": {"type": "object", "properties": {"driver1": {"type": "string"}, "driver2": {"type": "string"}, "year": {"type": "integer"}}, "required": ["driver1", "driver2"]}}},
    {"type": "function", "function": {"name": "get_available_years", "description": "Available seasons in the dataset.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "execute_pandas_code", "description": "Run Python/pandas code. All loaded DataFrames are available by name. Use print().", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
    {"type": "function", "function": {"name": "execute_sql_query", "description": "SQL query via DuckDB. All loaded tables available by name.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "plot_wins_by_driver", "description": "Bar chart of top 10 drivers by wins.", "parameters": {"type": "object", "properties": {"year": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "plot_constructor_points", "description": "Bar chart of constructor points for a season.", "parameters": {"type": "object", "properties": {"year": {"type": "integer"}}, "required": ["year"]}}},
    {"type": "function", "function": {"name": "get_championship_battle_arc", "description": "Line chart of cumulative championship points race-by-race.", "parameters": {"type": "object", "properties": {"year": {"type": "integer"}, "top_n": {"type": "integer"}}, "required": ["year"]}}},
    {"type": "function", "function": {"name": "get_circuit_stats", "description": "Circuit stats: race count, top winners.", "parameters": {"type": "object", "properties": {"circuit_name": {"type": "string"}}, "required": ["circuit_name"]}}},
    {"type": "function", "function": {"name": "get_driver_career_trajectory", "description": "Career chart: year-by-year wins, podiums, points.", "parameters": {"type": "object", "properties": {"driver_name": {"type": "string"}}, "required": ["driver_name"]}}},
]

TOOL_MAP = {
    "get_driver_wins": get_driver_wins,
    "get_constructor_standings": get_constructor_standings,
    "get_race_winners": get_race_winners,
    "get_pit_stop_summary": get_pit_stop_summary,
    "get_head_to_head": get_head_to_head,
    "get_available_years": get_available_years,
    "execute_pandas_code": execute_pandas_code,
    "execute_sql_query": execute_sql_query,
    "plot_wins_by_driver": plot_wins_by_driver,
    "plot_constructor_points": plot_constructor_points,
    "get_championship_battle_arc": get_championship_battle_arc,
    "get_circuit_stats": get_circuit_stats,
    "get_driver_career_trajectory": get_driver_career_trajectory,
}


# ── Generic tool schemas for uploaded datasets ────────────

def get_generic_tool_schemas(data: dict) -> list:
    """Build tool schemas that work with any tabular dataset (SQL + Python only)."""
    table_names = ", ".join(data.keys())
    return [
        {
            "type": "function",
            "function": {
                "name": "execute_sql_query",
                "description": f"SQL query via DuckDB. Available tables: {table_names}.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "execute_pandas_code",
                "description": f"Run Python/pandas code. Available DataFrames: {table_names}. Use print().",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            },
        },
    ]


# Tool implementations used by the agent (single mode — SQL + pandas only).
GENERIC_TOOL_MAP = {
    "execute_sql_query": execute_sql_query,
    "execute_pandas_code": execute_pandas_code,
}
