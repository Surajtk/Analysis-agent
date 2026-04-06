# demo_queries.py
# Run: python demo_queries.py
# Tests the agent end-to-end without Streamlit

import sys
from dotenv import load_dotenv

load_dotenv()

import pandas as pd
from config import DATA_PATH
from agent import run_agent
from data_loader import build_data_contract_text
from tools import get_generic_tool_schemas


def _load_raw() -> dict:
    return {
        "results": pd.read_csv(f"{DATA_PATH}results.csv"),
        "drivers": pd.read_csv(f"{DATA_PATH}drivers.csv"),
        "races": pd.read_csv(f"{DATA_PATH}races.csv"),
        "constructors": pd.read_csv(f"{DATA_PATH}constructors.csv"),
        "lap_times": pd.read_csv(f"{DATA_PATH}lap_times.csv"),
        "pit_stops": pd.read_csv(f"{DATA_PATH}pit_stops.csv"),
        "circuits": pd.read_csv(f"{DATA_PATH}circuits.csv"),
        "driver_standings": pd.read_csv(f"{DATA_PATH}driver_standings.csv"),
        "constructor_standings": pd.read_csv(f"{DATA_PATH}constructor_standings.csv"),
    }


print("Loading F1 dataset...")
data = _load_raw()
data_contract = build_data_contract_text(data)
print("Data loaded\n")

DEMOS = [
    ("Driver wins - specific season", "Who won the most races in the 2021 season?", 2021),
    ("Constructor standings", "Show me the top 5 constructor standings for 2023", 2023),
    ("Head-to-head comparison", "Compare Lewis Hamilton and Max Verstappen wins all time", None),
    ("Pit stop analysis", "Which team had the fastest average pit stops in 2022?", 2022),
    ("Race winners list", "List all race winners in the 2020 season", 2020),
    ("Championship battle", "Show me the championship battle arc for 2021", 2021),
    ("Circuit stats", "Give me stats for the Monaco circuit", None),
    ("Career trajectory", "Show Lewis Hamilton's career trajectory", None),
]


def run_demo(label: str, query: str, year: int | None):
    print(f"{'='*60}")
    print(f"  {label}")
    print(f"  {query}")
    if year:
        print(f"  Year context: {year}")
    print()

    response, trace = run_agent(
        user_query=query,
        history=[],
        data=data,
        year_context=year,
        tool_schemas=get_generic_tool_schemas(data),
        data_contract=data_contract or None,
    )

    if trace:
        print(f"  Agent used {len(trace)} tool call(s):")
        for i, step in enumerate(trace, 1):
            args_str = ", ".join(f"{k}={v}" for k, v in step["args"].items())
            result_type = step["result"].get("type", "text")
            print(f"    Step {i}: {step['tool']}({args_str}) -> [{result_type}]")
        print()

    print(f"  Response:\n{response}\n")


def main():
    if len(sys.argv) == 1:
        print(f"Running {len(DEMOS)} demo queries...\n")
        for label, query, year in DEMOS:
            run_demo(label, query, year)
    elif len(sys.argv) == 2:
        run_demo("Custom query", sys.argv[1], None)
    elif len(sys.argv) == 3:
        run_demo("Custom query", sys.argv[1], int(sys.argv[2]))

    print("Done")


if __name__ == "__main__":
    main()
