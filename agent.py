import json
from openai import OpenAI
from config import OPENAI_API_KEY, DEFAULT_MODEL
from tools import get_generic_tool_schemas, GENERIC_TOOL_MAP

_client = None

HISTORY_WINDOW = 20
MAX_TOOL_RESULT_CHARS = 1500
MAX_OUTPUT_TOKENS = 1024

SYSTEM_PROMPT = (
    "You are a data analyst. Answer using only the loaded dataset and the available tools. "
    "Do not rely on outside knowledge for facts — every statistic must come from a tool result. "
    "Use execute_sql_query (DuckDB) for aggregations, filters, and joins across tables; "
    "use execute_pandas_code for complex transforms, reshaping, or custom logic. "
    "Be concise; use markdown bold for key numbers. "
    "Prefer SQL when the question maps cleanly to relational operations."
)


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def _trim_history(history: list) -> list:
    if len(history) <= HISTORY_WINDOW:
        return history
    return history[-HISTORY_WINDOW:]


def _truncate_for_llm(text: str) -> str:
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    return text[:MAX_TOOL_RESULT_CHARS] + "\n[...truncated]"


def run_agent(
    user_query: str,
    history: list,
    data: dict,
    year_context: int = None,
    model: str = None,
    tool_schemas: list = None,
    data_contract: str | None = None,
) -> tuple[str, list]:
    """Blocking wrapper around run_agent_stream."""
    result = None
    trace = []
    for event in run_agent_stream(
        user_query,
        history,
        data,
        year_context,
        model,
        tool_schemas,
        data_contract,
    ):
        if event["event"] == "done":
            result = event["response"]
            trace = event["trace"]
    return result, trace


def run_agent_stream(
    user_query: str,
    history: list,
    data: dict,
    year_context: int = None,
    model: str = None,
    tool_schemas: list = None,
    data_contract: str | None = None,
):
    """Generator yielding events as the agent reasons.

    Yields:
      {"event": "tool_start", "tool": name, "args": {...}}
      {"event": "tool_result", "tool": name, "step": {...}}
      {"event": "done", "response": str, "trace": [...]}
    """
    client = _get_client()
    chosen_model = model or DEFAULT_MODEL
    active_schemas = tool_schemas if tool_schemas is not None else get_generic_tool_schemas(data)

    system_content = SYSTEM_PROMPT
    if data_contract:
        system_content += "\n\n--- DATA CONTRACT ---\n" + data_contract.strip()
    if year_context is not None:
        system_content += f" The user has filtered or asked about season/year {year_context} when relevant."

    trimmed = _trim_history(history)

    messages = [
        {"role": "system", "content": system_content},
        *trimmed,
        {"role": "user", "content": user_query},
    ]

    trace = []

    while True:
        response = client.chat.completions.create(
            model=chosen_model,
            messages=messages,
            tools=active_schemas,
            tool_choice="auto",
            max_tokens=MAX_OUTPUT_TOKENS,
        )
        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            yield {"event": "done", "response": msg.content, "trace": trace}
            return

        for tool_call in msg.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)

            yield {"event": "tool_start", "tool": fn_name, "args": fn_args}

            if fn_name not in GENERIC_TOOL_MAP:
                raw_result = json.dumps({
                    "type": "text",
                    "content": f"Unknown tool: {fn_name}",
                })
            else:
                raw_result = GENERIC_TOOL_MAP[fn_name](data, **fn_args)

            try:
                parsed = json.loads(raw_result)
            except (json.JSONDecodeError, TypeError):
                parsed = {"type": "text", "content": raw_result}

            if parsed.get("type") == "chart":
                llm_content = parsed["summary"]
            else:
                llm_content = parsed.get("content", raw_result)

            llm_content = _truncate_for_llm(llm_content)

            step = {"tool": fn_name, "args": fn_args, "result": parsed}
            trace.append(step)

            yield {"event": "tool_result", "tool": fn_name, "step": step}

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": llm_content,
            })
