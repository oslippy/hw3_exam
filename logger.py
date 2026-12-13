"""JSON-логування траєкторії агента.

Граф запускається через stream(stream_mode=["updates", "values"]). Подія "values"
дає стан перед вузлом, а "updates" — те, що вузол повернув. Вузли виконуються
послідовно, тож час між цими подіями і є тривалістю вузла.

Кожен крок траєкторії: step_number, node_name, input, output, tool_calls, timestamp, duration_ms.
Усі записи зберігаються в trajectory.json (save_trajectory оновлює запис за його id).
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

import config
from tools import tool_status


def truncate(value: Any, limit: int = config.LOG_FIELD_LIMIT) -> Any:
    """Обрізати всі рядки довші за limit, зокрема всередині словників і списків."""
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…"
    if isinstance(value, dict):
        return {k: truncate(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [truncate(v, limit) for v in value]
    return value


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def message_view(message: AnyMessage) -> dict[str, Any]:
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": message.content}
    if isinstance(message, ToolMessage):
        return {"role": "tool", "name": message.name, "status": tool_status(message.content), "content": message.content}
    if isinstance(message, AIMessage):
        view: dict[str, Any] = {"role": "assistant", "content": message.text if hasattr(message, "text") else message.content}
        reasoning = message.additional_kwargs.get("reasoning_content")  # Thought моделі, якщо API її віддає
        if reasoning:
            view["reasoning"] = reasoning
        return view
    return {"role": message.type, "content": message.content}


def _new_messages(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Повідомлення після останньої відповіді LLM, тобто нове для неї на цьому кроці."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], AIMessage):
            return messages[index + 1:]
    return messages


def _requested(message: AIMessage | None) -> list[dict[str, Any]]:
    return [{"name": c["name"], "args": c["args"]} for c in message.tool_calls] if message else []


def _last_ai(messages: list[AnyMessage]) -> AIMessage | None:
    return next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)


def _describe_agent(state: dict, update: dict) -> tuple[Any, Any, list]:
    node_input = {"messages": [message_view(m) for m in _new_messages(state.get("messages", []))]}
    node_output: dict[str, Any] = {}
    tool_calls: list = []
    for message in update.get("messages", []):
        if isinstance(message, AIMessage):
            node_output = message_view(message)
            tool_calls = _requested(message)
    for key in ("stop_reason", "stop_details"):
        if update.get(key):
            node_output[key] = update[key]
    if update.get("pending_action"):
        node_output["pending_action"] = {k: update["pending_action"][k] for k in ("tool", "args")}
    return node_input, node_output, tool_calls


def _describe_tools(state: dict, update: dict) -> tuple[Any, Any, list]:
    last_ai = _last_ai(state.get("messages", []))
    requested = last_ai.tool_calls if last_ai else []
    results = {m.tool_call_id: m for m in update.get("messages", []) if isinstance(m, ToolMessage)}
    tool_calls = [
        {
            "name": call["name"],
            "args": call["args"],
            "status": tool_status(results[call["id"]].content) if call["id"] in results else "not_executed",
        }
        for call in requested
    ]
    node_input: dict[str, Any] = {"requested": _requested(last_ai)}
    if state.get("approval"):
        node_input["approval"] = state["approval"]
    return node_input, [message_view(m) for m in results.values()], tool_calls


def _describe_finalize(state: dict, update: dict) -> tuple[Any, Any, list]:
    node_input = {"stop_reason": state.get("stop_reason"), "stop_details": state.get("stop_details")}
    return node_input, {"final_answer": update.get("final_answer")}, []


DESCRIBERS = {
    "agent": _describe_agent,
    "tools": _describe_tools,
    "risky_tools": _describe_tools,
    "finalize": _describe_finalize,
}


class TrajectoryLogger:
    """Кроки одного запуску агента і підсумковий JSON-запис."""

    def __init__(self, query: str, metadata: dict[str, Any] | None = None) -> None:
        self.query = query
        self.metadata = metadata or {}
        self.steps: list[dict[str, Any]] = []
        self.started_at = now_iso()
        self._started = time.monotonic()

    def log_step(self, node_name: str, state: dict, update: dict, *, timestamp: str, duration_ms: float) -> None:
        """state — стан до вузла, update — що вузол повернув."""
        describe = DESCRIBERS.get(node_name, lambda s, u: ({}, u, []))
        node_input, node_output, tool_calls = describe(state, update)
        self.steps.append({
            "step_number": len(self.steps) + 1,
            "node_name": node_name,
            "input": truncate(node_input),
            "output": truncate(node_output),
            "tool_calls": truncate(tool_calls),
            "timestamp": timestamp,
            "duration_ms": round(duration_ms, 1),
        })

    def log_event(self, node_name: str, payload: dict[str, Any]) -> None:
        """Подія поза графом, напр. рішення людини на breakpoint."""
        self.steps.append({
            "step_number": len(self.steps) + 1,
            "node_name": node_name,
            "input": {},
            "output": truncate(payload),
            "tool_calls": [],
            "timestamp": now_iso(),
            "duration_ms": 0.0,
        })

    def finish(self, final_state: dict, **extra: Any) -> dict[str, Any]:
        return {
            "query": self.query,
            **self.metadata,
            **extra,
            "started_at": self.started_at,
            "finished_at": now_iso(),
            "duration_ms": round((time.monotonic() - self._started) * 1000, 1),
            "agent_steps": final_state.get("step_count", 0),
            "stop_reason": final_state.get("stop_reason"),
            "stop_details": final_state.get("stop_details"),
            "final_answer": final_state.get("final_answer"),
            "trajectory": self.steps,
        }


def stream_with_logging(app: CompiledStateGraph, payload: Any, run_config: dict, logger: TrajectoryLogger,
                        on_node=None) -> dict:
    """Виконати граф (або продовжити після breakpoint, payload=None), записати кожен вузол у logger.

    durability="sync": checkpoint записується до переходу на наступний вузол, тож навіть
    раптове падіння процесу не втратить уже виконані кроки. on_node(node, update) — хук для демо.
    Повертає стан після останнього виконаного вузла.
    """
    current: dict = {}
    if payload is None and app.checkpointer:
        current = app.get_state(run_config).values
    step_started, step_timestamp = time.monotonic(), now_iso()
    kwargs = {"durability": "sync"} if app.checkpointer else {}
    for mode, data in app.stream(payload, config=run_config, stream_mode=["updates", "values"], **kwargs):
        if mode == "values":
            current = data
            step_started, step_timestamp = time.monotonic(), now_iso()
            continue
        duration_ms = (time.monotonic() - step_started) * 1000
        for node_name, update in data.items():
            if node_name.startswith("__"):  # __interrupt__ — зупинка на breakpoint
                continue
            logger.log_step(node_name, current, update or {}, timestamp=step_timestamp, duration_ms=duration_ms)
            if on_node:
                on_node(node_name, update or {})
    return current


def save_trajectory(records: dict | list[dict], path: str | Path = config.TRAJECTORY_PATH) -> Path:
    """Додати або оновити записи (за полем id) у trajectory.json."""
    path = Path(path)
    records = [records] if isinstance(records, dict) else records
    existing: list[dict] = []
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            existing = []
    by_id = {r.get("id"): i for i, r in enumerate(existing)}
    for record in records:
        if record.get("id") in by_id:
            existing[by_id[record["id"]]] = record
        else:
            by_id[record.get("id")] = len(existing)
            existing.append(record)
    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def save_json(name: str, data: Any) -> Path:
    """Зберегти довільний результат демо в results/<name>.json."""
    config.RESULTS_DIR.mkdir(exist_ok=True)
    path = config.RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return path
