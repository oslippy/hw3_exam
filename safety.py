"""Захисні механізми ReAct-агента: max_steps, timeout і детекція повторних викликів.

Перевірки викликає вузол agent перед кожним зверненням до LLM. Причина зупинки
записується в state["stop_reason"], після чого граф переходить у finalize,
і той формує часткову відповідь з уже зібраних фактів.
"""

import contextvars
import json
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal, TypeVar

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

import config

StopReason = Literal["max_steps", "timeout", "loop_detected"]

T = TypeVar("T")


@dataclass(frozen=True)
class SafetyLimits:
    max_steps: int = config.MAX_STEPS
    timeout_seconds: float = config.TIMEOUT_SECONDS
    loop_threshold: int = config.LOOP_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def now_ts() -> float:
    """Поточний час у секундах (wall clock, бо стан зберігається між процесами в SqliteSaver)."""
    return time.time()


def elapsed_seconds(started_at: float) -> float:
    return now_ts() - started_at


def remaining_seconds(started_at: float, limits: SafetyLimits) -> float:
    return limits.timeout_seconds - elapsed_seconds(started_at)


class StepTimeoutError(TimeoutError):
    pass


def run_with_timeout(func: Callable[[], T], timeout: float) -> T:
    """Виконати func() не довше за timeout секунд, інакше StepTimeoutError.

    Синхронний виклик LLM ззовні не перервати, тому він іде в daemon-потоці.
    Після timeout потік доробляє у фоні, а його результат ігнорується.
    """
    if timeout <= 0:
        raise StepTimeoutError("час на запит вичерпано")
    outcome: dict[str, Any] = {}
    context = contextvars.copy_context()  # щоб у потоці працювали callbacks LangChain

    def target() -> None:
        try:
            outcome["value"] = context.run(func)
        except BaseException as error:  # noqa: BLE001 — передаємо будь-яку помилку в основний потік
            outcome["error"] = error

    worker = threading.Thread(target=target, name="llm-call", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise StepTimeoutError(f"LLM не відповіла за {timeout:.1f} с")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def current_request(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Повідомлення поточного запиту: від останнього HumanMessage (історія thread не враховується)."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index:]
    return messages


def call_signature(name: str, args: dict[str, Any]) -> str:
    """Назва tool і аргументи; порядок ключів не важливий."""
    return f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}"


def find_repeated_call(messages: list[AnyMessage], threshold: int) -> dict[str, Any] | None:
    """Повернути {"name", "args", "repeats"}, якщо якийсь виклик у поточному запиті повторено threshold+ разів.

    Рахуються всі однакові виклики запиту, а не лише поспіль: цикл A → B → A → B → A теж буде знайдено.
    Інструменти детерміновані, тож однаковий виклик утретє нової інформації не дасть.
    """
    calls = [call for m in current_request(messages) if isinstance(m, AIMessage) for call in m.tool_calls]
    if not calls:
        return None
    counts = Counter(call_signature(c["name"], c["args"]) for c in calls)
    for call in reversed(calls):
        repeats = counts[call_signature(call["name"], call["args"])]
        if repeats >= threshold:
            return {"name": call["name"], "args": call["args"], "repeats": repeats}
    return None


def stop_message(reason: StopReason, limits: SafetyLimits) -> str:
    return {
        "max_steps": f"Досягнуто ліміт кроків агента ({limits.max_steps}).",
        "timeout": f"Перевищено ліміт часу на запит ({limits.timeout_seconds:g} с).",
        "loop_detected": (
            f"Агент зациклився: той самий інструмент з тими самими аргументами викликано {limits.loop_threshold} рази."
        ),
    }[reason]
