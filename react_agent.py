"""ReAct-агент на LangGraph: цикл LLM → tools → LLM із захисними механізмами та HITL.

Граф:
    START → agent ─┬─ (tool_calls)             → tools ───────→ agent
                   ├─ (ризикова дія, preview ok) → risky_tools → agent   ← interrupt_before
                   └─ (відповідь / стоп)          → finalize → END

    python react_agent.py "Яка IP у kyiv-fw01?"
    python react_agent.py --thread my-session "А яка в нього прошивка?"
"""

import argparse
import json
import operator
import sqlite3
import uuid
from collections.abc import Callable
from datetime import date
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

import config
import inventory as inv
from hitl import apply_decision, ask_human, format_request, make_pending, pending_request, prepare_risky_call, submit_decision
from knowledge import search_knowledge
from llm import create_llm, model_name
from logger import TrajectoryLogger, stream_with_logging
from safety import (
    SafetyLimits,
    StepTimeoutError,
    current_request,
    elapsed_seconds,
    find_repeated_call,
    now_ts,
    remaining_seconds,
    run_with_timeout,
    stop_message,
)
from tools import DOMAIN_TOOLS, WEEKDAYS_UK, fail, handle_tool_error, is_risky, run_tool, tool_status

ALL_TOOLS = [*DOMAIN_TOOLS, search_knowledge]

HitlMode = Literal["interrupt", "defer"]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int  # скільки разів у поточному запиті викликано LLM
    started_at: float  # time.time() початку запиту (або resume після breakpoint)
    stop_reason: str | None  # max_steps / timeout / loop_detected
    stop_details: str | None
    final_answer: str | None
    pending_action: dict | None  # ризиковий виклик, що чекає рішення людини
    approval: dict | None  # рішення людини, записане через update_state на breakpoint
    hitl_history: Annotated[list[dict], operator.add]  # журнал рішень людини в цьому thread


def new_request(query: str) -> dict:
    """Вхід для нового запиту: лічильники й прапорці скидаються, історія повідомлень лишається."""
    return {
        "messages": [HumanMessage(content=query)],
        "step_count": 0,
        "started_at": now_ts(),
        "stop_reason": None,
        "stop_details": None,
        "final_answer": None,
        "pending_action": None,
        "approval": None,
    }


def calendar_text(today: date, days: int = 14) -> str:
    """Календар на найближчі тижні: LLM погано рахує дні тижня, тож даємо їх явно."""
    from datetime import timedelta
    return ", ".join(f"{d.isoformat()} {WEEKDAYS_UK[d.weekday()][:3]}" for d in (today + timedelta(days=i) for i in range(days)))


def build_system_prompt(today: date | None = None, extra: str | None = None) -> str:
    """Системний промпт для доменної задачі (асистент мережевого інженера NetCorp)."""
    today = today or date.today()
    sites = "\n".join(f"  - {code} — {site['name']}" for code, site in inv.get_sites().items())
    prompt = f"""Ти — асистент мережевого інженера компанії NetCorp. Відповідаєш на питання про
інвентаризацію мережевого обладнання, облік IP-адрес (IPAM), життєвий цикл пристроїв
і внутрішні регламенти, а також за запитом плануєш оновлення прошивки.

Сьогодні: {today.isoformat()} ({WEEKDAYS_UK[today.weekday()]}).
Календар: {calendar_text(today)}.
Майданчики компанії:
{sites}

Правила:
1. Факти (hostname, IP-адреси, версії прошивок, дати) бери ЛИШЕ з результатів інструментів.
   Ніколи не вигадуй їх і не відповідай з власних знань.
2. Правила компанії (вікна обслуговування, мораторій, погодження змін, резервовані пари, політика
   заміни обладнання, стандарти IP-адрес) є лише в базі знань — шукай їх через search_knowledge.
   Якщо запит згадує стандарт, політику, регламент, правило чи «як заведено в компанії» — ОБОВ'ЯЗКОВО
   виклич search_knowledge ще до відповіді: дані інструментів (наприклад, перша вільна IP-адреса) не
   замінюють стандарт, і відповідь має йому відповідати з посиланням на kb-NN.
   Якщо питання лише про дані обладнання, база знань не потрібна.
3. Якщо hostname невідомий — спершу знайди пристрій через search_devices. Кілька пристроїв
   перевіряй ОДНИМ викликом check_lifecycle.
4. Передавай лише потрібні параметри; необов'язкові просто пропускай.
5. Кожен інструмент повертає JSON {{"status": "ok", "data": ...}} або {{"status": "error", "error": ...}}.
   При validation_error виправ параметри й повтори виклик. При not_found не повторюй той самий виклик:
   скористайся підказкою або чесно повідом, що даних немає.
6. schedule_firmware_upgrade — ризикова дія: викликай її лише коли користувач прямо просить запланувати
   оновлення і вже відомі рекомендована версія (check_lifecycle) та вікно обслуговування (search_knowledge).
   Підтвердження в людини система запитає сама. Якщо оператор відхилив дію — не пропонуй її знову.
7. Коли даних достатньо — дай коротку відповідь українською без виклику інструментів: конкретні значення,
   id документів бази знань (kb-NN), а для виявлених проблем — рекомендовані дії."""
    return prompt + (f"\n\n{extra}" if extra else "")


def last_ai_text(messages: list[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            text = message.text if hasattr(message, "text") else str(message.content)
            if text.strip():
                return text.strip()
    return ""


def format_call(call: dict[str, Any]) -> str:
    """get_device_details(hostname=kyiv-core-sw01)"""
    args = ", ".join(f"{k}={v}" for k, v in call["args"].items())
    return f"{call['name']}({args})"


def extract_tool_calls(messages: list[AnyMessage]) -> list[dict[str, Any]]:
    """Усі виклики tools поточного запиту зі статусом (ok / код помилки / not_executed)."""
    messages = current_request(messages)
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    calls = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            result = results.get(call["id"])
            status = tool_status(result.content) if result is not None else "not_executed"
            calls.append({"name": call["name"], "args": call["args"], "status": status})
    return calls


def summarize_result(name: str, content: str) -> str:
    """Короткий опис успішного результату інструмента для часткової відповіді."""
    try:
        data = json.loads(content)["data"]
    except (ValueError, KeyError, TypeError):
        return content[:200]
    if name == "search_devices":
        return f"знайдено {data['count']} ({', '.join(d['hostname'] for d in data['devices'])})"
    if name == "get_subnet_usage":
        return f"{data['cidr']}: вільно {data['free']} із {data['total_usable']}, перші вільні {', '.join(data['first_free'])}"
    if name == "get_device_details":
        return f"{data['hostname']}: IP {data.get('mgmt_ip')}, прошивка {data.get('firmware')}"
    if name == "search_knowledge":
        return "документи " + ", ".join(f"{d['id']} «{d['title']}»" for d in data["results"])
    return json.dumps(data, ensure_ascii=False)[:200]


def build_partial_answer(state: dict, limits: SafetyLimits) -> str:
    """Відповідь після примусової зупинки: причина + факти з успішних викликів. LLM не викликається."""
    messages = current_request(state["messages"])
    header = f"Відповідь неповна. {stop_message(state['stop_reason'], limits)}"
    if state.get("stop_details"):
        header += f" {state['stop_details']}."
    lines = [header]
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    observations: dict[str, str] = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                result = results.get(call["id"])
                if result is not None and tool_status(result.content) == "ok":
                    observations.setdefault(format_call(call), summarize_result(call["name"], result.content))
    if observations:
        lines += ["", "Що вдалося з'ясувати:", *[f"- {c}: {s}" for c, s in observations.items()]]
    else:
        lines.append("Агент не встиг отримати дані з інструментів.")
    lines += ["", "Спробуйте уточнити запит або розбити його на простіші питання."]
    return "\n".join(lines)


def build_react_agent(
    llm: BaseChatModel | None = None,
    tools: list | None = None,
    limits: SafetyLimits | None = None,
    checkpointer: Any = None,
    hitl: HitlMode = "interrupt",
    system_extra: str | None = None,
) -> CompiledStateGraph:
    """Зібрати й скомпілювати граф ReAct-агента.

    llm          — модель (за замовчуванням ChatNVIDIA); для тестів — MockChatModel;
    checkpointer — SqliteSaver; None → InMemorySaver; False → без checkpointer
                   (вкладений агент усередині вузла Plan-and-Execute);
    hitl         — "interrupt": граф зупиняється перед risky_tools (interrupt_before);
                   "defer": граф завершується з pending_action, рішення приймає зовнішній граф.
    """
    llm = llm if llm is not None else create_llm()
    tools = tools if tools is not None else ALL_TOOLS
    limits = limits or SafetyLimits()
    llm_with_tools = llm.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

    def before_llm(state: AgentState) -> tuple[dict | None, list, float]:
        """Захисні перевірки перед викликом LLM. Повертає (стоп-оновлення або None, повідомлення, залишок часу)."""
        started_at = state.get("started_at") or now_ts()
        step = state.get("step_count", 0)
        if step >= limits.max_steps:
            return {"stop_reason": "max_steps", "stop_details": "Агент ще не сформував фінальну відповідь"}, [], 0
        remaining = remaining_seconds(started_at, limits)
        if remaining <= 0:
            return {"stop_reason": "timeout",
                    "stop_details": f"Минуло {elapsed_seconds(started_at):.1f} с, новий крок не розпочато"}, [], 0
        messages = [SystemMessage(content=build_system_prompt(extra=system_extra)), *state["messages"]]
        return None, messages, remaining

    def after_llm(state: AgentState, response: AIMessage) -> dict:
        """Оновлення стану після відповіді LLM: детекція повторів і підготовка ризикової дії."""
        update: dict[str, Any] = {"messages": [response], "step_count": state.get("step_count", 0) + 1}
        if not response.tool_calls:
            return update
        repeated = find_repeated_call([*state["messages"], response], limits.loop_threshold)
        if repeated:
            update |= {"stop_reason": "loop_detected",
                       "stop_details": f"Виклик {format_call(repeated)} повторено {repeated['repeats']} рази і не виконано"}
            return update
        for call in response.tool_calls:
            if is_risky(call["name"]) and call["name"] in tools_by_name:
                check = prepare_risky_call(call["name"], call["args"])
                # некоректна дія йде у звичайний вузол tools: інструмент сам відхилить її з поясненням
                if check["ok"]:
                    update["pending_action"] = make_pending(call, check)
                break
        return update

    def timeout_update(state: AgentState, error: Exception) -> dict:
        return {"step_count": state.get("step_count", 0) + 1, "stop_reason": "timeout",
                "stop_details": f"{error}, минуло {elapsed_seconds(state.get('started_at') or now_ts()):.1f} с"}

    def agent_node(state: AgentState) -> dict:
        stop, messages, remaining = before_llm(state)
        if stop:
            return stop
        try:
            response = run_with_timeout(lambda: llm_with_tools.invoke(messages), remaining)
        except StepTimeoutError as error:
            return timeout_update(state, error)
        return after_llm(state, response)

    def risky_tools_node(state: AgentState) -> dict:
        action = state.get("pending_action")
        last = next(m for m in reversed(state["messages"]) if isinstance(m, AIMessage))
        result = apply_decision(action, state.get("approval"))
        replies = []
        for call in last.tool_calls:
            if call["id"] == action["tool_call_id"]:
                content = result["output"]
            elif is_risky(call["name"]):
                content = fail("За один раз виконується лише одна ризикова дія; повтори виклик окремо",
                               code="rejected_by_system")
            elif call["name"] in tools_by_name:
                content = run_tool(tools_by_name[call["name"]], call["args"])
            else:
                content = fail(f"Невідомий інструмент '{call['name']}'", code="validation_error")
            replies.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))
        record = {"tool": action["tool"], "args": action["args"], "decision": result["decision"],
                  "status": result["status"], "executed_args": result["executed_args"], "summary": result["summary"]}
        return {"messages": replies, "pending_action": None, "approval": None, "hitl_history": [record]}

    def finalize_node(state: AgentState) -> dict:
        messages = state["messages"]
        update: dict[str, Any] = {}
        patch: list[AnyMessage] = []
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage) and last.tool_calls:
            # виклики, які не виконано через зупинку, закриваємо, щоб історія thread лишалась коректною для API
            patch = [ToolMessage(content=fail("Виклик не виконано: агента зупинено захисним механізмом",
                                              code="not_executed"), tool_call_id=c["id"], name=c["name"])
                     for c in last.tool_calls]
        if state.get("stop_reason"):
            answer = build_partial_answer({**state, "messages": [*messages, *patch]}, limits)
            patch.append(AIMessage(content=answer))
        else:
            answer = last_ai_text(current_request(messages)) or "Агент не сформував відповідь."
        if patch:
            update["messages"] = patch
        update["final_answer"] = answer
        update["pending_action"] = None
        return update

    def route_after_agent(state: AgentState) -> str:
        if state.get("stop_reason"):
            return "finalize"
        if state.get("pending_action"):
            return "risky_tools" if hitl == "interrupt" else END
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "finalize"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=handle_tool_error))
    graph.add_node("finalize", finalize_node)
    destinations = ["tools", "finalize"]
    if hitl == "interrupt":
        graph.add_node("risky_tools", risky_tools_node)
        graph.add_edge("risky_tools", "agent")
        destinations.append("risky_tools")
    else:
        destinations.append(END)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, destinations)
    graph.add_edge("tools", "agent")
    graph.add_edge("finalize", END)

    if checkpointer is None:
        checkpointer = InMemorySaver()
    elif checkpointer is False:
        checkpointer = None
    app = graph.compile(
        checkpointer=checkpointer,
        # статичний breakpoint: граф зупиняється ПЕРЕД виконанням ризикової дії
        interrupt_before=["risky_tools"] if hitl == "interrupt" and checkpointer is not None else None,
        name="react_agent",
    )
    return app.with_config(metadata={"model": model_name(llm), "limits": limits.to_dict()})


def open_checkpointer(path=config.STATE_DB_PATH) -> SqliteSaver:
    """SqliteSaver на файлі. check_same_thread=False — LangGraph пише з інших потоків."""
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def make_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": config.GRAPH_RECURSION_LIMIT}


def run_agent(
    app: CompiledStateGraph,
    query: str | None,
    thread_id: str | None = None,
    decide: Callable[[dict], Any] | None = None,
    verbose: bool = True,
    run_id: str | None = None,
    on_node: Callable[[str, dict], None] | None = None,
) -> dict:
    """Виконати запит (query=None — продовжити перерваний запуск thread).

    На кожному breakpoint перед risky_tools викликається decide(pending_action);
    decide=None — залишити граф зупиненим (рішення можна дати пізніше, навіть з іншого процесу).
    """
    thread_id = thread_id or f"react-{uuid.uuid4().hex[:8]}"
    cfg = make_config(thread_id)
    metadata = dict((app.config or {}).get("metadata", {}))
    logger = TrajectoryLogger(query or "(resume)", metadata={"id": run_id or thread_id, "agent": "react",
                                                             "thread_id": thread_id, **metadata})
    if query is not None:
        payload: Any = new_request(query)
    else:
        payload = None  # resume: продовжити з останнього checkpoint
        if not pending_request(app, cfg):
            app.update_state(cfg, {"started_at": now_ts()})  # ліміт часу рахується від продовження
    first = True
    while True:
        if payload is None:
            pending = pending_request(app, cfg)
            if pending:
                if decide is None:
                    break  # граф лишається на breakpoint, доки людина не прийме рішення
                if verbose:
                    print(f"\n[breakpoint] граф зупинено перед risky_tools (interrupt_before), thread_id={thread_id}")
                    print(format_request(pending))
                approval = submit_decision(app, cfg, decide(pending))
                logger.log_event("human_decision", {"tool": pending["tool"], "args": pending["args"], **approval})
                if verbose:
                    print(f"  Рішення людини: {json.dumps(approval, ensure_ascii=False)}")
            elif not first:
                break
        stream_with_logging(app, payload, cfg, logger, on_node=on_node)
        first, payload = False, None

    snapshot = app.get_state(cfg)
    state = snapshot.values
    record = logger.finish(state, waiting_for_human=bool(snapshot.next), next=list(snapshot.next),
                           tool_calls=extract_tool_calls(state.get("messages", [])))
    if verbose:
        print_result(record)
    return record


def print_result(record: dict) -> None:
    stopped = f", зупинено: {record['stop_reason']}" if record.get("stop_reason") else ""
    print(f"\nЗапит: {record['query']}")
    print(f"  кроків LLM: {record['agent_steps']}, час: {record['duration_ms'] / 1000:.1f} с{stopped}")
    for i, call in enumerate(record["tool_calls"], 1):
        print(f"  {i}. {format_call(call)} -> {call['status']}")
    if record.get("waiting_for_human"):
        print(f"  Граф чекає рішення людини перед {record['next']}")
    else:
        print(f"Відповідь:\n{record['final_answer']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ReAct-агент мережевого інженера NetCorp")
    parser.add_argument("query", nargs="?", default="Яка IP-адреса керування у комутатора kyiv-core-sw01?")
    parser.add_argument("--thread", default=None, help="thread_id сесії (історія зберігається в agent_state.db)")
    args = parser.parse_args()
    saver = open_checkpointer()
    app = build_react_agent(checkpointer=saver)
    run_agent(app, args.query, thread_id=args.thread, decide=ask_human)


if __name__ == "__main__":
    main()
