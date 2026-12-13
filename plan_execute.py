"""Plan-and-Execute агент на LangGraph.

    START → planner → executor ─┬─ (крок виконано)        → replanner ─┬─ continue / replan → executor
                                └─ (ризикова дія, preview) → human_approval → replanner   └─ finish → END
                                                             ↑ interrupt_before

planner   — складає план через with_structured_output(Plan);
executor  — виконує ОДИН крок плану вкладеним ReAct-агентом (react_agent.build_react_agent, hitl="defer");
replanner — оцінює прогрес через with_structured_output(ReplanDecision): continue / replan / finish.

    python plan_execute.py "Які комутатори у Львові мають застарілу прошивку?"
    python plan_execute.py --thread my-session --resume
"""

import argparse
import json
import operator
import time
import uuid
from collections.abc import Callable
from datetime import date
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field, field_validator

import config
import inventory as inv
from hitl import apply_decision, ask_human, format_request, pending_request, submit_decision
from knowledge import search_knowledge
from llm import create_llm, invoke_structured, model_name
from logger import TrajectoryLogger, stream_with_logging
from react_agent import ALL_TOOLS, build_react_agent, extract_tool_calls, make_config, new_request, open_checkpointer
from safety import SafetyLimits, now_ts
from tools import DATA_TOOLS, WEEKDAYS_UK, schedule_firmware_upgrade

TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
RISKY_TOOL_NAME = schedule_firmware_upgrade.name

ToolName = Literal[
    "search_devices",
    "get_device_details",
    "get_subnet_usage",
    "check_lifecycle",
    "search_knowledge",
    "schedule_firmware_upgrade",
    "none",
]


class PlanStep(BaseModel):
    """Один крок плану."""

    description: str = Field(description="Що зробити на цьому кроці, з уже відомими параметрами (hostname, код майданчика, CIDR)")
    tool: ToolName = Field(description="Інструмент, яким найімовірніше виконується крок; 'none' — якщо інструмент не потрібен")

    @field_validator("description")
    @classmethod
    def check_description(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("Опис кроку занадто короткий")
        return v


class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(description="Головна ціль задачі одним реченням")
    steps: list[PlanStep] = Field(description=f"Послідовні кроки для досягнення цілі (1–{config.MAX_PLAN_STEPS})")


class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""

    reasoning: str = Field(description="Коротке пояснення рішення на основі результатів виконаних кроків")
    action: Literal["continue", "replan", "finish"] = Field(
        description="continue — виконати наступний крок плану; replan — замінити невиконані кроки; finish — завершити й відповісти",
    )
    updated_steps: list[PlanStep] | None = Field(
        default=None,
        description="Лише для replan: новий список НЕВИКОНАНИХ кроків (виконані не повторювати)",
    )
    final_answer: str | None = Field(
        default=None,
        description="Лише для finish: повна відповідь користувачу українською з конкретними фактами з результатів",
    )


class PlanExecuteState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    goal: str
    plan: list[str]  # кроки плану; виконані лишаються на початку списку
    current_step: int  # індекс наступного кроку = скільки кроків виконано
    results: list[str]
    completed: bool
    final_answer: str | None
    pending_action: dict | None  # ризиковий виклик, що чекає рішення людини
    approval: dict | None  # рішення людини (update_state на breakpoint)
    started_at: float
    replans: int
    events: Annotated[list[dict], operator.add]  # журнал вузлів (траєкторія)


_llm: BaseChatModel | None = None


def get_llm() -> BaseChatModel:
    global _llm
    if _llm is None:
        _llm = create_llm()
    return _llm


def set_llm(llm: BaseChatModel | None) -> None:
    """Підмінити модель (тести, порівняння моделей)."""
    global _llm
    _llm = llm


def _sites_text() -> str:
    return "\n".join(f"  - {code} — {site['name']}" for code, site in inv.get_sites().items())


def _tool_catalog() -> str:
    return "\n".join(f"  - {t.name}: {t.description.splitlines()[0]}" for t in ALL_TOOLS)


def plan_text(steps: list[str], done: int = 0) -> str:
    lines = []
    for i, step in enumerate(steps):
        mark = "✔" if i < done else ("→" if i == done else "·")
        lines.append(f"  {mark} {i + 1}. {step}")
    return "\n".join(lines)


def format_step(step: PlanStep) -> str:
    return f"{step.description.strip()} [{step.tool}]"


def planner_prompt(today: date) -> str:
    return f"""Ти — планувальник агента мережевого інженера компанії NetCorp.
Сьогодні: {today.isoformat()} ({WEEKDAYS_UK[today.weekday()]}).
Майданчики:
{_sites_text()}

Інструменти, якими виконавець виконуватиме кроки:
{_tool_catalog()}

Склади план виконання запиту користувача.
Правила:
1. 1–{config.MAX_PLAN_STEPS} кроків. Простий запит — 1–2 кроки, не роздувай план.
2. Кожен крок — одна конкретна дія з одним інструментом. Вказуй відомі параметри (hostname, код майданчика, CIDR).
3. Факти про пристрої, IP-адреси, прошивки, гарантію беруться з інвентаризації: search_devices,
   get_device_details, get_subnet_usage, check_lifecycle.
4. Правила компанії (вікна обслуговування, мораторій, процедури, погодження змін, резервовані пари,
   політика заміни обладнання, стандарти IP-адрес та імен) є ЛИШЕ в базі знань — для них потрібен крок
   з search_knowledge. Якщо запит не стосується правил компанії, search_knowledge не додавай.
5. schedule_firmware_upgrade — ризикова дія, її підтверджує людина. Додавай її лише тоді, коли користувач
   прямо просить запланувати оновлення, і лише після кроків, що визначають цільову версію та вікно.
6. Не додавай крок «сформувати відповідь»: підсумок напише агент після виконання плану."""


EXECUTOR_RULES = """Ти працюєш як виконавець ОДНОГО кроку плану (Plan-and-Execute).
Виконай лише поточний крок. Наступні кроки система виконає окремо, тож не викликай інструменти для них.
Якщо потрібні дані вже є в результатах попередніх кроків, не викликай інструмент повторно.
Для schedule_firmware_upgrade: target_version — рекомендована версія з check_lifecycle, window_start — початок
найближчого вікна обслуговування за регламентом (дату бери з календаря), reason — коротке обґрунтування.
Коли крок виконано, відповідай БЕЗ виклику інструментів: 2–6 речень українською з усіма важливими фактами
(hostname, версії, дати, IP, id документів kb-NN). Якщо даних немає — так і напиши."""


def replanner_prompt(today: date) -> str:
    return f"""Ти — контролер виконання плану (replanner) агента мережевого інженера компанії NetCorp.
Сьогодні: {today.isoformat()} ({WEEKDAYS_UK[today.weekday()]}).
Після кожного кроку ти оцінюєш результати й вирішуєш, що робити далі:
- continue — результати узгоджуються з планом, і наступний крок ще потрібен;
- replan — результат показав, що невиконані кроки хибні, зайві або чогось бракує (пристрій не знайдено,
  з'явилися нові hostname, крок завершився помилкою). Тоді updated_steps — НОВИЙ список лише невиконаних кроків;
- finish — зібраних результатів достатньо для повної відповіді або решта кроків уже не має сенсу.
  Тоді final_answer — повна відповідь користувачу українською.
Правила:
1. Не завершуй, доки не виконано кроки, без яких відповідь неповна. Якщо користувач просив запланувати оновлення,
   крок зі schedule_firmware_upgrade ТРЕБА виконати (continue): перед виконанням система сама зупиниться і попросить
   людину підтвердити дію. Те, що крок «потребує підтвердження», — не причина завершувати план.
   Пропустити ризиковий крок можна лише тоді, коли результати показують, що він не потрібен або неможливий.
2. Не повторюй кроки, які вже виконано успішно.
3. Якщо оператор ВІДХИЛИВ ризикову дію — не пропонуй її знову. Обери finish і поясни, що дію не виконано,
   з якої причини і що можна зробити далі.
4. У final_answer наводь лише факти з результатів кроків (hostname, версії, дати, IP, id документів kb-NN),
   нічого не вигадуй. Якщо чогось з'ясувати не вдалося — прямо напиши про це."""


def last_user_request(state: dict) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def planner_node(state: PlanExecuteState) -> dict:
    """Скласти план для останнього запиту користувача (structured output Plan)."""
    started = time.monotonic()
    request = last_user_request(state)
    plan = invoke_structured(get_llm(), Plan, [
        SystemMessage(planner_prompt(date.today())),
        HumanMessage(f"Запит користувача: {request}"),
    ])
    if plan is None:
        plan = Plan(goal=request, steps=[])  # fallback: модель не повернула план — виконуємо одним кроком
    steps = [format_step(s) for s in plan.steps[: config.MAX_PLAN_STEPS]]
    if not steps:
        steps = [f"Відповісти на запит, використавши потрібні інструменти: {request} [none]"]

    return {
        "goal": plan.goal,
        "plan": steps,
        "current_step": 0,
        "results": [],
        "completed": False,
        "final_answer": None,
        "pending_action": None,
        "approval": None,
        "replans": 0,
        "messages": [AIMessage(content=f"Ціль: {plan.goal}\nПлан:\n{plan_text(steps)}", name="planner")],
        "events": [{
            "node": "planner",
            "request": request,
            "goal": plan.goal,
            "plan": steps,
            "llm_calls": 1,
            "duration_s": round(time.monotonic() - started, 2),
        }],
    }


def step_allows(step: str, tool_name: str) -> bool:
    """Чи призначено крок плану саме для цього інструмента (підказка в кінці: '[tool]')."""
    return step.rstrip().endswith(f"[{tool_name}]")


def executor_node(state: PlanExecuteState) -> dict:
    """Виконати поточний крок плану вкладеним ReAct-агентом (цикл LLM → tools → LLM із захистами)."""
    started = time.monotonic()
    step_idx = state["current_step"]
    plan = state["plan"]
    if step_idx >= len(plan):
        return {}
    step = plan[step_idx]

    # ризиковий інструмент доступний лише на кроці, запланованому саме для нього
    tools = [*DATA_TOOLS, search_knowledge]
    if step_allows(step, RISKY_TOOL_NAME):
        tools.append(schedule_firmware_upgrade)
    sub_agent = build_react_agent(
        llm=get_llm(),
        tools=tools,
        limits=SafetyLimits(max_steps=config.EXECUTOR_MAX_STEPS, timeout_seconds=config.EXECUTOR_TIMEOUT_SECONDS),
        checkpointer=False,  # вкладений агент живе лише в межах кроку; стан зберігає зовнішній граф
        hitl="defer",  # ризикову дію не виконує, а повертає зовнішньому графу (human_approval)
        system_extra=EXECUTOR_RULES,
    )
    previous = "\n".join(state.get("results", [])) or "немає"
    task = (
        f"Запит користувача: {last_user_request(state)}\n"
        f"Ціль: {state.get('goal', '')}\n"
        f"План (✔ виконано, → поточний, · виконає система пізніше):\n{plan_text(plan, step_idx)}\n\n"
        f"Результати попередніх кроків:\n{previous}\n\n"
        f"Поточний крок {step_idx + 1}: {step}"
    )
    logger = TrajectoryLogger(task)
    final = stream_with_logging(sub_agent, new_request(task), {"recursion_limit": config.GRAPH_RECURSION_LIMIT}, logger)

    event = {
        "node": "executor",
        "step": step_idx + 1,
        "description": step,
        "react_steps": final.get("step_count", 0),
        "llm_calls": final.get("step_count", 0),
        "stop_reason": final.get("stop_reason"),
        "tool_calls": extract_tool_calls(final.get("messages", [])),
        "react_trajectory": logger.steps,
    }
    pending = final.get("pending_action")
    if pending:
        event["tool_calls"][-1]["status"] = "awaiting_approval"
        event |= {"result": "очікує підтвердження людини", "duration_s": round(time.monotonic() - started, 2)}
        return {
            "pending_action": pending,
            "messages": [AIMessage(content=f"Крок {step_idx + 1}: потрібне підтвердження дії {pending['tool']}({pending['args']})",
                                   name="executor")],
            "events": [event],
        }

    summary = (final.get("final_answer") or "").strip() or "Виконавець не повернув підсумку"
    event |= {"result": summary, "duration_s": round(time.monotonic() - started, 2)}
    return {
        "current_step": step_idx + 1,
        "results": [*state.get("results", []), f"Крок {step_idx + 1} ({step}): {summary}"],
        "messages": [AIMessage(content=f"Крок {step_idx + 1}: {summary}", name="executor")],
        "events": [event],
    }


def human_approval_node(state: PlanExecuteState) -> dict:
    """Виконати або відхилити ризикову дію за рішенням людини.

    Граф скомпільовано з interrupt_before=["human_approval"], тож цей вузол запускається лише після того,
    як людина записала рішення в state["approval"] (submit_decision) і граф продовжено invoke(None).
    """
    action = state.get("pending_action")
    if not action:
        return {}
    started = time.monotonic()
    step_idx = state["current_step"]
    step_description = state["plan"][step_idx]
    result = apply_decision(action, state.get("approval"))
    return {
        "pending_action": None,
        "approval": None,
        "current_step": step_idx + 1,
        "results": [*state.get("results", []), f"Крок {step_idx + 1} ({step_description}): {result['summary']}"],
        "messages": [AIMessage(content=f"Крок {step_idx + 1}: {result['summary']}", name="human_approval")],
        "events": [{
            "node": "human_approval",
            "step": step_idx + 1,
            "tool": action["tool"],
            "proposed_args": action["args"],
            "decision": result["decision"],
            "executed_args": result["executed_args"],
            "status": result["status"],
            "result": result["summary"],
            "duration_s": round(time.monotonic() - started, 2),
        }],
    }


def _decide(state: PlanExecuteState, force_finish: str | None = None) -> ReplanDecision | None:
    plan, step_idx = state["plan"], state["current_step"]
    remaining = len(plan) - step_idx
    status = (
        f"Виконано кроків: {step_idx} з {len(plan)}. "
        + ("Усі кроки плану виконано: обери finish або replan, якщо для відповіді бракує даних."
           if remaining <= 0 else f"Залишилось: {remaining}.")
    )
    if force_finish:
        status += f"\nОБМЕЖЕННЯ: {force_finish} Обери finish і дай найкращу відповідь з наявних результатів."
    return invoke_structured(get_llm(), ReplanDecision, [
        SystemMessage(replanner_prompt(date.today())),
        HumanMessage(
            f"Запит користувача: {last_user_request(state)}\n"
            f"Ціль: {state.get('goal', '')}\n"
            f"План (✔ виконано, → наступний, · очікує):\n{plan_text(plan, step_idx)}\n\n"
            f"Результати виконаних кроків:\n" + "\n".join(state.get("results", [])) + f"\n\n{status}"
        ),
    ])


def replanner_node(state: PlanExecuteState) -> dict:
    """Після кожного кроку вирішити: continue / replan / finish (structured output ReplanDecision)."""
    started = time.monotonic()
    plan, step_idx = state["plan"], state["current_step"]
    replans = state.get("replans", 0)
    llm_calls = 1

    limit = f"виконано максимальну кількість кроків ({config.MAX_EXECUTED_STEPS})." if step_idx >= config.MAX_EXECUTED_STEPS else None
    decision = _decide(state, force_finish=limit)
    if decision is None:
        action = "continue" if step_idx < len(plan) else "finish"
        decision = ReplanDecision(reasoning="модель не повернула рішення у форматі схеми", action=action)
    raw_action = decision.action

    note = None
    if limit and decision.action != "finish":
        note = f"ліміт кроків ({config.MAX_EXECUTED_STEPS})"
        decision.action = "finish"
    if decision.action == "replan" and (not decision.updated_steps or replans >= config.MAX_REPLANS):
        note = "replan без нових кроків" if not decision.updated_steps else f"ліміт перепланувань ({config.MAX_REPLANS})"
        decision.action = "continue"
    if decision.action == "continue" and step_idx >= len(plan):
        note = (note + "; " if note else "") + "кроків не залишилось"
        decision.action = "finish"
    if decision.action == "finish" and not (decision.final_answer or "").strip():
        llm_calls += 1
        decision = _decide(state, force_finish="потрібна фінальна відповідь (final_answer).") or decision
        decision.action = "finish"
        if not (decision.final_answer or "").strip():
            decision.final_answer = "Не вдалося сформувати відповідь. Результати кроків:\n" + "\n".join(state.get("results", []))

    event = {
        "node": "replanner",
        "after_step": step_idx,
        "action": decision.action,
        "llm_action": raw_action,
        "reasoning": decision.reasoning,
        "llm_calls": llm_calls,
        "duration_s": round(time.monotonic() - started, 2),
    }
    if note:
        event["guard"] = note

    if decision.action == "finish":
        event["final_answer"] = decision.final_answer
        return {
            "completed": True,
            "final_answer": decision.final_answer,
            "messages": [AIMessage(content=decision.final_answer, name="replanner")],
            "events": [event],
        }
    if decision.action == "replan":
        new_steps = [format_step(s) for s in decision.updated_steps[: config.MAX_PLAN_STEPS]]
        new_plan = plan[:step_idx] + new_steps
        event["new_steps"] = new_steps
        return {
            "plan": new_plan,
            "replans": replans + 1,
            "messages": [AIMessage(content=f"План змінено ({decision.reasoning}):\n{plan_text(new_plan, step_idx)}",
                                   name="replanner")],
            "events": [event],
        }
    return {"events": [event]}


def route_after_executor(state: PlanExecuteState) -> Literal["human_approval", "replanner"]:
    return "human_approval" if state.get("pending_action") else "replanner"


def route_after_replanner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    return END if state.get("completed") else "executor"


def build_graph() -> StateGraph:
    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("human_approval", human_approval_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges("executor", route_after_executor)
    graph.add_edge("human_approval", "replanner")
    graph.add_conditional_edges("replanner", route_after_replanner)
    return graph


def build_app(checkpointer: Any = None) -> CompiledStateGraph:
    return build_graph().compile(
        checkpointer=checkpointer if checkpointer is not None else open_checkpointer(),
        interrupt_before=["human_approval"],
        name="plan_execute",
    )


def _short(value: Any, limit: int = 220) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def print_event(event: dict) -> None:
    node = event["node"]
    if node == "planner":
        print(f"\n[planner] {event['duration_s']} с\n  Ціль: {event['goal']}")
        for i, step in enumerate(event["plan"], 1):
            print(f"  {i}. {step}")
    elif node == "executor":
        stop = f", стоп: {event['stop_reason']}" if event.get("stop_reason") else ""
        print(f"\n[executor] Крок {event['step']}: {_short(event['description'], 160)} "
              f"({event['duration_s']} с, ReAct-кроків {event['react_steps']}{stop})")
        for call in event["tool_calls"]:
            print(f"  → {call['name']}({_short(call['args'], 140)}) [{call['status']}]")
        if not event["tool_calls"]:
            print("  → без інструментів")
        print(f"  Результат: {_short(event['result'], 400)}")
    elif node == "human_approval":
        print(f"\n[human_approval] рішення: {event['decision']['decision']} → {event['status']}")
        print(f"  {_short(event['result'], 400)}")
    elif node == "replanner":
        guard = f" (LLM: {event['llm_action']}, guard: {event['guard']})" if event.get("guard") else ""
        print(f"\n[replanner] {event['action']}{guard} ({event['duration_s']} с): {_short(event['reasoning'], 300)}")
        for i, step in enumerate(event.get("new_steps", []), event["after_step"] + 1):
            print(f"  новий {i}. {step}")


def stream_run(app: CompiledStateGraph, payload: Any, cfg: dict, verbose: bool = True,
               on_node: Callable[[str, dict], None] | None = None) -> None:
    """Прогнати граф до завершення або до breakpoint (durability="sync" — checkpoint після кожного вузла)."""
    for update in app.stream(payload, cfg, stream_mode="updates", durability="sync"):
        for node, data in update.items():
            if node.startswith("__") or not data:
                continue
            if verbose:
                for event in data.get("events", []):
                    print_event(event)
            if on_node:
                on_node(node, data)


def run_plan_execute(app: CompiledStateGraph, query: str | None, thread_id: str | None = None,
                     decide: Callable[[dict], Any] | None = ask_human, verbose: bool = True,
                     run_id: str | None = None, on_node: Callable[[str, dict], None] | None = None) -> dict:
    """Виконати запит. На кожному breakpoint перед human_approval питає рішення в decide(); None — лишити зупиненим."""
    thread_id = thread_id or f"pe-{uuid.uuid4().hex[:8]}"
    cfg = make_config(thread_id)
    payload: Any = {"messages": [HumanMessage(content=query)], "started_at": now_ts()} if query is not None else None
    started = time.monotonic()
    first = True
    while True:
        if payload is None:
            pending = pending_request(app, cfg)
            if pending:
                if decide is None:
                    break  # граф лишається на breakpoint, доки людина не прийме рішення
                if verbose:
                    print(f"\n[breakpoint] граф зупинено перед human_approval (interrupt_before), thread_id={thread_id}")
                    print(format_request(pending))
                approval = submit_decision(app, cfg, decide(pending))
                if verbose:
                    print(f"  Рішення людини: {json.dumps(approval, ensure_ascii=False)}")
            elif not first:
                break
        stream_run(app, payload, cfg, verbose=verbose, on_node=on_node)
        first, payload = False, None
    summary = export_run(app, thread_id, run_id=run_id)
    summary["duration_s"] = round(time.monotonic() - started, 1)
    if verbose:
        if summary["completed"]:
            print(f"\n=== Відповідь ({summary['duration_s']} с) ===\n{summary['final_answer']}")
        elif summary["waiting_for_human"]:
            print(f"\n=== Граф чекає рішення людини перед {summary['next']}, thread_id={thread_id} ===")
    return summary


def export_run(app: CompiledStateGraph, thread_id: str, run_id: str | None = None) -> dict:
    """Зібрати підсумок і траєкторію запуску з checkpoint (працює і після перезапуску процесу)."""
    snapshot = app.get_state(make_config(thread_id))
    values = snapshot.values
    events = values.get("events", [])
    last_planner = max((i for i, e in enumerate(events) if e["node"] == "planner"), default=0)
    events = events[last_planner:]  # події лише останнього запиту в цьому thread
    tools_used = [c["name"] for e in events if e["node"] == "executor" for c in e["tool_calls"]]
    return {
        "id": run_id or thread_id,
        "agent": "plan_execute",
        "model": model_name(get_llm()),
        "thread_id": thread_id,
        "query": last_user_request(values),
        "goal": values.get("goal"),
        "initial_plan": events[0]["plan"] if events and events[0]["node"] == "planner" else [],
        "final_plan": values.get("plan", []),
        "current_step": values.get("current_step", 0),
        "replans": values.get("replans", 0),
        "results": values.get("results", []),
        "completed": bool(values.get("completed")),
        "waiting_for_human": bool(snapshot.next and "human_approval" in snapshot.next),
        "next": list(snapshot.next),
        "final_answer": values.get("final_answer"),
        "tools_used": tools_used,
        "llm_calls": sum(e.get("llm_calls", 0) for e in events),
        "events": events,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan-and-Execute агент мережевого інженера NetCorp")
    parser.add_argument("query", nargs="?", default="Які комутатори у Львові мають застарілу прошивку або прострочену гарантію?")
    parser.add_argument("--thread", default=None, help="thread_id сесії (за замовчуванням новий)")
    parser.add_argument("--resume", action="store_true", help="продовжити перерваний запуск цього thread")
    args = parser.parse_args()

    thread_id = args.thread or f"cli-{uuid.uuid4().hex[:8]}"
    app = build_app()
    if args.resume:
        snapshot = app.get_state(make_config(thread_id))
        if not snapshot.next:
            print(f"У thread '{thread_id}' немає перерваного запуску")
            return
        print(f"Продовжуємо thread '{thread_id}' з вузла {snapshot.next}")
        run_plan_execute(app, None, thread_id)
        return
    print(f"thread_id: {thread_id}\nЗапит: {args.query}")
    run_plan_execute(app, args.query, thread_id)


if __name__ == "__main__":
    main()
