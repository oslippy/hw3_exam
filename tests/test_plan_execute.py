"""Plan-and-Execute: planner → executor (вкладений ReAct) → replanner, replan і HITL через interrupt_before."""

from langchain_core.messages import AIMessage

import inventory as inv
from conftest import UPGRADE_ARGS
from mock_llm import MockChatModel, tool_call
from plan_execute import Plan, PlanStep, ReplanDecision, build_app, run_plan_execute
from react_agent import make_config, open_checkpointer


def plan(*steps: tuple[str, str]) -> Plan:
    return Plan(goal="Тестова ціль", steps=[PlanStep(description=d, tool=t) for d, t in steps])


def decision(action: str, **kwargs) -> ReplanDecision:
    return ReplanDecision(reasoning=f"тест: {action}", action=action, **kwargs)


def make_app(db_path):
    saver = open_checkpointer(db_path)
    return build_app(saver), saver


def test_plan_execute_happy_path(db_path, pe_llm):
    pe_llm(MockChatModel(
        responses=[
            tool_call("search_devices", {"site": "ODESA-OF1", "role": "core"}), AIMessage(content="Core: odesa-core-sw01"),
            tool_call("check_lifecycle", {"hostnames": ["odesa-core-sw01"]}), AIMessage(content="Прошивка 17.9.4a застаріла"),
        ],
        structured={
            "Plan": [plan(("Знайти core-комутатор Одеси", "search_devices"), ("Перевірити прошивку", "check_lifecycle"))],
            "ReplanDecision": [decision("continue"), decision("finish", final_answer="odesa-core-sw01: оновити до 17.12.4")],
        },
    ))
    app, saver = make_app(db_path)
    summary = run_plan_execute(app, "Чи актуальна прошивка core-комутатора в Одесі?", thread_id="pe1", verbose=False)
    assert summary["completed"] and summary["final_answer"].startswith("odesa-core-sw01")
    assert [e["node"] for e in summary["events"]] == ["planner", "executor", "replanner", "executor", "replanner"]
    assert summary["tools_used"] == ["search_devices", "check_lifecycle"]
    # кожен крок виконав вкладений ReAct-агент (власна траєкторія agent → tools → agent → finalize)
    executor = summary["events"][1]
    assert [s["node_name"] for s in executor["react_trajectory"]] == ["agent", "tools", "agent", "finalize"]
    assert summary["llm_calls"] == 1 + 2 + 2 + 2  # planner + 2 replanner + 2×2 кроки ReAct
    saver.conn.close()


def test_replan_replaces_remaining_steps(db_path, pe_llm):
    pe_llm(MockChatModel(
        responses=[AIMessage(content="kyiv-core-sw03 не знайдено, є kyiv-core-sw01/02"), AIMessage(content="Знайдено 2")],
        structured={
            "Plan": [plan(("Картка kyiv-core-sw03", "get_device_details"), ("Сусіди", "get_device_details"))],
            "ReplanDecision": [
                decision("replan", updated_steps=[PlanStep(description="Знайти core-комутатори Києва", tool="search_devices")]),
                decision("finish", final_answer="Пристрою немає"),
            ],
        },
    ))
    app, saver = make_app(db_path)
    summary = run_plan_execute(app, "Прошивка kyiv-core-sw03", thread_id="pe2", verbose=False)
    assert summary["replans"] == 1
    assert summary["final_plan"][1] == "Знайти core-комутатори Києва [search_devices]"
    assert summary["final_plan"][0] == summary["initial_plan"][0]  # виконаний крок лишився
    saver.conn.close()


def _upgrade_llm():
    return MockChatModel(
        responses=[tool_call("schedule_firmware_upgrade", UPGRADE_ARGS)],
        structured={
            "Plan": [plan(("Запланувати оновлення odesa-core-sw01", "schedule_firmware_upgrade"))],
            "ReplanDecision": [decision("finish", final_answer="Підсумок")],
        },
    )


def test_pe_hitl_breakpoint_and_approve(db_path, pe_llm):
    pe_llm(_upgrade_llm())
    app, saver = make_app(db_path)
    waiting = run_plan_execute(app, "Заплануй оновлення odesa-core-sw01", thread_id="pe3", decide=None, verbose=False)
    assert waiting["waiting_for_human"] and app.get_state(make_config("pe3")).next == ("human_approval",)
    assert inv.load_change_requests() == []
    done = run_plan_execute(app, None, thread_id="pe3", decide=lambda p: {"decision": "approve"}, verbose=False)
    assert done["completed"] and len(inv.load_change_requests()) == 1
    assert [e["status"] for e in done["events"] if e["node"] == "human_approval"] == ["executed"]
    saver.conn.close()


def test_pe_hitl_reject(db_path, pe_llm):
    pe_llm(_upgrade_llm())
    app, saver = make_app(db_path)
    done = run_plan_execute(app, "Заплануй оновлення odesa-core-sw01", thread_id="pe4",
                            decide=lambda p: {"decision": "reject", "reason": "немає погодження CAB"}, verbose=False)
    assert done["completed"] and inv.load_change_requests() == []
    assert "немає погодження CAB" in done["results"][0]
    saver.conn.close()


def test_risky_tool_unavailable_on_other_steps(db_path, pe_llm):
    pe_llm(MockChatModel(
        responses=[tool_call("schedule_firmware_upgrade", UPGRADE_ARGS), AIMessage(content="Перевірено")],
        structured={
            "Plan": [plan(("Перевірити прошивку", "check_lifecycle"))],
            "ReplanDecision": [decision("finish", final_answer="ok")],
        },
    ))
    app, saver = make_app(db_path)
    summary = run_plan_execute(app, "Перевір прошивку", thread_id="pe5", decide=lambda p: 1 / 0, verbose=False)
    assert summary["completed"] and inv.load_change_requests() == []
    assert summary["events"][1]["tool_calls"][0]["status"] == "error"  # tool не прив'язаний до кроку
    saver.conn.close()
