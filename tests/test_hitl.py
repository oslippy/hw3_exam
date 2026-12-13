"""Human-in-the-Loop: interrupt_before перед risky_tools, approve / reject, відновлення після рестарту."""

import json

from langchain_core.messages import AIMessage, ToolMessage

import inventory as inv
from conftest import UPGRADE_ARGS
from hitl import normalize_decision, pending_request, submit_decision
from mock_llm import MockChatModel, tool_call
from react_agent import build_react_agent, make_config, open_checkpointer, run_agent
from tools import DOMAIN_TOOLS


def upgrade_llm(final: str = "Готово") -> MockChatModel:
    return MockChatModel(responses=[tool_call("schedule_firmware_upgrade", UPGRADE_ARGS), AIMessage(content=final)])


def test_graph_stops_before_risky_tools():
    app = build_react_agent(llm=upgrade_llm(), tools=DOMAIN_TOOLS)
    record = run_agent(app, "Заплануй оновлення odesa-core-sw01", thread_id="h1", decide=None, verbose=False)
    snapshot = app.get_state(make_config("h1"))
    assert snapshot.next == ("risky_tools",) and record["waiting_for_human"]
    assert snapshot.values["pending_action"]["details"]["hostname"] == "odesa-core-sw01"
    assert inv.load_change_requests() == []  # до рішення людини нічого не виконано


def test_approve_executes_tool():
    app = build_react_agent(llm=upgrade_llm(), tools=DOMAIN_TOOLS)
    record = run_agent(app, "Заплануй оновлення", thread_id="h2", decide=lambda p: {"decision": "approve"}, verbose=False)
    assert [c["status"] for c in record["tool_calls"]] == ["ok"]
    assert len(inv.load_change_requests()) == 1
    assert app.get_state(make_config("h2")).values["hitl_history"][0]["status"] == "executed"


def test_reject_does_not_execute_and_llm_sees_reason():
    llm = upgrade_llm("Оновлення не заплановано: оператор відхилив")
    app = build_react_agent(llm=llm, tools=DOMAIN_TOOLS)
    record = run_agent(app, "Заплануй оновлення", thread_id="h3",
                       decide=lambda p: {"decision": "reject", "reason": "офіс працює в суботу"}, verbose=False)
    assert inv.load_change_requests() == []
    assert record["tool_calls"][0]["status"] == "rejected_by_human"
    tool_msg = [m for m in llm.inputs[1] if isinstance(m, ToolMessage)][0]
    assert "офіс працює в суботу" in json.loads(tool_msg.content)["error"]


def test_resume_without_decision_is_reject():
    app = build_react_agent(llm=upgrade_llm(), tools=DOMAIN_TOOLS)
    cfg = make_config("h5")
    run_agent(app, "Заплануй оновлення", thread_id="h5", decide=None, verbose=False)
    app.invoke(None, cfg)  # продовжили без рішення людини
    assert inv.load_change_requests() == []


def test_invalid_risky_call_never_reaches_human():
    llm = MockChatModel(responses=[
        tool_call("schedule_firmware_upgrade", {**UPGRADE_ARGS, "target_version": "99.9"}),
        AIMessage(content="Версія не затверджена"),
    ])
    app = build_react_agent(llm=llm, tools=DOMAIN_TOOLS)
    record = run_agent(app, "Онови на 99.9", thread_id="h6", decide=lambda p: 1 / 0, verbose=False)
    assert record["tool_calls"][0]["status"] == "rejected_by_system"
    assert "human_decision" not in [s["node_name"] for s in record["trajectory"]]


def test_breakpoint_survives_process_restart(db_path):
    # процес 1: агент дійшов до breakpoint і «впав»
    saver = open_checkpointer(db_path)
    app = build_react_agent(llm=upgrade_llm(), tools=DOMAIN_TOOLS, checkpointer=saver)
    run_agent(app, "Заплануй оновлення", thread_id="h7", decide=None, verbose=False)
    saver.conn.close()
    # процес 2: новий граф на тому самому файлі бачить ризикову дію і отримує рішення
    llm2 = MockChatModel(responses=[AIMessage(content="Заплановано")])
    saver2 = open_checkpointer(db_path)
    app2 = build_react_agent(llm=llm2, tools=DOMAIN_TOOLS, checkpointer=saver2)
    cfg = make_config("h7")
    assert pending_request(app2, cfg)["args"]["hostname"] == "odesa-core-sw01"
    submit_decision(app2, cfg, {"approved": True})
    app2.invoke(None, cfg)
    assert len(inv.load_change_requests()) == 1 and llm2.calls == 1  # LLM до рішення не викликалась повторно
    saver2.conn.close()


def test_normalize_decision_formats():
    assert normalize_decision({"approved": False, "reason": "ні"}) == {"decision": "reject", "reason": "ні"}
    assert normalize_decision("approve")["decision"] == "approve"
    assert normalize_decision({"decision": "maybe"})["decision"] == "reject"
    assert normalize_decision(None)["decision"] == "reject"  # немає рішення — дія не виконується


def test_resume_call_without_decide_keeps_breakpoint():
    app = build_react_agent(llm=upgrade_llm(), tools=DOMAIN_TOOLS)
    run_agent(app, "Заплануй оновлення", thread_id="h8", decide=None, verbose=False)
    record = run_agent(app, None, thread_id="h8", decide=None, verbose=False)
    assert record["waiting_for_human"] and inv.load_change_requests() == []
