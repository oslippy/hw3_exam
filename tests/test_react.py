"""ReAct-цикл LLM → tools → LLM і захисні механізми (max_steps, timeout, детекція повторів)."""

from langchain_core.messages import AIMessage, ToolMessage

from mock_llm import MockChatModel, tool_call
from react_agent import build_react_agent, make_config, new_request, run_agent
from safety import SafetyLimits, find_repeated_call
from tools import DOMAIN_TOOLS


def nodes(record: dict) -> list[str]:
    return [step["node_name"] for step in record["trajectory"]]


def test_basic_react_cycle():
    llm = MockChatModel(responses=[
        tool_call("get_device_details", {"hostname": "kyiv-core-sw01"}),
        AIMessage(content="IP керування kyiv-core-sw01 — 10.10.0.2"),
    ])
    record = run_agent(build_react_agent(llm=llm, tools=DOMAIN_TOOLS), "Яка IP у kyiv-core-sw01?", verbose=False)
    assert nodes(record) == ["agent", "tools", "agent", "finalize"]
    assert record["tool_calls"] == [{"name": "get_device_details", "args": {"hostname": "kyiv-core-sw01"}, "status": "ok"}]
    assert record["final_answer"].startswith("IP керування") and record["stop_reason"] is None
    assert set(record["trajectory"][0]) == {"step_number", "node_name", "input", "output", "tool_calls", "timestamp", "duration_ms"}
    tool_output = record["trajectory"][1]["output"][0]
    assert tool_output["status"] == "ok" and '"status": "ok"' in tool_output["content"]


def test_validation_error_is_returned_to_llm_and_fixed():
    llm = MockChatModel(responses=[
        tool_call("get_device_details", {"hostname": "10.10.0.21"}),
        tool_call("get_device_details", {"hostname": "kyiv-fw01"}),
        AIMessage(content="Готово"),
    ])
    record = run_agent(build_react_agent(llm=llm, tools=DOMAIN_TOOLS), "Що за пристрій 10.10.0.21?", verbose=False)
    assert [c["status"] for c in record["tool_calls"]] == ["validation_error", "ok"]
    # друга відповідь LLM бачила JSON-помилку валідації
    tool_msg = [m for m in llm.inputs[1] if isinstance(m, ToolMessage)][0]
    assert '"code": "validation_error"' in tool_msg.content


def test_max_steps_guard():
    llm = MockChatModel(responses=[
        tool_call("search_devices", {"site": "KYIV-DC1"}),
        tool_call("search_devices", {"site": "LVIV-DC1"}),
        tool_call("search_devices", {"site": "ODESA-OF1"}),
    ], cycle=True)
    app = build_react_agent(llm=llm, tools=DOMAIN_TOOLS, limits=SafetyLimits(max_steps=4, loop_threshold=99))
    record = run_agent(app, "Повний аудит", verbose=False)
    assert record["stop_reason"] == "max_steps" and record["agent_steps"] == 4 and llm.calls == 4
    assert record["final_answer"].startswith("Відповідь неповна") and "Що вдалося з'ясувати" in record["final_answer"]


def test_default_limits_match_assignment():
    limits = SafetyLimits()
    assert (limits.max_steps, limits.timeout_seconds) == (10, 120.0)


def test_loop_detection_stops_repeated_call():
    call = tool_call("get_device_details", {"hostname": "odesa-core-sw01"})
    llm = MockChatModel(responses=[call, tool_call("search_devices", {"site": "ODESA-OF1"}), call, call,
                                   AIMessage(content="сюди не дійде")])
    record = run_agent(build_react_agent(llm=llm, tools=DOMAIN_TOOLS), "Прошивка odesa-core-sw01?", verbose=False)
    assert record["stop_reason"] == "loop_detected"
    # третій однаковий виклик (не поспіль із першим) не виконано
    assert [c["status"] for c in record["tool_calls"]] == ["ok", "ok", "ok", "not_executed"]


def test_find_repeated_call_counts_only_current_request():
    from langchain_core.messages import HumanMessage
    call = tool_call("search_devices", {"site": "KYIV-DC1"})
    history = [HumanMessage("перший запит"), call, call, HumanMessage("другий запит"), call]
    assert find_repeated_call(history, threshold=3) is None
    assert find_repeated_call(history, threshold=1)["repeats"] == 1


def test_timeout_guard_with_slow_llm():
    llm = MockChatModel(responses=[
        tool_call("search_devices", {"site": "ODESA-OF1"}),
        tool_call("get_subnet_usage", {"site": "ODESA-OF1"}),
        AIMessage(content="10.30.0.10"),
    ], delay_seconds=0.4)
    app = build_react_agent(llm=llm, tools=DOMAIN_TOOLS, limits=SafetyLimits(timeout_seconds=1.0))
    record = run_agent(app, "Вільна IP в Одесі", verbose=False)
    assert record["stop_reason"] == "timeout"
    assert record["duration_ms"] < 2000


def test_history_is_kept_between_requests_in_thread():
    llm = MockChatModel(responses=[
        tool_call("get_device_details", {"hostname": "kyiv-core-sw01"}), AIMessage(content="IP 10.10.0.2"),
        AIMessage(content="Прошивка 17.9.4a"),
    ])
    app = build_react_agent(llm=llm, tools=DOMAIN_TOOLS)
    run_agent(app, "Яка IP у kyiv-core-sw01?", thread_id="t1", verbose=False)
    second = run_agent(app, "А прошивка?", thread_id="t1", verbose=False)
    assert second["agent_steps"] == 1  # лічильник кроків скидається для нового запиту
    # друга відповідь LLM бачила історію першого запиту
    assert any("IP 10.10.0.2" in str(m.content) for m in llm.inputs[-1])


def test_dangling_tool_calls_are_closed_after_stop():
    call = tool_call("get_device_details", {"hostname": "kyiv-fw01"})
    llm = MockChatModel(responses=[call, call, call])
    app = build_react_agent(llm=llm, tools=DOMAIN_TOOLS)
    run_agent(app, "x", thread_id="t2", verbose=False)
    messages = app.get_state(make_config("t2")).values["messages"]
    called = {c["id"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls}
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    assert called == answered  # історія коректна для наступного запиту до API
