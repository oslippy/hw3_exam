"""Checkpointer (SqliteSaver): збереження стану, get_state(), відновлення після переривання."""

import pytest
from langchain_core.messages import AIMessage

from mock_llm import MockChatModel, tool_call
from react_agent import build_react_agent, make_config, open_checkpointer, run_agent
from tools import DOMAIN_TOOLS


class Crash(Exception):
    pass


def test_get_state_snapshot(db_path):
    saver = open_checkpointer(db_path)
    llm = MockChatModel(responses=[tool_call("search_devices", {"site": "ODESA-OF1"}), AIMessage(content="7")])
    app = build_react_agent(llm=llm, tools=DOMAIN_TOOLS, checkpointer=saver)
    run_agent(app, "Що в Одесі?", thread_id="p1", verbose=False)
    snapshot = app.get_state(make_config("p1"))
    assert snapshot.next == () and snapshot.values["final_answer"] == "7"
    assert snapshot.config["configurable"]["checkpoint_id"]
    history = list(app.get_state_history(make_config("p1")))
    assert len(history) >= 4  # checkpoint після кожного вузла
    saver.conn.close()


def test_resume_after_interruption(db_path):
    saver = open_checkpointer(db_path)
    llm = MockChatModel(responses=[tool_call("search_devices", {"site": "ODESA-OF1"})])
    app = build_react_agent(llm=llm, tools=DOMAIN_TOOLS, checkpointer=saver)

    def crash_after_tools(node, update):
        if node == "tools":
            raise Crash("процес упав")

    with pytest.raises(Crash):
        run_agent(app, "Що в Одесі?", thread_id="p2", verbose=False, on_node=crash_after_tools)
    saver.conn.close()

    # «новий процес»: стан читається з файлу, граф продовжує з вузла agent, tools не повторюються
    saver2 = open_checkpointer(db_path)
    llm2 = MockChatModel(responses=[AIMessage(content="В Одесі 7 пристроїв")])
    app2 = build_react_agent(llm=llm2, tools=DOMAIN_TOOLS, checkpointer=saver2)
    snapshot = app2.get_state(make_config("p2"))
    assert snapshot.next == ("agent",) and snapshot.values["step_count"] == 1
    record = run_agent(app2, None, thread_id="p2", verbose=False)
    assert record["final_answer"] == "В Одесі 7 пристроїв"
    assert [s["node_name"] for s in record["trajectory"]] == ["agent", "finalize"]
    assert llm2.calls == 1
    saver2.conn.close()


def test_threads_are_independent(db_path):
    saver = open_checkpointer(db_path)
    llm = MockChatModel(responses=[AIMessage(content="A"), AIMessage(content="B")])
    app = build_react_agent(llm=llm, tools=DOMAIN_TOOLS, checkpointer=saver)
    run_agent(app, "перший", thread_id="a", verbose=False)
    run_agent(app, "другий", thread_id="b", verbose=False)
    assert len(app.get_state(make_config("a")).values["messages"]) == 2
    assert app.get_state(make_config("new")).values == {}
    saver.conn.close()
