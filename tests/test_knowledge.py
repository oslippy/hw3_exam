"""Agentic RAG: база знань у ChromaDB, інструмент search_knowledge і рішення агента."""

import json

from langchain_core.messages import AIMessage

import knowledge
from mock_llm import MockChatModel, tool_call
from react_agent import ALL_TOOLS, build_react_agent, run_agent


def test_knowledge_base_has_at_least_8_documents():
    docs = knowledge.load_documents()
    assert len(docs) >= 8
    assert knowledge.get_collection().count() == len(docs)


def test_search_finds_relevant_document():
    found = knowledge.search("вікно обслуговування офіс Одеса субота", top_k=3)
    assert found[0]["id"] == "kb-01"
    assert 0 <= found[0]["relevance"] <= 1


def test_search_knowledge_tool_standard_format():
    data = json.loads(knowledge.search_knowledge.invoke({"query": "мораторій на зміни наприкінці року"}))
    assert data["status"] == "ok"
    assert any(doc["id"] == "kb-02" for doc in data["data"]["results"])


def test_agent_uses_rag_tool_in_react_loop():
    llm = MockChatModel(responses=[
        tool_call("search_knowledge", {"query": "хто погоджує оновлення core-комутатора"}),
        AIMessage(content="Погоджує CAB (kb-05)"),
    ])
    record = run_agent(build_react_agent(llm=llm, tools=ALL_TOOLS), "Хто погоджує оновлення?", verbose=False)
    assert record["tool_calls"][0] == {"name": "search_knowledge",
                                       "args": {"query": "хто погоджує оновлення core-комутатора"}, "status": "ok"}
