"""Демонстрація ReAct-агента: живі запити на NVIDIA + захисні механізми на мок-LLM.

Результат — записи в trajectory.json (id react-*), підсумок у results/react_summary.json.

    python demo_react.py            # усе
    python demo_react.py T1 T3      # лише вибрані живі задачі
    python demo_react.py guards     # лише захисні механізми (без API)
"""

import sys

from langchain_core.messages import AIMessage

import config
from logger import save_json, save_trajectory
from mock_llm import MockChatModel, tool_call
from react_agent import build_react_agent, run_agent
from safety import SafetyLimits
from scenarios import TASKS, check_facts
from tools import DOMAIN_TOOLS


def live(task_ids: list[str]) -> list[dict]:
    """Живі запити до моделі NVIDIA."""
    app = build_react_agent()
    records = []
    for task_id in task_ids:
        task = TASKS[task_id]
        print(f"\n===== {task.id} ({task.level}) =====")
        record = run_agent(app, task.query, run_id=f"react-{task.id}")
        record["scenario"] = task.id
        record["facts"] = check_facts(record["final_answer"], task.expected_facts)
        print(f"  факти: {record['facts']}")
        records.append(record)
    return records


# захисні механізми показано на моку: справжня модель на наших запитах у ліміти не впирається
GUARD_SCENARIOS = {
    "max_steps": dict(
        title=f"max_steps = {config.MAX_STEPS}: агент обходить майданчики й не відповідає",
        query="Проведи повний аудит усього мережевого обладнання компанії.",
        llm=lambda: MockChatModel(responses=[
            tool_call("search_devices", {"site": "KYIV-DC1"}),
            tool_call("search_devices", {"site": "LVIV-DC1"}),
            tool_call("search_devices", {"site": "ODESA-OF1"}),
            tool_call("check_lifecycle", {"hostnames": ["kyiv-core-sw01", "lviv-core-sw01", "odesa-core-sw01"]}),
            tool_call("get_subnet_usage", {"site": "KYIV-DC1"}),
            tool_call("get_subnet_usage", {"site": "LVIV-DC1"}),
            tool_call("get_subnet_usage", {"site": "ODESA-OF1"}),
            tool_call("get_device_details", {"hostname": "kyiv-fw01"}),
            tool_call("get_device_details", {"hostname": "lviv-core-sw01"}),
            tool_call("get_device_details", {"hostname": "odesa-fw01"}),
            AIMessage(content="сюди агент не дійде"),
        ]),
        limits=SafetyLimits(),
    ),
    "loop_detected": dict(
        title=f"Детекція повторів: той самий виклик {config.LOOP_THRESHOLD} рази (не поспіль)",
        query="Яка прошивка на core-комутаторі в Одесі?",
        llm=lambda: MockChatModel(responses=[
            tool_call("get_device_details", {"hostname": "odesa-core-sw01"}),
            tool_call("search_devices", {"site": "ODESA-OF1", "role": "core"}),
            tool_call("get_device_details", {"hostname": "odesa-core-sw01"}),
            tool_call("get_device_details", {"hostname": "odesa-core-sw01"}),
            AIMessage(content="сюди агент не дійде"),
        ]),
        limits=SafetyLimits(),
    ),
    "timeout": dict(
        title="timeout = 5 с: повільна модель (2 с на кожен крок)",
        query="Знайди вільну IP-адресу в мережі керування Одеси.",
        llm=lambda: MockChatModel(responses=[
            tool_call("search_devices", {"site": "ODESA-OF1"}),
            tool_call("get_subnet_usage", {"site": "ODESA-OF1"}),
            AIMessage(content="Перша вільна адреса — 10.30.0.8"),
        ], delay_seconds=2.0),
        limits=SafetyLimits(timeout_seconds=5),
    ),
}


def guards() -> list[dict]:
    records = []
    for key, scenario in GUARD_SCENARIOS.items():
        print(f"\n===== guard: {scenario['title']} =====")
        app = build_react_agent(llm=scenario["llm"](), tools=DOMAIN_TOOLS, limits=scenario["limits"])
        record = run_agent(app, scenario["query"], run_id=f"react-guard-{key}")
        record |= {"scenario": f"guard-{key}", "title": scenario["title"]}
        print("  вузли: " + " → ".join(step["node_name"] for step in record["trajectory"]))
        records.append(record)
    return records


def main() -> None:
    args = sys.argv[1:]
    records = []
    if not args or any(a in TASKS for a in args):
        records += live([a for a in args if a in TASKS] or ["T1", "T3"])
    if not args or "guards" in args:
        records += guards()
    path = save_trajectory(records)
    save_json("react_summary", [
        {k: r.get(k) for k in ("id", "scenario", "query", "agent_steps", "stop_reason", "duration_ms", "tool_calls", "facts", "final_answer")}
        for r in records
    ])
    print(f"\nТраєкторії {len(records)} запусків збережено в {path}")


if __name__ == "__main__":
    main()
