"""Демонстрація Human-in-the-Loop (interrupt_before) для ризикового schedule_firmware_upgrade.

Сценарії (рішення «людини» задано скриптом, щоб прогін був відтворюваним):
  react-approve — оператор підтверджує дію → заявка створена;
  react-reject  — оператор відхиляє дію → нічого не виконано, агент пояснює відмову.

    python demo_hitl.py                  # обидва сценарії
    python demo_hitl.py react-reject     # один сценарій
"""

import sys

import inventory as inv
from logger import save_json, save_trajectory
from react_agent import build_react_agent, make_config, open_checkpointer, run_agent

SCENARIOS = {
    "react-approve": dict(
        query="Заплануй оновлення прошивки core-комутатора в офісі Одеса (odesa-core-sw01) у найближче вікно обслуговування.",
        decision={"decision": "approve"},
    ),
    "react-reject": dict(
        query="Заплануй оновлення прошивки lviv-core-sw01 у найближче вікно обслуговування.",
        decision={"decision": "reject", "reason": "Це єдиний core-комутатор ЦОД Львів; спершу потрібне погодження CAB і резервний план"},
    ),
}


def run_scenario(name: str, saver) -> dict:
    scenario = SCENARIOS[name]
    print(f"\n===================== {name} =====================\nЗапит: {scenario['query']}")
    app = build_react_agent(checkpointer=saver)
    thread = f"hitl-{name}"
    record = run_agent(app, scenario["query"], thread_id=thread, decide=lambda request: scenario["decision"],
                       run_id=thread)
    record["hitl_history"] = app.get_state(make_config(thread)).values.get("hitl_history", [])
    record["scenario"] = name
    return record


def main() -> None:
    names = sys.argv[1:] or list(SCENARIOS)
    saver = open_checkpointer()
    inv.reset_change_requests()
    for name in names:
        saver.delete_thread(f"hitl-{name}")
    records = [run_scenario(name, saver) for name in names]
    save_trajectory(records)
    save_json("hitl_summary", {
        "scenarios": [{"scenario": r["scenario"], "query": r["query"], "hitl": r["hitl_history"],
                       "final_answer": r["final_answer"]} for r in records],
        "change_requests": inv.load_change_requests(),
    })
    print("\nЗаявки після демо:")
    for cr in inv.load_change_requests():
        print(f"  {cr['id']}: {cr['hostname']} {cr['from_version']} → {cr['to_version']} на {cr['window_start']}")


if __name__ == "__main__":
    main()
