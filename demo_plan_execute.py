"""Демонстрація Plan-and-Execute: складна задача, адаптація плану й відновлення після помилки.

    python demo_plan_execute.py                  # T3, PE-ADAPT, PE-RECOVER
    python demo_plan_execute.py T2 PE-ADAPT      # вибрані задачі
"""

import sys

import inventory as inv
import plan_execute
from logger import save_json, save_trajectory
from react_agent import open_checkpointer
from scenarios import PE_TASKS, TASKS, check_facts

ALL = {**TASKS, **PE_TASKS}


def main() -> None:
    ids = sys.argv[1:] or ["T3", "PE-ADAPT", "PE-RECOVER"]
    saver = open_checkpointer()
    app = plan_execute.build_app(saver)
    records = []
    for task_id in ids:
        task = ALL[task_id]
        thread = f"pe-{task_id}"
        saver.delete_thread(thread)
        print(f"\n===================== {task_id} ({task.level}) =====================\nЗапит: {task.query}")
        # ризикових кроків тут не очікується; якщо агент усе ж запропонує дію — відхиляємо її автоматично
        summary = plan_execute.run_plan_execute(
            app, task.query, thread_id=thread, run_id=f"pe-{task_id}",
            decide=lambda req: {"decision": "reject", "reason": "демо Plan-and-Execute: ризикові дії не виконуємо"},
        )
        summary["scenario"] = task_id
        summary["facts"] = check_facts(summary["final_answer"], task.expected_facts)
        print(f"  факти: {summary['facts']}")
        records.append(summary)
    save_trajectory(records)
    save_json("plan_execute_summary", [
        {k: r[k] for k in ("id", "query", "initial_plan", "final_plan", "replans", "tools_used", "llm_calls",
                           "duration_s", "facts", "final_answer")}
        | {"replanner_actions": [e["action"] for e in r["events"] if e["node"] == "replanner"]}
        for r in records
    ])
    print(f"\nЗаявок створено: {len(inv.load_change_requests())}")


if __name__ == "__main__":
    main()
