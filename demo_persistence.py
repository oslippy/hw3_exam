"""Демонстрація checkpointer (SqliteSaver): збереження стану, відновлення після падіння, get_state().

Кожен етап запускається ОКРЕМИМ процесом Python; спільний між ними лише файл agent_state.db.
  1. memory  — два запити в одному thread: другий («А яка в нього прошивка?») спирається на історію першого;
  2. crash   — запит, процес «падає» (os._exit) одразу після першого виконання tools;
  3. inspect — новий процес читає знімок стану: get_state() (next, values, checkpoint) і get_state_history();
  4. resume  — новий процес продовжує граф з checkpoint: app.invoke(None) без повторення виконаних tools.

    python demo_persistence.py           # усі етапи
    python demo_persistence.py inspect   # окремий етап
"""

import os
import subprocess
import sys

from langchain_core.messages import HumanMessage, ToolMessage

from logger import save_json, save_trajectory
from react_agent import build_react_agent, make_config, open_checkpointer, run_agent

MEMORY_THREAD = "persist-memory"
CRASH_THREAD = "persist-crash"
CRASH_QUERY = ("Які пристрої в ЦОД Львів мають застарілу прошивку? Перевір усі пристрої майданчика "
               "і для кожного назви рекомендовану версію.")
STAGES = ("memory", "crash", "inspect", "resume")


def snapshot_view(app, thread_id: str) -> dict:
    """Знімок стану thread з SqliteSaver."""
    cfg = make_config(thread_id)
    snapshot = app.get_state(cfg)
    values = snapshot.values
    messages = values.get("messages", [])
    history = list(app.get_state_history(cfg))
    return {
        "thread_id": thread_id,
        "checkpoint_id": snapshot.config["configurable"]["checkpoint_id"] if values else None,
        "created_at": snapshot.created_at,
        "next": list(snapshot.next),
        "checkpoints_total": len(history),
        "messages_total": len(messages),
        "user_requests": [m.content for m in messages if isinstance(m, HumanMessage)],
        "tool_results": [m.name for m in messages if isinstance(m, ToolMessage)],
        "step_count": values.get("step_count"),
        "stop_reason": values.get("stop_reason"),
        "final_answer": values.get("final_answer"),
        "last_nodes": [f"{h.metadata.get('source')}:{h.metadata.get('step')}" for h in history[:6]],
    }


def print_snapshot(view: dict) -> None:
    print(f"  checkpoint: {view['checkpoint_id']} ({view['created_at']}), усього checkpoints: {view['checkpoints_total']}")
    print(f"  наступний вузол: {view['next'] or '— (запит завершено)'}; кроків LLM: {view['step_count']}")
    print(f"  повідомлень в історії: {view['messages_total']}; виконані tools: {view['tool_results']}")
    print(f"  запити користувача в thread: {view['user_requests']}")


def stage_memory(saver) -> None:
    app = build_react_agent(checkpointer=saver)
    saver.delete_thread(MEMORY_THREAD)
    first = run_agent(app, "Яка IP-адреса керування у комутатора kyiv-core-sw01?", thread_id=MEMORY_THREAD,
                      run_id="persist-memory-1")
    # другий запит без hostname: агент має взяти його з історії thread
    second = run_agent(app, "А яка в нього прошивка і чи вона актуальна?", thread_id=MEMORY_THREAD,
                       run_id="persist-memory-2")
    print("\nСтан thread після двох запитів (get_state):")
    view = snapshot_view(app, MEMORY_THREAD)
    print_snapshot(view)
    save_trajectory([first, second])
    save_json("persistence_memory", {"requests": [first["final_answer"], second["final_answer"]],
                                     "second_tool_calls": second["tool_calls"], "snapshot": view})


def stage_crash(saver) -> None:
    app = build_react_agent(checkpointer=saver)
    saver.delete_thread(CRASH_THREAD)

    def crash(node: str, update: dict) -> None:
        if node == "tools":
            print("\n!!! процес аварійно завершується (os._exit(137)) одразу після вузла tools")
            sys.stdout.flush()
            os._exit(137)  # без очищення, як kill -9: зберігся лише checkpoint у файлі

    run_agent(app, CRASH_QUERY, thread_id=CRASH_THREAD, run_id="persist-crash", on_node=crash)


def stage_inspect(saver) -> None:
    app = build_react_agent(checkpointer=saver)
    view = snapshot_view(app, CRASH_THREAD)
    print(f"Стан thread_id={CRASH_THREAD}, прочитаний новим процесом з agent_state.db:")
    print_snapshot(view)
    print(f"  останні checkpoints (source:step): {view['last_nodes']}")
    other = app.get_state(make_config("persist-never-used"))
    print(f"  thread, якого ще не було: values={other.values}, next={other.next}")
    save_json("persistence_after_crash", view)


def stage_resume(saver) -> None:
    app = build_react_agent(checkpointer=saver)
    before = snapshot_view(app, CRASH_THREAD)
    print(f"Продовжуємо thread {CRASH_THREAD} з вузла {before['next']} (app.invoke(None) через run_agent)")
    record = run_agent(app, None, thread_id=CRASH_THREAD, run_id="persist-resume")
    after = snapshot_view(app, CRASH_THREAD)
    print_snapshot(after)
    repeated = [c for c in record["tool_calls"] if c["status"] == "ok"]
    nodes = [s["node_name"] for s in record["trajectory"]]
    print(f"  вузли після відновлення: {' → '.join(nodes)}")
    save_trajectory(record)
    save_json("persistence_resume", {"before": before, "after": after, "nodes_after_resume": nodes,
                                     "tool_calls_in_request": repeated, "final_answer": record["final_answer"]})


def run_stage(stage: str) -> int:
    print(f"\n========== етап {stage} (новий процес) ==========", flush=True)
    return subprocess.run([sys.executable, "-u", __file__, stage]).returncode


def main() -> None:
    if len(sys.argv) > 1:
        stage = sys.argv[1]
        saver = open_checkpointer()
        {"memory": stage_memory, "crash": stage_crash, "inspect": stage_inspect, "resume": stage_resume}[stage](saver)
        return
    for stage in STAGES:
        code = run_stage(stage)
        print(f"[етап {stage}: код завершення процесу {code}]")


if __name__ == "__main__":
    main()
