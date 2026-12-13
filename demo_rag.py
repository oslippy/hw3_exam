"""Демонстрація agentic RAG.

  retrieval — якість векторного пошуку в ChromaDB на контрольних запитах (правильний документ у топ-1 / топ-3);
  agent     — чи агент САМ вирішує, коли звертатися до бази знань (у промпті немає вказівки «шукай у KB»
              для конкретних запитів; рішення приймається лише за описом інструмента search_knowledge).

    python demo_rag.py            # обидві частини
    python demo_rag.py retrieval
    python demo_rag.py agent
"""

import sys

import knowledge
from logger import save_json, save_trajectory
from react_agent import build_react_agent, run_agent
from scenarios import RAG_TASKS, check_facts

RETRIEVAL_CASES = [
    ("Коли можна оновлювати прошивку в офісі Одеса?", "kb-01"),
    ("Чи можна робити зміни 28 грудня?", "kb-02"),
    ("Що зробити перед оновленням прошивки?", "kb-03"),
    ("Чи можна оновити обидва core-комутатори Києва за одну ніч?", "kb-04"),
    ("Хто погоджує оновлення прошивки core-комутатора?", "kb-05"),
    ("На що замінити FortiGate-60E?", "kb-06"),
    ("Яку IP-адресу дати новій точці доступу?", "kb-07"),
    ("Як правильно назвати новий комутатор доступу у Львові?", "kb-08"),
    ("Де зберігаються резервні копії конфігурацій?", "kb-09"),
    ("Чи можна підключатися до комутатора через Telnet?", "kb-10"),
    ("Скільки точок доступу можна оновлювати одночасно в Одесі?", "kb-11"),
    ("Кому дзвонити, якщо впав офіс?", "kb-12"),
]


def retrieval() -> dict:
    collection = knowledge.get_collection()
    print(f"Колекція '{collection.name}': {collection.count()} документів (ChromaDB, cosine), embeddings: "
          f"{knowledge.config.EMBEDDING_MODEL}\n")
    rows, top1, top3 = [], 0, 0
    for query, expected in RETRIEVAL_CASES:
        found = knowledge.search(query, top_k=3)
        ids = [d["id"] for d in found]
        top1 += ids[0] == expected
        top3 += expected in ids
        mark = "✓" if ids[0] == expected else ("~" if expected in ids else "✗")
        print(f"  {mark} {query}\n      очікувано {expected}; знайдено " + ", ".join(f"{d['id']} ({d['relevance']})" for d in found))
        rows.append({"query": query, "expected": expected, "found": [(d["id"], d["relevance"]) for d in found]})
    summary = {"cases": len(RETRIEVAL_CASES), "top1": top1, "top3": top3, "rows": rows}
    print(f"\nТоп-1: {top1}/{len(RETRIEVAL_CASES)}, топ-3: {top3}/{len(RETRIEVAL_CASES)}")
    save_json("rag_retrieval", summary)
    return summary


def agent() -> list[dict]:
    app = build_react_agent()
    records, table = [], []
    for task_id, task in RAG_TASKS.items():
        print(f"\n===== {task_id} ({task.level}): потрібна база знань — {'так' if task.needs_rag else 'ні'} =====")
        record = run_agent(app, task.query, run_id=f"rag-{task_id}")
        rag_calls = [c for c in record["tool_calls"] if c["name"] == "search_knowledge"]
        used_rag = bool(rag_calls)
        facts = check_facts(record["final_answer"], task.expected_facts)
        row = {"id": task_id, "needs_rag": task.needs_rag, "used_rag": used_rag,
               "decision_correct": used_rag == task.needs_rag, "rag_queries": [c["args"].get("query") for c in rag_calls],
               "tools": [c["name"] for c in record["tool_calls"]], "facts": facts}
        print(f"  використав search_knowledge: {used_rag} → рішення {'правильне' if row['decision_correct'] else 'хибне'}; "
              f"факти {facts['score']}")
        record |= {"scenario": task_id, "rag_decision": row}
        records.append(record)
        table.append(row)
    save_trajectory(records)
    save_json("rag_agent", table)
    return records


def main() -> None:
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("all", "retrieval"):
        retrieval()
    if part in ("all", "agent"):
        agent()


if __name__ == "__main__":
    main()
