"""Human-in-the-Loop для ризикового інструмента schedule_firmware_upgrade.

Механізм — статичний breakpoint interrupt_before:
  1. LLM просить ризиковий виклик; вузол agent / executor перевіряє параметри (preview)
     і кладе їх у state["pending_action"];
  2. граф скомпільовано з interrupt_before=["risky_tools"] (ReAct) або ["human_approval"]
     (Plan-and-Execute), тож він зупиняється ПЕРЕД вузлом, що виконує дію; стан у SqliteSaver;
  3. людина бачить картку (format_request) і передає рішення через
     app.update_state(cfg, {"approval": {...}}), після чого app.invoke(None, cfg) продовжує граф;
  4. вузол виконує дію (approve) або повертає LLM повідомлення про відмову (reject).
Без явного рішення approve дія не виконується ніколи.
"""

import json
from typing import Any

from langgraph.graph.state import CompiledStateGraph

from safety import now_ts
from tools import RISKY_PREVIEWS, RISKY_TOOLS, fail, run_tool

DECISIONS = ("approve", "reject")


def prepare_risky_call(tool_name: str, args: dict) -> dict:
    """Перевірити параметри ризикового виклику ДО того, як питати людину (нічого не змінює)."""
    return RISKY_PREVIEWS[tool_name](args)


def make_pending(tool_call: dict, check: dict) -> dict:
    return {
        "tool": tool_call["name"],
        "args": check["args"],
        "details": check["details"],
        "tool_call_id": tool_call["id"],
    }


def format_request(action: dict) -> str:
    """Картка підтвердження, яку бачить людина."""
    d = action["details"]
    neighbors = ", ".join(d["impacted_neighbors"]) or "немає"
    return "\n".join([
        f"ПОТРІБНЕ ПІДТВЕРДЖЕННЯ: {action['tool']}",
        f"  Пристрій:  {d['hostname']} ({d['vendor']} {d['model']}, роль {d['role']}, {d['site_name']}, IP {d['mgmt_ip']})",
        f"  Прошивка:  {d['current_version']} → {d['target_version']}",
        f"  Початок:   {d['window_start']} ({d['weekday']}), вікно майданчика {d['maintenance_window']}",
        f"  Простій:   ~{d['expected_downtime']}, пристрій буде перезавантажено",
        f"  Вплив:     пряме підключення {neighbors}",
        f"  Ризик:     {d['risk']}",
        f"  Причина:   {d['reason']}",
        "  Рішення:   approve / reject",
    ])


def normalize_decision(raw: Any) -> dict:
    """Звести відповідь людини до {"decision": "approve" | "reject", "reason": ...}.

    Підтримуються формати {"decision": "approve"}, {"decision": "reject", "reason": "..."}
    і {"approved": True/False, "reason": ...}. Усе незрозуміле трактується як reject — безпечний варіант.
    """
    if raw is None:
        return {"decision": "reject", "reason": "Рішення оператора не отримано, дію не виконано"}
    if isinstance(raw, str):
        raw = {"decision": raw}
    if not isinstance(raw, dict):
        return {"decision": "reject", "reason": f"Некоректна відповідь оператора: {raw!r}"}
    if "decision" not in raw and "approved" in raw:
        decision = "approve" if raw["approved"] else "reject"
    else:
        decision = str(raw.get("decision", "")).strip().lower()
    if decision not in DECISIONS:
        return {"decision": "reject", "reason": f"Невідоме рішення '{decision}', дію не виконано"}
    return {"decision": decision, "reason": str(raw.get("reason") or "").strip()}


def apply_decision(action: dict, approval: Any) -> dict:
    """Виконати (approve) або відхилити (reject) ризикову дію за рішенням людини.

    Повертає {"status", "summary", "output", "decision", "executed_args"}, де output —
    JSON-результат у стандартному форматі {status, data/error} для ToolMessage.
    """
    decision = normalize_decision(approval)
    tool_name, args = action["tool"], action["args"]

    if decision["decision"] == "reject":
        reason = decision["reason"] or "причину не вказано"
        summary = (f"Оператор ВІДХИЛИВ дію {tool_name} ({args['hostname']}, {args['target_version']}, "
                   f"{args['window_start']}). Причина: {reason}. Дію НЕ виконано, не пропонуй її повторно.")
        return {"status": "rejected", "summary": summary, "decision": decision, "executed_args": None,
                "output": fail(summary, code="rejected_by_human", reason=reason)}

    output = run_tool(RISKY_TOOLS[tool_name], args)
    data = json.loads(output)
    if data.get("status") == "ok":
        status = "executed"
        summary = f"Оператор підтвердив дію. {tool_name} виконано: {data['data']['message']}."
    else:
        status = "failed"
        summary = f"Оператор підтвердив дію, але {tool_name} завершився помилкою: {data.get('error')}"
    return {"status": status, "summary": summary, "decision": decision, "executed_args": args, "output": output}


def pending_request(app: CompiledStateGraph, cfg: dict) -> dict | None:
    """Ризикова дія, на якій граф стоїть перед breakpoint, або None."""
    snapshot = app.get_state(cfg)
    if not snapshot.next:
        return None
    return snapshot.values.get("pending_action")


def submit_decision(app: CompiledStateGraph, cfg: dict, decision: Any) -> dict:
    """Записати рішення людини в стан перед breakpoint (граф продовжить app.invoke(None, cfg)).

    started_at скидається: очікування людини не має з'їдати ліміт часу агента.
    """
    approval = normalize_decision(decision)
    app.update_state(cfg, {"approval": approval, "started_at": now_ts()})
    return approval


def ask_human(request: dict) -> dict:
    """Рішення людини в консолі (для CLI react_agent.py / plan_execute.py)."""
    print("\n" + format_request(request))
    while True:
        answer = input("Ваше рішення [approve/reject]: ").strip().lower()
        if answer in ("a", "approve", "так", "y", "yes"):
            return {"decision": "approve"}
        if answer in ("r", "reject", "ні", "n", "no"):
            return {"decision": "reject", "reason": input("Причина відмови: ").strip()}
        print("Введіть approve або reject")
