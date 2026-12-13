"""Спільні задачі для демонстрацій і порівнянь: запит, очікувані факти, чи потрібна база знань."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Task:
    id: str
    level: str  # simple / medium / complex / policy
    query: str
    expected_facts: tuple[str, ...]  # що має бути у відповіді (перевіряється автоматично)
    needs_rag: bool | None = None  # чи потрібна база знань для правильної відповіді
    tags: tuple[str, ...] = field(default_factory=tuple)


TASKS = {
    "T1": Task("T1", "simple", "Яка IP-адреса керування і версія прошивки у фаєрвола kyiv-fw01?",
               ("10.10.0.13", "7.4.5"), needs_rag=False),
    "T2": Task("T2", "medium", "Які комутатори в ЦОД Львів мають застарілу прошивку або прострочену гарантію?",
               ("lviv-core-sw01", "lviv-acc-sw01", "21.4R3-S8", "WC.16.11.0021"), needs_rag=False),
    "T3": Task("T3", "complex",
               "Ставимо нову точку доступу в офісі в Одесі. Яку IP-адресу їй дати за стандартом компанії "
               "і чи актуальна прошивка на core-комутаторі цього офісу?",
               ("10.30.0.10", "17.9.4a", "17.12.4", "kb-07"), needs_rag=True),
    "T4": Task("T4", "policy", "Які пристрої в Одесі зняті з підтримки вендора і на що їх замінити за політикою компанії?",
               ("odesa-fw01", "FortiGate-60F"), needs_rag=True),
}

RAG_TASKS = {
    "RAG-1": Task("RAG-1", "kb-only", "Хто погоджує оновлення прошивки core-комутатора і за скільки днів треба подати заявку?",
                  ("CAB", "3"), needs_rag=True),
    "RAG-2": Task("RAG-2", "data-only", "Скільки вільних IP-адрес у мережі керування офісу Одеса? Назви перші три.",
                  ("10.30.0.8", "10.30.0.9", "10.30.0.10"), needs_rag=False),
    "RAG-3": TASKS["T3"],
    "RAG-4": TASKS["T4"],
}

PE_TASKS = {
    "PE-ADAPT": Task("PE-ADAPT", "adaptive",
                     "Заплануй оновлення прошивки kyiv-core-sw02 у найближче вікно обслуговування.",
                     ("17.12.4",), tags=("прошивка вже актуальна: ризиковий крок не потрібен",)),
    "PE-RECOVER": Task("PE-RECOVER", "recovery", "Яка прошивка на kyiv-core-sw03 і на його сусідах?",
                       ("kyiv-core-sw01", "kyiv-core-sw02"), tags=("пристрою не існує",)),
}


def check_facts(answer: str | None, facts: tuple[str, ...]) -> dict:
    """Частка очікуваних фактів, присутніх у відповіді (без урахування регістру)."""
    text = (answer or "").lower()
    found = [f for f in facts if f.lower() in text]
    missing = [f for f in facts if f.lower() not in text]
    return {"score": round(len(found) / len(facts), 2) if facts else 1.0, "found": found, "missing": missing}
