# Автономна агентна система для мережевого інженера NetCorp

ReAct, Plan-and-Execute, checkpointing, agentic RAG і Human-in-the-Loop на LangGraph

## 1. Опис проєкту

Підсумкова робота продовжує ДЗ1 (ReAct-агент) і ДЗ2 (Plan-and-Execute, RAG, HITL) і об'єднує їх в одну систему з тим самим доменом: облік мережевого обладнання компанії NetCorp (інвентаризація, IPAM, життєвий цикл пристроїв, регламенти змін).

Агент відповідає на запити на кшталт «Яку IP дати новій точці доступу в Одесі за стандартом компанії?» або «Які комутатори у Львові мають застарілу прошивку?». За прямим запитом він також планує оновлення прошивки. Оновлення перезавантажує пристрій, тому ця дія виконується лише після рішення людини.

| Обов'язкова вимога | Де реалізовано |
|---|---|
| 5 доменних інструментів з Pydantic v2 схемами (`BaseModel`, `Field`, `field_validator`), JSON-вихід `{status, data/error}` | [`tools.py`](tools.py) |
| ReAct-агент у LangGraph: цикл LLM → tools → LLM, `max_steps=10`, `timeout=120 с`, детекція повторів, JSON-лог | [`react_agent.py`](react_agent.py), [`safety.py`](safety.py), [`logger.py`](logger.py) |
| Plan-and-Execute: planner → executor (вкладений ReAct-агент) → replanner, `with_structured_output(Plan / ReplanDecision)` | [`plan_execute.py`](plan_execute.py) |
| `SqliteSaver`: стан між запитами, відновлення після падіння, `get_state()` | [`demo_persistence.py`](demo_persistence.py) |
| Agentic RAG: ChromaDB, 12 документів, інструмент `search_knowledge` | [`knowledge.py`](knowledge.py), [`data/knowledge_base.json`](data/knowledge_base.json) |
| HITL для `schedule_firmware_upgrade`: `interrupt_before`, approve / reject | [`hitl.py`](hitl.py), [`demo_hitl.py`](demo_hitl.py) |
| pytest: 17 тестів схем, 12 тестів інструментів, ReAct-цикл, HITL, persistence, P&E, RAG (67 тестів) | [`tests/`](tests), [`results/pytest_output.txt`](results/pytest_output.txt) |
| JSON-лог траєкторії | [`trajectory.json`](trajectory.json) (17 запусків) |

LLM і embeddings працюють через NVIDIA AI Endpoints (`langchain_nvidia_ai_endpoints`), як і в ДЗ2. Модель — `nvidia/nemotron-3.5-super-vl-120b-a12b`, embeddings — `nvidia/nemotron-3.5-embed-1b`.

## 2. Архітектура

```mermaid
graph TD;
    subgraph ReAct["ReAct-агент (react_agent.py)"]
        S1([START]) --> agent
        agent -. "tool_calls" .-> tools
        tools --> agent
        agent -. "ризикова дія, preview ok" .-> risky_tools["risky_tools<br/>⏸ interrupt_before"]
        risky_tools --> agent
        agent -. "відповідь або стоп<br/>(max_steps / timeout / loop)" .-> finalize
        finalize --> E1([END])
    end
    subgraph PE["Plan-and-Execute (plan_execute.py)"]
        S2([START]) --> planner
        planner --> executor["executor<br/>(вкладений ReAct, hitl=defer)"]
        executor -. "крок виконано" .-> replanner
        executor -. "ризикова дія" .-> human_approval["human_approval<br/>⏸ interrupt_before"]
        human_approval --> replanner
        replanner -. "continue / replan" .-> executor
        replanner -. "finish" .-> E2([END])
    end
```

**Модулі:**

| Файл | Призначення |
|---|---|
| [`tools.py`](tools.py) | Pydantic-схеми й 5 доменних tools, стандартний JSON-формат, обробка помилок, preview ризикової дії |
| [`knowledge.py`](knowledge.py) | ChromaDB, embeddings, RAG-інструмент `search_knowledge` |
| [`react_agent.py`](react_agent.py) | граф ReAct, системний промпт, вузли `agent` / `tools` / `risky_tools` / `finalize` |
| [`safety.py`](safety.py) | `max_steps`, `timeout`, детекція повторів |
| [`plan_execute.py`](plan_execute.py) | `Plan`, `ReplanDecision`, вузли planner / executor / human_approval / replanner |
| [`hitl.py`](hitl.py) | картка підтвердження, розбір рішення людини, виконання або відхилення дії |
| [`logger.py`](logger.py) | JSON-лог траєкторії, запис у `trajectory.json` |
| [`llm.py`](llm.py) | створення ChatNVIDIA, structured output з повторними спробами |
| [`inventory.py`](inventory.py), [`data/`](data) | дані: 20 пристроїв, 3 майданчики, IPAM, моделі, журнал заявок |
| [`mock_llm.py`](mock_llm.py) | мок-LLM для тестів і демо захисних механізмів |
| [`scenarios.py`](scenarios.py) | спільні задачі з очікуваними фактами для автоматичної оцінки відповідей |

## 3. Інструкція запуску

1. Отримати API-ключ на [build.nvidia.com](https://build.nvidia.com) і записати у файл `.env` у корені проєкту:
   ```
   NVIDIA_API_KEY=nvapi-...
   ```
2. Встановити залежності (Python 3.12+): `uv sync` або `pip install -r requirements.txt`.
3. Запустити потрібну демонстрацію.

| Команда | Що показує | Потрібен API |
|---|---|---|
| `python react_agent.py "запит"` | один запит до ReAct-агента (підтвердження ризикової дії в консолі) | так |
| `python plan_execute.py "запит"` | один запит до Plan-and-Execute | так |
| `python demo_react.py` | живі запити, захисні механізми на мок-LLM | так (guards — ні) |
| `python demo_react.py guards` | лише max_steps / loop / timeout | ні |
| `python demo_hitl.py` | HITL: сценарії approve і reject | так |
| `python demo_persistence.py` | збереження, падіння процесу, `get_state()`, відновлення | так |
| `python demo_rag.py` | якість пошуку і чи агент сам вирішує, коли шукати | так |
| `python demo_plan_execute.py` | складна задача, адаптація плану, відновлення після помилки | так |
| `pytest -v` | 67 тестів, мережа заборонена | ні |
| `./run_all_demos.sh` | усе підряд, вивід у `results/*.log` | так |

Траєкторії всіх демонстрацій записуються в [`trajectory.json`](trajectory.json), підсумки — у `results/*.json`, вивід консолі — у `results/*.log`. Стан графів зберігається в `agent_state.db`, заявки ризикового інструмента — у `data/change_requests.json`.

## 4. Інструменти та Pydantic-схеми

| Tool | Що робить | Тип |
|---|---|---|
| `search_devices` | пошук пристроїв за майданчиком, типом, роллю, вендором, статусом | читання |
| `get_device_details` | картка пристрою: IP, прошивка, гарантія, сусіди | читання |
| `get_subnet_usage` | заповненість підмережі та вільні IP | читання |
| `check_lifecycle` | прошивка, гарантія, End-of-Sale / End-of-Support для 1–20 пристроїв | читання |
| `schedule_firmware_upgrade` | створює заявку CHG-РРРР-NNNN і ставить оновлення в розклад (перезавантаження) | **ризиковий, HITL** |
| `search_knowledge` | семантичний пошук у регламентах (ChromaDB) | RAG |

Кожна схема успадковує `ToolInput(BaseModel)` (`extra="forbid"`, обрізання пробілів), а кожне поле має `Field(description=...)`, з якого LLM дізнається формат. `field_validator` перевіряють:
- формат hostname за RFC 1123 (IP-адреса замість імені відхиляється з підказкою, FQDN скорочується) і код майданчика `МІСТО-ТИПномер`;
- CIDR: адресу хоста замість мережі (`10.30.0.5/27` → «адреса мережі 10.30.0.0/27»), префікс /16–/30, лише приватні мережі;
- синоніми й регістр (`"Комутатор"` → `switch`, `"mgmt"` → `management`), порожні рядки й `"null"` від LLM замість пропуску параметра;
- діапазони `limit`, `top_k`, `show_free`, дат, кількості hostname;
- для ризикової дії: час у майбутньому і не далі ніж за 90 днів, довжину обґрунтування, формат версії.

Повідомлення про помилки написано українською, щоб модель могла виправити виклик.

**Стандартний вихід.** Будь-який tool повертає JSON-рядок:
```json
{"status": "ok", "data": {"hostname": "kyiv-fw01", "mgmt_ip": "10.10.0.13", "firmware": "7.4.5", "...": "..."}}
{"status": "error", "code": "not_found", "error": "Пристрій 'kyiv-core-sw1' не знайдено в інвентаризації", "similar_hostnames": ["kyiv-core-sw01"]}
```
Коди помилок: `validation_error`, `not_found`, `rejected_by_system`, `rejected_by_human`, `not_executed`, `internal_error`.

**Обробка помилок.** У `ToolNode(handle_tool_errors=handle_tool_error)` будь-який виняток інструмента, зокрема `ValidationError`, перетворюється на JSON-помилку з кодом. Модель бачить її як `ToolMessage` і виправляє виклик, а граф не падає. Поза `ToolNode` те саме робить `run_tool()`.

## 5. ReAct-агент і захисні механізми

Вузол `agent` викликає LLM з прив'язаними tools, а системний промпт ([`build_system_prompt`](react_agent.py)) задає роль асистента мережевого інженера, дату, календар на два тижні, майданчики і 7 правил: факти брати лише з tools, правила компанії — з бази знань, ризикову дію викликати лише на прямий запит тощо. Conditional edge `route_after_agent` веде в `tools`, `risky_tools` або `finalize`.

Захисні механізми ([`safety.py`](safety.py)) перевіряються перед кожним викликом LLM:
- **`max_steps = 10`** — не більше 10 викликів LLM на запит;
- **`timeout = 120 с`** — ліміт активного часу на запит. Виклик LLM іде в окремому потоці й отримує лише залишок часу. Час рахується за wall clock, бо стан переживає перезапуск процесу, а після breakpoint відлік починається заново, тож очікування людини не з'їдає ліміт;
- **детекція повторів** — якщо той самий tool з тими самими аргументами викликано 3 рази в межах запиту, навіть не поспіль (A → B → A → A), виклик не виконується. Рахується лише поточний запит, а не вся історія thread.

Коли спрацьовує захист, `finalize` без LLM формує часткову відповідь із причиною і фактами з успішних викликів. Невиконані `tool_calls` він закриває `ToolMessage`, щоб історія thread лишалась коректною для наступного запиту.

**JSON-лог траєкторії** ([`logger.py`](logger.py)). Кожен вузол записується з полями `step_number`, `node_name`, `input`, `output`, `tool_calls` (з підсумковим статусом), `timestamp`, `duration_ms`, а рішення людини — окремим кроком `human_decision`. Довгі рядки обрізаються до 600 символів. Приклад кроку з `trajectory.json`:
```json
{"step_number": 2, "node_name": "tools",
 "input": {"requested": [{"name": "get_device_details", "args": {"hostname": "kyiv-fw01"}}]},
 "output": [{"role": "tool", "name": "get_device_details", "status": "ok", "content": "{\"status\": \"ok\", \"data\": {...}}"}],
 "tool_calls": [{"name": "get_device_details", "args": {"hostname": "kyiv-fw01"}, "status": "ok"}],
 "timestamp": "2026-12-13T13:39:59.512+02:00", "duration_ms": 3.1}
```

**Результати** ([`results/demo_react.log`](results/demo_react.log)). Живі запити:

| Запит | Кроків LLM | Tools | Час, с | Факти |
|---|---|---|---|---|
| T1: IP і прошивка kyiv-fw01 | 2 | get_device_details | 9.4 | 2/2 |
| T3: IP для нової точки доступу за стандартом + прошивка core-комутатора Одеси | 3 | search_knowledge, get_subnet_usage, search_devices, check_lifecycle | 27.9 | 4/4 |

У T3 модель на першому кроці одночасно пішла в базу знань по стандарт IP-адресації (kb-07) і в IPAM по вільні адреси, а потім знайшла core-комутатор і перевірила його прошивку. Адресу 10.30.0.10 вона обрала з діапазону стандарту (.10–.19), а не першу вільну. Справжня модель на цих запитах у ліміти не впирається, тому захисні механізми показано на мок-LLM:

| Сценарій | Що робить мок | Результат |
|---|---|---|
| max_steps | щоразу просить новий tool і не відповідає | зупинка після 10 кроків LLM, часткова відповідь з 10 зібраними фактами |
| loop_detected | `get_device_details(odesa-core-sw01)` → `search_devices` → ще двічі той самий `get_device_details` | третій однаковий виклик не виконано (`not_executed`) |
| timeout (5 с) | «думає» 2 с на крок | третій виклик LLM перервано на 5.0 с |

## 6. Plan-and-Execute

- **planner** через `with_structured_output(Plan)` повертає `goal` і `steps`, кожен `PlanStep` має опис і очікуваний інструмент.
- **executor** виконує ОДИН крок вкладеним ReAct-агентом: `build_react_agent(..., checkpointer=False, hitl="defer")` з лімітом 5 кроків. Ризиковий інструмент прив'язується лише на кроці з позначкою `[schedule_firmware_upgrade]`. Якщо вкладений агент просить ризикову дію, він зупиняється і повертає її зовнішньому графу як `pending_action`. Траєкторія вкладеного агента зберігається в події executor (`react_trajectory`).
- **replanner** через `with_structured_output(ReplanDecision)` повертає `reasoning`, `action` (`continue` / `replan` / `finish`), `updated_steps` і `final_answer`. Поверх рішення LLM працюють захисні правила: `continue` без кроків стає `finish`, `replan` без кроків або понад 3 рази стає `continue`, після 8 кроків роботу завершено примусово.
- Якщо модель не повернула структуру, запит повторюється до 3 разів, а далі граф не падає: planner повертає план з одного кроку, replanner — `continue` або `finish`.

Результати ([`results/demo_plan_execute.log`](results/demo_plan_execute.log)):

| Задача | План | Рішення replanner | Tools | Викликів LLM | Час, с | Факти |
|---|---|---|---|---|---|---|
| T3: точка доступу + прошивка (complex) | 4 кроки | continue ×3, finish | search_knowledge, search_devices, get_subnet_usage, check_lifecycle | 15 | 163 | 4/4 |
| PE-ADAPT: заплануй оновлення kyiv-core-sw02 (прошивка вже актуальна) | 3 кроки, останній — schedule_firmware_upgrade | continue, replan, finish | search_knowledge, get_device_details, check_lifecycle | 10 | 213 | 1/1 |
| PE-RECOVER: прошивка kyiv-core-sw03 (такого немає) і сусідів | 2 кроки | finish після кроку 1 | get_device_details (not_found) | 4 | 78 | 2/2 |

- **T3.** План виконано крок за кроком: база знань (kb-07) → core-комутатор → вільні адреси → прошивка. Після кожного кроку replanner вирішував `continue`, після четвертого — `finish`. Відповідь: 10.30.0.10 за стандартом kb-07, прошивка odesa-core-sw01 17.9.4a → 17.12.4.
- **PE-ADAPT.** Після кроку 2 replanner вирішив `replan`: щоб запланувати оновлення, потрібна рекомендована версія, тож він вставив крок `check_lifecycle` перед ризиковим кроком. Цей крок показав, що прошивка kyiv-core-sw02 вже 17.12.4, і replanner завершив роботу без ризикової дії, пояснивши, що оновлення не потрібне. Людина не отримала зайвого запиту на підтвердження.
- **PE-RECOVER.** `get_device_details` повернув not_found з підказками. Replanner не став виконувати другий крок для неіснуючого пристрою, а завершив роботу, перелічив схожі імена (kyiv-core-sw01/sw02) і попросив уточнити hostname.

## 7. Checkpointer і відновлення

Обидва графи компілюються з `SqliteSaver` на файлі `agent_state.db`, а запуск іде з `durability="sync"`, тож checkpoint записується на диск після кожного вузла. [`demo_persistence.py`](demo_persistence.py) запускає кожен етап **окремим процесом** Python, і спільний між ними лише файл бази ([`results/demo_persistence.log`](results/demo_persistence.log)):

1. **memory.** Два запити в одному thread. Другий запит («А яка в нього прошивка і чи вона актуальна?») не містить hostname, але агент узяв kyiv-core-sw01 з історії і викликав `check_lifecycle(['kyiv-core-sw01'])`. Знімок `get_state()`: 12 checkpoints, 8 повідомлень, обидва запити в історії.
2. **crash.** Процес аварійно завершується через `os._exit(137)` (як `kill -9`) одразу після першого вузла `tools`.
3. **inspect.** Новий процес читає стан:
   ```
   Стан thread_id=persist-crash, прочитаний новим процесом з agent_state.db:
     checkpoint: 1f1f6ea6-4494-6b1e-8002-2a3f576523d1 (2026-12-13T11:43:19+00:00), усього checkpoints: 4
     наступний вузол: ['agent']; кроків LLM: 1
     повідомлень в історії: 3; виконані tools: ['search_devices']
     останні checkpoints (source:step): ['loop:2', 'loop:1', 'loop:0', 'input:-1']
     thread, якого ще не було: values={}, next=()
   ```
4. **resume.** `run_agent(app, None, thread_id)` викликає `app.invoke(None)`, і граф продовжує з вузла `agent`: `agent → tools → agent → finalize`. `search_devices`, виконаний до падіння, не повторюється, а відповідь містить усі 6 пристроїв ЦОД Львів.

Breakpoint HITL теж переживає перезапуск: граф чекає рішення в `agent_state.db` скільки завгодно. Тести: [`tests/test_persistence.py`](tests/test_persistence.py), `test_breakpoint_survives_process_restart`.

## 8. Agentic RAG

**База знань.** [`data/knowledge_base.json`](data/knowledge_base.json) містить 12 внутрішніх регламентів мережевого відділу. Їх навмисно вигадано, щоб відповідь не можна було знати із загальних знань моделі, і узгоджено з інвентаризацією.

| id | Документ | id | Документ |
|---|---|---|---|
| kb-01 | Регламент вікон обслуговування | kb-07 | Стандарт IP-адресації мереж керування |
| kb-02 | Мораторій на зміни наприкінці року | kb-08 | Стандарт імен мережевих пристроїв |
| kb-03 | Процедура оновлення прошивки | kb-09 | Резервне копіювання конфігурацій |
| kb-04 | Резервовані пари та єдині точки відмови | kb-10 | Базовий рівень безпеки |
| kb-05 | Класифікація та погодження змін (CAB, RFC) | kb-11 | Wi-Fi в офісі Одеса |
| kb-06 | Політика заміни обладнання (EoS / EoL) | kb-12 | Ескалація мережевих інцидентів |

Документи індексуються в `chromadb.PersistentClient(path="./chroma_db")` з косинусною метрикою, а embeddings рахує `NVIDIAEmbeddings` (окремі режими для запиту й документа). Колекція зберігає хеш бази знань, тож після зміни JSON її буде перебудовано автоматично. Якість пошуку на 12 контрольних запитах ([`results/rag_retrieval.json`](results/rag_retrieval.json)): правильний документ першим — **10/12**, у топ-3 — **12/12**.

**search_knowledge(query, top_k=3)** повертає документи з `id`, назвою й релевантністю. Документи з релевантністю нижче 0.15 відкидаються, і тоді модель отримує примітку «Не вигадуйте правило». Агенту не сказано, для яких конкретних запитів шукати в базі знань. Системний промпт дає лише загальне правило (правило 2: якщо запит згадує стандарт, політику чи регламент, спершу search_knowledge; якщо питання лише про дані обладнання, база знань не потрібна), а опис інструмента перелічує теми регламентів і каже, для чого інструмент НЕ використовувати. Решту агент вирішує сам.

**Чи агент сам вирішує** ([`results/rag_agent.json`](results/rag_agent.json)):

| ID | Що потрібно | Запит | Агент викликав search_knowledge | Рішення | Факти |
|---|---|---|---|---|---|
| RAG-1 | лише база знань | Хто погоджує оновлення core-комутатора і за скільки днів подати заявку? | так | ✓ | CAB, 3 робочі дні (kb-05) |
| RAG-2 | лише інвентаризація | Скільки вільних IP у мережі керування Одеси? Перші три | ні | ✓ | 10.30.0.8 / .9 / .10 |
| RAG-3 | дані + стандарт | IP для нової точки доступу за стандартом + прошивка | так | ✓ | 10.30.0.10 (kb-07) |
| RAG-4 | дані + політика | Які пристрої Одеси зняті з підтримки і на що їх замінити? | так | ✓ | odesa-fw01 → FortiGate-60F (kb-06) |

RAG-2 і RAG-3 стосуються однієї підмережі, але лише RAG-3 згадує «стандарт компанії», і тільки там агент іде до бази знань. Без kb-07 відповіддю була б перша вільна адреса 10.30.0.8, а за стандартом точкам доступу відведено .10–.19.

Спершу правило 2 лише перелічувало теми регламентів, і в частині прогонів T3 модель не йшла в базу знань: брала першу вільну адресу 10.30.0.8 без посилання на kb-07 . Після того як у правило додано явну вимогу шукати стандарт перед відповіддю, T3 у `demo_react.py` і RAG-3 знайшли kb-07, а RAG-2 і далі обходиться без бази знань.

## 9. Human-in-the-Loop

**Ризиковий інструмент** `schedule_firmware_upgrade(hostname, target_version, window_start, reason)` створює заявку на зміну, і у вказаний час пристрій буде перепрошито й перезавантажено. Помилка в hostname чи даті означає простій офісу або ЦОД.

**Механізм — `interrupt_before`** ([`hitl.py`](hitl.py)):
1. LLM просить ризиковий виклик. Вузол `agent` спершу перевіряє параметри через `preview_firmware_upgrade`, яка нічого не змінює: схему, існування пристрою, затверджену версію, вікно обслуговування, мораторій і повторне планування. Некоректна дія до людини не доходить і повертається моделі як помилка `rejected_by_system`.
2. Коректна дія записується в `state["pending_action"]`, і граф іде до вузла `risky_tools` (у P&E — `human_approval`). Обидва графи скомпільовано з `interrupt_before=[...]`, тож граф зупиняється ПЕРЕД цим вузлом, а стан лишається в SqliteSaver.
3. Людина бачить картку і дає рішення: `submit_decision()` → `app.update_state(cfg, {"approval": {...}})`, після чого `app.invoke(None, cfg)` продовжує граф.
4. Вузол виконує дію (approve) або повертає LLM `ToolMessage` з відмовою і причиною (reject).

Без явного approve дія не виконується ніколи: продовження без рішення означає reject, а `run_agent(..., decide=None)` залишає граф на breakpoint, а не проходить його.

Картка підтвердження:
```
[breakpoint] граф зупинено перед risky_tools (interrupt_before), thread_id=hitl-react-approve
ПОТРІБНЕ ПІДТВЕРДЖЕННЯ: schedule_firmware_upgrade
  Пристрій:  odesa-core-sw01 (Cisco C9200L-24P-4G, роль core, Офіс Одеса, IP 10.30.0.4)
  Прошивка:  17.9.4a → 17.12.4
  Початок:   2026-12-19 22:00 (субота), вікно майданчика суб 22:00–02:00
  Простій:   ~10–15 хв, пристрій буде перезавантажено
  Вплив:     пряме підключення odesa-fw01, odesa-acc-sw01
  Ризик:     високий
  Рішення:   approve / reject
```

**Сценарії** ([`results/demo_hitl.log`](results/demo_hitl.log), [`results/hitl_summary.json`](results/hitl_summary.json)):

| Сценарій | Агент запропонував | Рішення людини | Що сталося |
|---|---|---|---|
| react-approve | odesa-core-sw01, 17.12.4, сб 19.12 22:00 | `approve` | виконано, заявка CHG-2026-0001 |
| react-reject | lviv-core-sw01, 21.4R3-S8, вт 15.12 01:00 | `reject`: «єдиний core-комутатор ЦОД Львів, спершу CAB і резервний план» | нічого не виконано; агент пояснив користувачу відмову з причиною |

Перед ризиковою дією агент щоразу сам перевіряв версію (`check_lifecycle`) і вікно (`search_knowledge` → kb-01) і правильно обирав найближче вікно: суботу для офісу Одеса і вівторок для ЦОД. Мораторій з 22.12 цих дат не зачіпає.

У Plan-and-Execute той самий механізм стоїть перед вузлом `human_approval` (перевірено тестами `test_pe_hitl_breakpoint_and_approve`, `test_pe_hitl_reject`).

## 10. Тести

`pytest -v` → **67 passed** ([`results/pytest_output.txt`](results/pytest_output.txt)). Тести не звертаються до мережі (socket заблоковано у фікстурі), а LLM і embeddings замінено моками.

| Файл | Тестів | Що перевіряє |
|---|---|---|
| [`test_schemas.py`](tests/test_schemas.py) | 17 функцій, 26 кейсів з параметризацією | коректні й некоректні входи всіх схем, `Plan`, `ReplanDecision` |
| [`test_tools.py`](tests/test_tools.py) | 12 | формат `{status, data/error}`, not_found з підказками, обробка помилок, preview, заявки |
| [`test_react.py`](tests/test_react.py) | 9 | базовий ReAct-цикл, виправлення помилки валідації, max_steps, timeout, детекція повторів, історія thread |
| [`test_hitl.py`](tests/test_hitl.py) | 8 | зупинка перед risky_tools, approve, reject, resume без рішення, некоректна дія не доходить до людини, breakpoint після рестарту |
| [`test_persistence.py`](tests/test_persistence.py) | 3 | `get_state()`, `get_state_history()`, відновлення після падіння, незалежні thread |
| [`test_plan_execute.py`](tests/test_plan_execute.py) | 5 | planner → executor → replanner, replan, HITL у P&E, ризиковий tool лише на своєму кроці |
| [`test_knowledge.py`](tests/test_knowledge.py) | 4 | ≥8 документів, пошук, формат, RAG у ReAct-циклі |

Під час тестування знайдено й виправлено баг: `run_agent(query=None)` на breakpoint продовжував граф без рішення людини. Дія при цьому не виконувалась (рішення трактувалося як reject), але й людину ніхто не питав. Тепер граф лишається на breakpoint, доки рішення не передано (тести `test_resume_call_without_decide_keeps_breakpoint`, `test_pe_hitl_breakpoint_and_approve`).

## 11. Висновки й обмеження

Система виконує всі обов'язкові вимоги на живій моделі. Інструменти з суворими схемами захищають дані від некоректних викликів, а помилки повертаються моделі у зрозумілому JSON. ReAct-агент правильно обирає інструменти й сам вирішує, коли потрібна база знань. Захисні механізми гарантують відповідь навіть при зупинці. Checkpointer дозволяє відновити роботу після падіння процесу, а ризикова дія не виконується без рішення людини.

Обмеження:
- **Вкладений виконавець може «забігати наперед».** Інструкція велить виконувати лише поточний крок, але ReAct-агент executor має доступ до всіх інструментів читання, тож у частині прогонів він робить на одному кроці роботу кількох, і replanner завершує план раніше. Відповідь від цього не страждає. Посилити можна, якщо прив'язувати до вкладеного агента лише інструмент кроку.
- Рішення «шукати в базі знань чи ні» в більшості прогонів правильне, але не стовідсоткове між запусками.
- Розклад вікон обслуговування для перевірки в preview дублює регламенти kb-01/kb-02 у `inventory.json`, тож зміну регламенту треба повторити вручну.
- Результати залежать від доступності моделі в NVIDIA AI Endpoints: частину каталогу вже знято з обслуговування.
- Демо HITL прив'язане до поточної дати (найближчі вікна обслуговування, мораторій 22.12–09.01). Після 22 грудня агент правильно відмовлятиме планувати зміни до 10 січня.

## 12. Структура файлів

```
hw3_exam/
├── react_agent.py          # ReAct-граф, промпт, вузли agent/tools/risky_tools/finalize, run_agent, CLI
├── plan_execute.py         # Plan / ReplanDecision, planner/executor/human_approval/replanner, CLI
├── tools.py                # 5 доменних tools, Pydantic-схеми, JSON-формат, обробка помилок, preview
├── knowledge.py            # ChromaDB, embeddings, search_knowledge
├── hitl.py                 # interrupt_before: картка, рішення людини, виконання/відмова
├── safety.py               # max_steps, timeout, детекція повторів
├── logger.py               # JSON-лог траєкторії, trajectory.json
├── llm.py                  # ChatNVIDIA, structured output з повторними спробами
├── mock_llm.py             # мок-LLM
├── inventory.py            # доступ до даних і журналу заявок
├── scenarios.py            # спільні задачі з очікуваними фактами
├── config.py               # моделі, шляхи, ліміти
├── demo_react.py  demo_plan_execute.py  demo_persistence.py  demo_rag.py  demo_hitl.py
├── run_all_demos.sh
├── data/
│   ├── inventory.json        # пристрої, IPAM, моделі, вікна обслуговування
│   ├── knowledge_base.json   # 12 документів бази знань
│   └── change_requests.json  # заявки ризикового tool (генерується)
├── tests/                  # 67 тестів pytest
├── results/                # *.log, *.json підсумки, pytest_output.txt
├── trajectory.json         # JSON-лог траєкторій усіх демонстрацій (17 запусків)
├── agent_state.db          # SqliteSaver (генерується)
├── chroma_db/              # індекс ChromaDB (генерується, не в git)
├── pyproject.toml, uv.lock, requirements.txt
└── README.md
```
