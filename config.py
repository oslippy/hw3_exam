"""Налаштування агентної системи: моделі, шляхи до файлів, ліміти захисних механізмів."""

from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# NVIDIA_API_KEY береться з файлу .env у корені проєкту
load_dotenv(BASE_DIR / ".env")

LLM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
LLM_TEMPERATURE = 0.2
LLM_SEED = 42
# модель міркує перед відповіддю, і міркування входять у ліміт токенів
LLM_MAX_TOKENS = 8192
LLM_ATTEMPTS = 3  # спроб отримати structured output, що розбирається за схемою

MAX_STEPS = 10  # максимум викликів LLM (вузла agent) на один запит
TIMEOUT_SECONDS = 120.0  # ліміт активного часу на один запит
LOOP_THRESHOLD = 3  # той самий tool з тими самими аргументами N разів за запит = зациклення
GRAPH_RECURSION_LIMIT = 60

MAX_PLAN_STEPS = 6
MAX_EXECUTED_STEPS = 8  # з урахуванням перепланувань
MAX_REPLANS = 3
EXECUTOR_MAX_STEPS = 5  # ліміт кроків вкладеного ReAct-агента на один крок плану
EXECUTOR_TIMEOUT_SECONDS = 120.0

STATE_DB_PATH = BASE_DIR / "agent_state.db"

KNOWLEDGE_PATH = BASE_DIR / "data" / "knowledge_base.json"
CHROMA_PATH = BASE_DIR / "chroma_db"
CHROMA_COLLECTION = "netcorp_knowledge"
EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
RAG_TOP_K = 3
RAG_MIN_RELEVANCE = 0.15

CHANGE_REQUESTS_PATH = BASE_DIR / "data" / "change_requests.json"

TRAJECTORY_PATH = BASE_DIR / "trajectory.json"
RESULTS_DIR = BASE_DIR / "results"
LOG_FIELD_LIMIT = 600
