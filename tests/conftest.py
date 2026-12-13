"""Спільні фікстури: мок-LLM, фейкові embeddings, тимчасові файли, фіксований час, заборона мережі."""

import re
import socket
import zlib
from datetime import datetime

import pytest

import config
import knowledge
import plan_execute
import tools

FIXED_NOW = datetime(2026, 12, 13, 12, 0)  # неділя
WINDOW = "2026-12-19 22:00"  # субота, вікно обслуговування офісу Одеса
UPGRADE_ARGS = {"hostname": "odesa-core-sw01", "target_version": "17.12.4", "window_start": WINDOW,
                "reason": "Застаріла прошивка"}


class FakeEmbeddings:
    """Детермінований замінник NVIDIAEmbeddings: «мішок слів», захешований у вектор."""

    dim = 1024

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(token.encode("utf-8")) % self.dim] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Тести не звертаються до мережі: усі LLM і embeddings замінено моками."""
    def refuse(*args, **kwargs):
        raise RuntimeError("Тести не мають звертатися до мережі")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


@pytest.fixture(autouse=True)
def fixed_now(monkeypatch):
    monkeypatch.setattr(tools, "now", lambda: FIXED_NOW)


@pytest.fixture(autouse=True)
def change_log(tmp_path, monkeypatch):
    """Журнал заявок ризикового інструмента — у тимчасовому файлі."""
    path = tmp_path / "change_requests.json"
    monkeypatch.setattr(config, "CHANGE_REQUESTS_PATH", path)
    return path


@pytest.fixture(autouse=True)
def fake_knowledge(tmp_path, monkeypatch):
    """База знань у тимчасовій ChromaDB з фейковими embeddings."""
    monkeypatch.setattr(config, "CHROMA_PATH", tmp_path / "chroma_db")
    monkeypatch.setattr(knowledge, "get_embeddings", FakeEmbeddings)
    knowledge.get_collection.cache_clear()
    yield
    knowledge.get_collection.cache_clear()


@pytest.fixture
def pe_llm():
    """Встановити мок-LLM для Plan-and-Execute і прибрати після тесту."""
    def install(llm):
        plan_execute.set_llm(llm)
        return llm

    yield install
    plan_execute.set_llm(None)


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "agent_state.db"
