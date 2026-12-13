"""Мок-LLM для тестів і демонстрацій без звернення до API.

MockChatModel — справжній BaseChatModel (працюють invoke / bind_tools),
повертає заздалегідь задані відповіді по черзі. Структуровані відповіді
(Plan, ReplanDecision) задаються окремими чергами за назвою схеми.
"""

import time
import uuid
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda


def tool_call(name: str, args: dict[str, Any], call_id: str | None = None) -> AIMessage:
    """AIMessage з одним викликом інструмента."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id or f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}],
    )


class MockChatModel(BaseChatModel):
    """Повертає відповіді зі списку responses по черзі.

    cycle=True — після останньої відповіді список іде з початку (імітація зациклення);
    delay_seconds — затримка перед кожною відповіддю (імітація повільної моделі);
    structured — черги відповідей with_structured_output: {"Plan": [...], "ReplanDecision": [...]}.
    inputs зберігає всі вхідні повідомлення, щоб тести могли перевірити, що бачила модель.
    """

    responses: list[AIMessage] = []
    cycle: bool = False
    delay_seconds: float = 0.0
    structured: dict[str, list] = {}
    calls: int = 0
    inputs: list[list[BaseMessage]] = []

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        self.inputs.append(list(messages))
        if self.cycle and self.responses:
            template = self.responses[self.calls % len(self.responses)]
        elif self.calls < len(self.responses):
            template = self.responses[self.calls]
        else:
            raise RuntimeError(f"MockChatModel: закінчилися відповіді (виклик №{self.calls + 1})")
        self.calls += 1
        message = template.model_copy(deep=True)
        for call in message.tool_calls:
            call["id"] = f"call_{uuid.uuid4().hex[:8]}"
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> "MockChatModel":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> RunnableLambda:
        queue = self.structured.setdefault(schema.__name__, [])

        def answer(_messages: Any) -> Any:
            if not queue:
                raise RuntimeError(f"MockChatModel: закінчилися відповіді типу {schema.__name__}")
            return queue.pop(0)

        return RunnableLambda(answer)

    @property
    def _llm_type(self) -> str:
        return "mock"
