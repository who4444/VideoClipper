from datetime import datetime
from types import SimpleNamespace

from services.chatbot.memory import Message
import services.chatbot.chatbot_with_memory as chatbot_module
import services.chatbot.gemini_client as gemini_module


class _FakeMemory:
    def __init__(self):
        self.messages = [
            Message(
                role="user",
                content="earlier question",
                timestamp=datetime.now(),
                message_id="msg_1",
                session_id="session-1",
            ),
            Message(
                role="assistant",
                content="earlier answer",
                timestamp=datetime.now(),
                message_id="msg_2",
                session_id="session-1",
            ),
        ]
        self.context = SimpleNamespace(session_id="session-1")

    def get_context(self, session_id):
        return self.context

    def get_recent_messages(self, session_id, limit=10):
        return self.messages[-limit:]

    def add_message(self, session_id, role, content, metadata=None):
        message = Message(
            role=role,
            content=content,
            timestamp=datetime.now(),
            message_id=f"msg_{len(self.messages) + 1}",
            session_id=session_id,
        )
        self.messages.append(message)
        return message

    def update_context(self, session_id, updates):
        return None


class _FakeRag:
    def query(self, query_text, content_id=None):
        return []

    def format_sources(self, results):
        return []


def test_build_messages_includes_conversation_history():
    messages = gemini_module.build_messages(
        sys_prompt="system prompt",
        context="retrieved context",
        query="current question",
        conversation_history="user: earlier\nassistant: earlier answer",
    )

    assert messages[0] == {"role": "system", "content": "system prompt"}
    combined = "\n".join(message["content"] for message in messages)
    assert "earlier answer" in combined
    assert "retrieved context" in combined
    assert "current question" in combined


def test_chat_passes_prior_turns_to_generation(monkeypatch):
    captured = {}

    def fake_generate_response(**kwargs):
        captured.update(kwargs)
        return "new answer"

    monkeypatch.setattr(chatbot_module, "generate_response", fake_generate_response)
    bot = object.__new__(chatbot_module.WhoLM)
    bot.memory = _FakeMemory()
    bot.rag_pipeline = _FakeRag()
    bot.system_prompts = {"general": "system prompt"}

    result = bot.chat("session-1", "current question")

    assert result["answer"] == "new answer"
    assert "earlier answer" in captured["conversation_history"]
    assert "current question" not in captured["conversation_history"]
