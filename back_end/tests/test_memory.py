from datetime import datetime

import services.chatbot.memory as memory_module
from services.chatbot.memory import ConversationMemory, Message


def _memory_without_storage():
    memory = object.__new__(ConversationMemory)
    memory.short_term_limit = 50
    memory.max_session_age_days = 30
    memory.short_term_memory = {}
    memory.active_contexts = {}
    memory.message_counter = 0
    memory._store_message = lambda message: None
    memory._store_context = lambda context: None
    return memory


class _FakeDB:
    def get_messages_by_session(self, session_id, limit=100):
        return [
            {
                "message_id": "msg_old_2",
                "session_id": session_id,
                "role": "assistant",
                "content": "previous answer",
                "timestamp": "2026-01-01T00:00:02",
                "metadata": {},
            },
            {
                "message_id": "msg_old_1",
                "session_id": session_id,
                "role": "user",
                "content": "previous question",
                "timestamp": "2026-01-01T00:00:01",
                "metadata": {},
            },
        ]


class _CaptureDB:
    def __init__(self):
        self.embedding = "unset"

    def insert_message(self, **kwargs):
        self.embedding = kwargs["embedding"]


def test_message_storage_skips_embeddings_when_disabled(monkeypatch):
    memory = object.__new__(ConversationMemory)
    memory.store_embeddings = False
    memory.db = _CaptureDB()

    def fail_encoder(texts):
        raise AssertionError("encoder should not be called")

    monkeypatch.setattr(memory_module, "encode_texts", fail_encoder)

    memory._store_message(Message(
        role="user",
        content="hello",
        timestamp=datetime.now(),
        message_id="msg_1",
        session_id="session-a",
    ))

    assert memory.db.embedding is None


def test_recent_messages_reload_from_database_after_restart():
    memory = object.__new__(ConversationMemory)
    memory.short_term_limit = 50
    memory.max_session_age_days = 30
    memory.short_term_memory = {}
    memory.active_contexts = {}
    memory.db = _FakeDB()

    messages = memory.get_recent_messages("session-a", limit=10)

    assert [message.content for message in messages] == [
        "previous question",
        "previous answer",
    ]


def test_message_ids_are_unique_across_process_restarts():
    first_process = _memory_without_storage()
    first_process.start_session("session-a")
    first_message = first_process.add_message("session-a", "user", "hello")

    restarted_process = _memory_without_storage()
    restarted_process.start_session("session-b")
    second_message = restarted_process.add_message("session-b", "user", "hello again")

    assert first_message.message_id != second_message.message_id
    assert first_message.message_id.startswith("msg_")
    assert second_message.message_id.startswith("msg_")
