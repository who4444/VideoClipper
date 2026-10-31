import sys
import os
# Add the back_end directory to sys.path for absolute imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import logging
from collections import deque
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from uuid import uuid4

from database.postgres import PostgresDB
from ingestion.embeddings.text_encoder import encode_texts
from config.config import Config

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """Represents a single message in the conversation."""
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: datetime
    message_id: str
    session_id: str
    metadata: Dict[str, Any] = None


@dataclass
class ConversationContext:
    """Context information for the current conversation."""
    session_id: str
    user_id: Optional[str] = None
    topic: Optional[str] = None
    last_activity: datetime = None
    preferences: Dict[str, Any] = None
    custom_data: Dict[str, Any] = None

    def __post_init__(self):
        if self.last_activity is None:
            self.last_activity = datetime.now()
        if self.preferences is None:
            self.preferences = {}
        if self.custom_data is None:
            self.custom_data = {}


class ConversationMemory:
    """
    Manages conversation memory with multiple storage layers.

    Features:
    - Short-term memory (recent messages in RAM)
    - Long-term memory (persistent storage in PostgreSQL)
    - Session management
    - Automatic cleanup of old conversations
    """

    def __init__(self,
                 short_term_limit: int = 50,
                 max_session_age_days: int = 30):
        """
        Initialize conversation memory.

        Args:
            short_term_limit: Max messages to keep in short-term memory
            max_session_age_days: Days before old sessions are cleaned up
        """
        self.short_term_limit = short_term_limit
        self.max_session_age_days = max_session_age_days
        self.store_embeddings = Config.STORE_MEMORY_EMBEDDINGS

        # Initialize PostgreSQL database for memory storage
        self.db = PostgresDB()

        # Short-term memory (in-memory)
        self.short_term_memory: Dict[str, deque] = {}  # session_id -> deque of Messages

        # Active contexts
        self.active_contexts: Dict[str, ConversationContext] = {}

        logger.info("Conversation memory initialized with PostgreSQL storage")

    def start_session(self, session_id: str, user_id: Optional[str] = None,
                     initial_context: Dict[str, Any] = None) -> ConversationContext:
        """
        Start a new conversation session.

        Args:
            session_id: Unique session identifier
            user_id: Optional user identifier
            initial_context: Initial context data

        Returns:
            ConversationContext for the session
        """
        context = ConversationContext(
            session_id=session_id,
            user_id=user_id,
            custom_data=initial_context or {}
        )

        # Initialize short-term memory for this session
        self.short_term_memory[session_id] = deque(maxlen=self.short_term_limit)
        self.active_contexts[session_id] = context

        logger.info(f"Started conversation session: {session_id}")
        return context

    def add_message(self, session_id: str, role: str, content: str,
                   metadata: Dict[str, Any] = None) -> Message:
        """
        Add a message to the conversation.

        Args:
            session_id: Session identifier
            role: 'user' or 'assistant'
            content: Message content
            metadata: Additional metadata

        Returns:
            The created Message object
        """
        if session_id not in self.active_contexts:
            raise ValueError(f"Session {session_id} not found. Call start_session() first.")

        # Create message
        message = Message(
            role=role,
            content=content,
            timestamp=datetime.now(),
            message_id=f"msg_{uuid4().hex}",
            session_id=session_id,
            metadata=metadata or {}
        )

        # Add to short-term memory
        if session_id not in self.short_term_memory:
            self.short_term_memory[session_id] = deque(maxlen=self.short_term_limit)

        self.short_term_memory[session_id].append(message)

        # Update context
        context = self.active_contexts[session_id]
        context.last_activity = datetime.now()

        # Store in long-term memory (PostgreSQL)
        self._store_message(message)

        # Update context in PostgreSQL
        self._store_context(context)

        logger.debug(f"Added {role} message to session {session_id}")
        return message

    def get_recent_messages(self, session_id: str, limit: int = 10) -> List[Message]:
        """
        Get recent messages from short-term memory.

        Args:
            session_id: Session identifier
            limit: Maximum number of messages to return

        Returns:
            List of recent messages
        """
        if session_id not in self.short_term_memory:
            stored = self.db.get_messages_by_session(
                session_id, limit=self.short_term_limit
            )
            history = deque(maxlen=self.short_term_limit)
            for row in reversed(stored):
                timestamp = row.get("timestamp")
                if isinstance(timestamp, str):
                    timestamp = datetime.fromisoformat(timestamp)
                history.append(Message(
                    role=row["role"],
                    content=row["content"],
                    timestamp=timestamp,
                    message_id=row["message_id"],
                    session_id=row["session_id"],
                    metadata=row.get("metadata") or {},
                ))
            self.short_term_memory[session_id] = history

        messages = list(self.short_term_memory[session_id])
        return messages[-limit:]  # Return most recent

    def get_conversation_history(self, session_id: str, hours_back: int = 24) -> List[Message]:
        """
        Get conversation history from long-term memory.

        Args:
            session_id: Session identifier
            hours_back: How many hours of history to retrieve

        Returns:
            List of messages from the time period
        """
        # Query PostgreSQL for messages from this session within time range
        messages_data = self.db.get_messages_by_session(session_id, limit=1000)

        # Convert to Message objects
        messages = [Message(**data) for data in messages_data]

        # Filter by time if needed
        cutoff_time = datetime.now() - timedelta(hours=hours_back)
        messages = [msg for msg in messages if msg.timestamp >= cutoff_time]

        # Sort by timestamp
        messages.sort(key=lambda x: x.timestamp)

        return messages

    def get_context(self, session_id: str) -> Optional[ConversationContext]:
        """
        Get the current context for a session.

        Args:
            session_id: Session identifier

        Returns:
            ConversationContext or None if not found
        """
        # Check active contexts first
        if session_id in self.active_contexts:
            return self.active_contexts[session_id]

        # Query PostgreSQL for context
        context_data = self.db.get_context(session_id)
        if context_data:
            context = ConversationContext(
                session_id=context_data["session_id"],
                user_id=context_data["user_id"],
                topic=context_data["topic"],
                last_activity=context_data["last_activity"],
                preferences=context_data["preferences"] or {},
                custom_data=context_data["custom_data"] or {}
            )
            # Cache in active contexts
            self.active_contexts[session_id] = context
            return context

        return None

    def update_context(self, session_id: str, updates: Dict[str, Any]) -> None:
        """
        Update context for a session.

        Args:
            session_id: Session identifier
            updates: Dictionary of updates to apply
        """
        if session_id not in self.active_contexts:
            raise ValueError(f"Session {session_id} not found")

        context = self.active_contexts[session_id]

        # Update context fields
        for key, value in updates.items():
            if hasattr(context, key):
                setattr(context, key, value)
            else:
                context.custom_data[key] = value

        context.last_activity = datetime.now()

        # Store updated context
        self._store_context(context)

    def end_session(self, session_id: str) -> None:
        """
        End a conversation session.

        Args:
            session_id: Session identifier
        """
        if session_id in self.active_contexts:
            context = self.active_contexts[session_id]
            context.last_activity = datetime.now()

            # Store final context
            self._store_context(context)

            # Clean up memory
            if session_id in self.short_term_memory:
                del self.short_term_memory[session_id]
            del self.active_contexts[session_id]

            logger.info(f"Ended conversation session: {session_id}")

    def cleanup_old_sessions(self) -> int:
        """
        Clean up old conversation sessions.

        Returns:
            Number of sessions cleaned up
        """
        # Clean up in PostgreSQL
        cleaned_count = self.db.cleanup_old_sessions(self.max_session_age_days)

        # Also clean up active contexts in memory
        cutoff_date = datetime.now() - timedelta(days=self.max_session_age_days)
        to_remove = []
        for session_id, context in self.active_contexts.items():
            if context.last_activity < cutoff_date:
                to_remove.append(session_id)

        for session_id in to_remove:
            if session_id in self.short_term_memory:
                del self.short_term_memory[session_id]
            del self.active_contexts[session_id]

        cleaned_count += len(to_remove)

        if cleaned_count > 0:
            logger.info(f"Cleaned up {cleaned_count} old sessions")

        return cleaned_count

    def _store_message(self, message: Message) -> None:
        """Store a message in PostgreSQL."""
        try:
            embedding = None
            if getattr(self, "store_embeddings", False):
                embedding = encode_texts([message.content])[0]
                if hasattr(embedding, 'tolist'):
                    embedding = embedding.tolist()

            # Store in PostgreSQL
            self.db.insert_message(
                message_id=message.message_id,
                session_id=message.session_id,
                role=message.role,
                content=message.content,
                timestamp=message.timestamp,
                metadata=message.metadata,
                embedding=embedding
            )

        except Exception as e:
            logger.error(f"Failed to store message in PostgreSQL: {e}")

    def _store_context(self, context: ConversationContext) -> None:
        """Store conversation context in PostgreSQL."""
        try:
            embedding = None
            if getattr(self, "store_embeddings", False):
                context_text = f"Session {context.session_id} topic: {context.topic or 'general'}"
                if context.user_id:
                    context_text += f" user: {context.user_id}"
                embedding = encode_texts([context_text])[0]
                if hasattr(embedding, 'tolist'):
                    embedding = embedding.tolist()

            # Store in PostgreSQL
            self.db.insert_context(
                session_id=context.session_id,
                user_id=context.user_id,
                topic=context.topic,
                last_activity=context.last_activity,
                preferences=context.preferences,
                custom_data=context.custom_data,
                embedding=embedding
            )

        except Exception as e:
            logger.error(f"Failed to store context in PostgreSQL: {e}")

    def close(self) -> None:
        """
        Close database connections and clean up resources.
        """
        if hasattr(self, 'db'):
            self.db.close()
        logger.info("Conversation memory system closed")
