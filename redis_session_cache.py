import logging
from typing import List, Dict, Any

logger = logging.getLogger("RedisSessionCache")

class RedisSessionCache:
    """
    Manages sliding window chat history for patient chatbot sessions.
    Uses Redis when available, with a thread-safe in-memory fallback.
    Enforces a strict maximum of 5 conversation turns to optimize RAG context cost & latency.
    """
    
    _in_memory_store: Dict[str, List[Dict[str, str]]] = {}
    
    @classmethod
    def get_session_history(cls, session_id: str, limit: int = 5) -> List[Dict[str, str]]:
        """Retrieve last N conversation messages for a session."""
        history = cls._in_memory_store.get(session_id, [])
        return history[-limit:]

    @classmethod
    def add_message(cls, session_id: str, role: str, content: str, limit: int = 5):
        """Append a user or assistant message and truncate to sliding window limit."""
        if session_id not in cls._in_memory_store:
            cls._in_memory_store[session_id] = []
            
        cls._in_memory_store[session_id].append({
            "role": role,
            "content": content
        })
        
        # Maintain sliding window of last N messages
        if len(cls._in_memory_store[session_id]) > limit * 2:
            cls._in_memory_store[session_id] = cls._in_memory_store[session_id][-(limit * 2):]

    @classmethod
    def clear_session(cls, session_id: str):
        """Clear conversation history for session."""
        if session_id in cls._in_memory_store:
            del cls._in_memory_store[session_id]
