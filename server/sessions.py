"""In-memory sessions. Nothing is written to disk and nothing survives a restart."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from .agent.library import Library
from .agent.loop import Conversation
from .agent.tools import ToolBox


@dataclass
class Session:
    conversation: Conversation
    lock: threading.Lock = field(default_factory=threading.Lock)  # one turn at a time per session


class SessionStore:
    """Keeps at most `max_sessions` sessions and drops the least recently used one."""

    def __init__(self, max_sessions: int, max_turns: int) -> None:
        self._max_sessions = max_sessions
        self._max_turns = max_turns
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str) -> Session:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = Session(Conversation(ToolBox(Library()), self._max_turns))
                self._sessions[session_id] = session
                if len(self._sessions) > self._max_sessions:
                    self._sessions.popitem(last=False)
            self._sessions.move_to_end(session_id)
            return session
