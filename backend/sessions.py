"""Sessions navigateur indépendantes (une par visiteur) et rôle administrateur."""

import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field


class SessionLimitError(RuntimeError):
    """Trop de sessions créées ou actives."""


@dataclass
class Session:
    token: str
    id: str
    client_key: str
    is_admin: bool = False
    created_at: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    failed_admin_attempts: int = 0
    admin_locked_until: float = 0.0


class SessionRegistry:
    def __init__(
        self,
        idle_seconds: float = 2 * 3600,
        max_sessions: int = 200,
        creation_limit: int = 30,
        creation_window_seconds: float = 600,
        clock=time.monotonic,
    ):
        self.idle_seconds = float(idle_seconds)
        self.max_sessions = max(1, int(max_sessions))
        self.creation_limit = max(1, int(creation_limit))
        self.creation_window_seconds = float(creation_window_seconds)
        self._clock = clock
        self._lock = threading.RLock()
        self._by_token: dict[str, Session] = {}
        self._by_id: dict[str, Session] = {}
        self._creations: dict[str, deque] = {}

    def create(
        self,
        client_key: str,
        is_admin: bool = False,
        busy_session_ids: set[str] | frozenset = frozenset(),
    ) -> Session:
        with self._lock:
            now = self._clock()
            self.purge_expired(busy_session_ids)
            if not is_admin:
                history = self._creations.setdefault(client_key, deque())
                while history and now - history[0] > self.creation_window_seconds:
                    history.popleft()
                if len(history) >= self.creation_limit:
                    raise SessionLimitError(
                        "Trop de sessions créées depuis cette adresse. Réessayez plus tard."
                    )
                history.append(now)
            if len(self._by_token) >= self.max_sessions:
                self._evict_one(busy_session_ids)
            session = Session(
                token=secrets.token_urlsafe(32),
                id=secrets.token_hex(8),
                client_key=client_key,
                is_admin=is_admin,
                created_at=now,
                last_seen=now,
            )
            self._by_token[session.token] = session
            self._by_id[session.id] = session
            return session

    def get(self, token: str | None, touch: bool = True) -> Session | None:
        if not token:
            return None
        with self._lock:
            session = self._by_token.get(token)
            if session is None:
                return None
            now = self._clock()
            if now - session.last_seen > self.idle_seconds:
                self._remove(session)
                return None
            if touch:
                session.last_seen = now
            return session

    def get_by_id(self, session_id: str) -> Session | None:
        with self._lock:
            return self._by_id.get(session_id)

    def seconds_since_seen(self, session_id: str) -> float | None:
        with self._lock:
            session = self._by_id.get(session_id)
            if session is None:
                return None
            return self._clock() - session.last_seen

    def try_admin_login(
        self,
        session: Session,
        supplied_code: str,
        expected_code: str,
        max_attempts: int = 5,
        lock_seconds: float = 600,
    ) -> bool:
        with self._lock:
            now = self._clock()
            if session.admin_locked_until > now:
                raise SessionLimitError(
                    "Trop de tentatives. Réessayez dans quelques minutes."
                )
            if expected_code and secrets.compare_digest(
                supplied_code.encode("utf-8"), expected_code.encode("utf-8")
            ):
                session.is_admin = True
                session.failed_admin_attempts = 0
                return True
            session.failed_admin_attempts += 1
            if session.failed_admin_attempts >= max_attempts:
                session.failed_admin_attempts = 0
                session.admin_locked_until = now + lock_seconds
            return False

    def purge_expired(self, busy_session_ids: set[str] | frozenset = frozenset()):
        with self._lock:
            now = self._clock()
            for session in list(self._by_token.values()):
                if (
                    now - session.last_seen > self.idle_seconds
                    and session.id not in busy_session_ids
                ):
                    self._remove(session)
            for key, history in list(self._creations.items()):
                while history and now - history[0] > self.creation_window_seconds:
                    history.popleft()
                if not history:
                    del self._creations[key]

    def count(self) -> int:
        with self._lock:
            return len(self._by_token)

    def _evict_one(self, busy_session_ids):
        candidates = [
            session
            for session in self._by_token.values()
            if session.id not in busy_session_ids and not session.is_admin
        ]
        if not candidates:
            raise SessionLimitError("Nombre maximal de sessions atteint.")
        self._remove(min(candidates, key=lambda session: session.last_seen))

    def _remove(self, session: Session):
        self._by_token.pop(session.token, None)
        self._by_id.pop(session.id, None)
