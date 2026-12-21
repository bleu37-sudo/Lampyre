"""File d'attente FIFO des traitements GPU : un seul job exécuté à la fois."""

import logging
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger("LampyreJobs")

ACTIVE_STATUSES = frozenset({"queued", "running"})


class QueueFullError(RuntimeError):
    """La file d'attente a atteint sa capacité maximale."""


class SessionBusyError(RuntimeError):
    """La session a déjà un traitement en attente ou en cours."""


@dataclass
class Job:
    id: str
    session_id: str
    kind: str
    label: str
    func: Callable[["Job"], dict]
    async_mode: bool = True
    progress_id: str = ""
    status: str = "queued"
    created_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    finished_at: float | None = None
    delivered_at: float | None = None
    result: dict | None = None
    error_status: int | None = None
    error_detail: Any = None
    cancel_requested: bool = False
    log_start_seq: int = 0
    done: threading.Event = field(default_factory=threading.Event)

    @property
    def active(self) -> bool:
        return self.status in ACTIVE_STATUSES


def _default_translator(_job: Job, exc: BaseException) -> tuple[int, Any]:
    if isinstance(exc, InterruptedError):
        return 409, str(exc) or "Traitement annulé."
    return 500, f"{type(exc).__name__}: {exc}"


class JobQueue:
    def __init__(
        self,
        gpu_lock,
        *,
        max_queue: int = 20,
        on_start: Callable[[Job], None] | None = None,
        on_finish: Callable[[Job], None] | None = None,
        on_cancel_running: Callable[[Job], None] | None = None,
        on_purge: Callable[[Job], None] | None = None,
        error_translator: Callable[[Job, BaseException], tuple[int, Any]] | None = None,
        is_abandoned: Callable[[Job], bool] | None = None,
        finished_ttl: float = 900,
        delivered_ttl: float = 60,
        clock=time.monotonic,
    ):
        self._gpu_lock = gpu_lock
        self.max_queue = max(1, int(max_queue))
        self._on_start = on_start
        self._on_finish = on_finish
        self._on_cancel_running = on_cancel_running
        self._on_purge = on_purge
        self._translate = error_translator or _default_translator
        self._is_abandoned = is_abandoned
        self.finished_ttl = float(finished_ttl)
        self.delivered_ttl = float(delivered_ttl)
        self._clock = clock
        self._cond = threading.Condition()
        self._queue: deque[Job] = deque()
        self._jobs: dict[str, Job] = {}
        self._running: Job | None = None
        self._worker: threading.Thread | None = None

    def submit(
        self,
        session_id: str,
        kind: str,
        label: str,
        func: Callable[[Job], dict],
        *,
        async_mode: bool = True,
        progress_id: str = "",
    ) -> Job:
        with self._cond:
            self._purge_locked()
            if self._active_for_session_locked(session_id) is not None:
                raise SessionBusyError(
                    "Un traitement de votre session est déjà en attente ou en cours."
                )
            if len(self._queue) >= self.max_queue:
                raise QueueFullError("La file d'attente est pleine. Réessayez plus tard.")
            job = Job(
                id=secrets.token_hex(12),
                session_id=session_id,
                kind=kind,
                label=label,
                func=func,
                async_mode=async_mode,
                progress_id=progress_id,
                created_at=self._clock(),
            )
            self._jobs[job.id] = job
            self._queue.append(job)
            self._ensure_worker_locked()
            self._cond.notify_all()
            return job

    def get(self, job_id: str) -> Job | None:
        with self._cond:
            self._purge_locked()
            return self._jobs.get(job_id)

    def active_for_session(self, session_id: str) -> Job | None:
        with self._cond:
            return self._active_for_session_locked(session_id)

    def busy_session_ids(self) -> set[str]:
        with self._cond:
            return {job.session_id for job in self._jobs.values() if job.active}

    def position(self, job: Job) -> int:
        """0 pour le job en cours, 1..N dans la file, -1 s'il est terminé."""
        with self._cond:
            if job.status == "running":
                return 0
            for index, queued in enumerate(self._queue, start=1):
                if queued is job:
                    return index
            return -1

    def summary(self) -> dict:
        with self._cond:
            return {
                "queued": len(self._queue),
                "running": self._running is not None,
                "max_queue": self.max_queue,
            }

    def cancel(self, job: Job) -> bool:
        with self._cond:
            if job.status == "queued":
                try:
                    self._queue.remove(job)
                except ValueError:
                    pass
                self._finish_locked(job, "cancelled", None, 409, "Traitement annulé.")
                return True
            if job.status != "running" or self._running is not job:
                return False
            job.cancel_requested = True
            # Sous le verrou : l'annulation ne peut pas viser le job suivant, dont
            # le démarrage (on_start) est lui aussi sérialisé par ce verrou.
            if self._on_cancel_running is not None:
                self._on_cancel_running(job)
            return True

    def active_progress_ids(self) -> set[str]:
        with self._cond:
            return {job.progress_id for job in self._jobs.values() if job.active and job.progress_id}

    def mark_delivered(self, job: Job):
        with self._cond:
            if job.delivered_at is None:
                job.delivered_at = self._clock()

    def public(self, job: Job, include_result: bool = False) -> dict:
        payload = {
            "job_id": job.id,
            "kind": job.kind,
            "status": job.status,
            "position": self.position(job),
            "progress_id": job.progress_id,
        }
        if include_result and job.status == "done":
            payload["result"] = job.result
        if job.status in ("failed", "cancelled"):
            payload["error"] = {"status": job.error_status, "detail": job.error_detail}
        return payload

    def _active_for_session_locked(self, session_id: str) -> Job | None:
        for job in self._jobs.values():
            if job.session_id == session_id and job.active:
                return job
        return None

    def _ensure_worker_locked(self):
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(
            target=self._run, name="LampyreGpuQueue", daemon=True
        )
        self._worker.start()

    def _run(self):
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
            # Le verrou GPU est pris avant de retirer le job : un job encore en
            # file reste annulable et sa position reste exacte pendant que le GPU
            # est occupé (rechargement modèle, mise à jour...).
            self._gpu_lock.acquire()
            try:
                job = self._next_runnable_job()
                if job is not None:
                    self._execute(job)
            except Exception:
                logger.exception("Erreur inattendue dans la file GPU")
            finally:
                self._gpu_lock.release()

    def _next_runnable_job(self) -> Job | None:
        with self._cond:
            while self._queue:
                candidate = self._queue.popleft()
                if candidate.cancel_requested:
                    self._finish_locked(candidate, "cancelled", None, 409, "Traitement annulé.")
                    continue
                if (
                    candidate.async_mode
                    and self._is_abandoned is not None
                    and self._is_abandoned(candidate)
                ):
                    self._finish_locked(
                        candidate,
                        "cancelled",
                        None,
                        409,
                        "Traitement abandonné : la page ne répond plus.",
                    )
                    continue
                candidate.status = "running"
                candidate.started_at = self._clock()
                self._running = candidate
                if self._on_start is not None:
                    try:
                        self._on_start(candidate)
                    except Exception:
                        logger.exception("Le callback de début de job a échoué")
                return candidate
        return None

    def _execute(self, job: Job):
        outcome = ("done", None, None, None)
        try:
            result = job.func(job)
            outcome = ("done", result, None, None)
        except Exception as exc:
            status_code, detail = self._translate(job, exc)
            cancelled = job.cancel_requested or isinstance(exc, InterruptedError)
            outcome = ("cancelled" if cancelled else "failed", None, status_code, detail)
        finally:
            if self._on_finish is not None:
                try:
                    self._on_finish(job)
                except Exception:
                    logger.exception("Le callback de fin de job a échoué")
            with self._cond:
                self._running = None
                self._finish_locked(job, *outcome)

    def _finish_locked(self, job: Job, status, result, error_status, error_detail):
        job.status = status
        job.result = result
        job.error_status = error_status
        job.error_detail = error_detail
        job.finished_at = self._clock()
        job.func = None
        job.done.set()

    def _purge_locked(self):
        now = self._clock()
        for job in list(self._jobs.values()):
            if job.active or job.finished_at is None:
                continue
            expired = (
                job.delivered_at is not None
                and now - job.delivered_at > self.delivered_ttl
            ) or now - job.finished_at > self.finished_ttl
            if expired:
                del self._jobs[job.id]
                if self._on_purge is not None:
                    try:
                        self._on_purge(job)
                    except Exception:
                        logger.exception("Le callback de purge de job a échoué")
