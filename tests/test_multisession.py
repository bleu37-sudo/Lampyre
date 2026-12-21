import threading
import unittest

from backend.jobs import JobQueue, QueueFullError, SessionBusyError
from backend.sessions import SessionLimitError, SessionRegistry


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class SessionRegistryTests(unittest.TestCase):
    def test_idle_session_expires_unless_it_has_an_active_job(self):
        clock = FakeClock()
        registry = SessionRegistry(idle_seconds=60, clock=clock)
        idle = registry.create("a")
        busy = registry.create("b")
        clock.now += 61
        registry.purge_expired({busy.id})
        self.assertIsNone(registry.get_by_id(idle.id))
        self.assertIsNotNone(registry.get_by_id(busy.id))

    def test_remote_session_creation_is_rate_limited_per_client(self):
        registry = SessionRegistry(creation_limit=2, clock=FakeClock())
        registry.create("203.0.113.5")
        registry.create("203.0.113.5")
        with self.assertRaises(SessionLimitError):
            registry.create("203.0.113.5")
        registry.create("198.51.100.7")
        registry.create("203.0.113.5", is_admin=True)

    def test_full_registry_evicts_least_recent_idle_session(self):
        clock = FakeClock()
        registry = SessionRegistry(max_sessions=2, clock=clock)
        oldest = registry.create("a")
        clock.now += 1
        busy = registry.create("b")
        clock.now += 1
        registry.create("c", busy_session_ids={busy.id})
        self.assertIsNone(registry.get_by_id(oldest.id))
        self.assertIsNotNone(registry.get_by_id(busy.id))


class JobQueueTests(unittest.TestCase):
    def test_limits_and_abandoned_jobs(self):
        gpu_lock = threading.Lock()
        gpu_lock.acquire()
        abandoned = set()
        queue = JobQueue(
            gpu_lock,
            max_queue=2,
            is_abandoned=lambda job: job.session_id in abandoned,
        )
        kept = queue.submit("s1", "edit", "test", lambda _job: {"ok": 1})
        with self.assertRaises(SessionBusyError):
            queue.submit("s1", "edit", "test", lambda _job: {})
        dropped = queue.submit("s2", "edit", "test", lambda _job: {"ok": 2})
        with self.assertRaises(QueueFullError):
            queue.submit("s3", "edit", "test", lambda _job: {})
        self.assertEqual(queue.position(dropped), 2)

        abandoned.add("s2")
        gpu_lock.release()
        self.assertTrue(kept.done.wait(2))
        self.assertTrue(dropped.done.wait(2))
        self.assertEqual(kept.status, "done")
        self.assertEqual(kept.result, {"ok": 1})
        self.assertEqual(dropped.status, "cancelled")
        self.assertIsNone(queue.active_for_session("s1"))


if __name__ == "__main__":
    unittest.main()
