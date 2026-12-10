import os
import tempfile
import unittest
from unittest.mock import patch

import launcher


class LogRotationTests(unittest.TestCase):
    def test_rotation_keeps_bounded_number_of_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "lampyre.log")
            with open(path, "wb") as stream:
                stream.write(b"x" * launcher.MAX_LOG_BYTES)
            for index in range(1, launcher.MAX_LOG_ARCHIVES + 1):
                with open(f"{path}.{index}", "wb") as stream:
                    stream.write(str(index).encode("ascii"))

            launcher.TeeLogger._rotate(path)

            self.assertTrue(os.path.exists(f"{path}.1"))
            self.assertTrue(os.path.exists(f"{path}.2"))
            self.assertTrue(os.path.exists(f"{path}.3"))
            self.assertFalse(os.path.exists(path))
            self.assertEqual(os.path.getsize(f"{path}.1"), launcher.MAX_LOG_BYTES)


class ServerStartupTests(unittest.TestCase):
    def test_wait_for_server_times_out_when_status_never_responds(self):
        clock = iter((0.0, 0.0, 2.0))
        with patch.object(launcher.time, "time", side_effect=clock):
            with patch.object(launcher.urllib.request, "urlopen", side_effect=OSError):
                self.assertFalse(
                    launcher.wait_for_server("http://127.0.0.1:9999", timeout=1.0)
                )


if __name__ == "__main__":
    unittest.main()
