import os
import socket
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
    def test_default_port_is_used_when_available(self):
        port_attempts = []

        class FakeSocket:
            def __init__(self, *args):
                pass

            def setsockopt(self, *args):
                pass

            def bind(self, address):
                port_attempts.append(address[1])

            def listen(self):
                pass

            def close(self):
                pass

        with patch.object(launcher.socket, "socket", return_value=FakeSocket()):
            reserved_socket, port = launcher.reserve_server_socket()

        self.assertIsInstance(reserved_socket, FakeSocket)
        self.assertEqual(port, launcher.DEFAULT_PORT)
        self.assertEqual(port_attempts, [launcher.DEFAULT_PORT])

    def test_fallback_ports_are_checked_in_order(self):
        port_attempts = []

        class FakeSocket:
            def __init__(self, *args):
                pass

            def setsockopt(self, *args):
                pass

            def bind(self, address):
                port_attempts.append(address[1])
                if address[1] in {
                    launcher.DEFAULT_PORT,
                    launcher.FALLBACK_PORT_START,
                }:
                    raise OSError

            def listen(self):
                pass

            def close(self):
                pass

        with patch.object(launcher.socket, "socket", side_effect=FakeSocket):
            reserved_socket, port = launcher.reserve_server_socket()

        self.assertIsInstance(reserved_socket, FakeSocket)
        self.assertEqual(port, launcher.FALLBACK_PORT_START + 1)
        self.assertEqual(
            port_attempts,
            [
                launcher.DEFAULT_PORT,
                launcher.FALLBACK_PORT_START,
                launcher.FALLBACK_PORT_START + 1,
            ],
        )

    def test_reservation_fails_after_all_ports_are_busy(self):
        class FakeSocket:
            def __init__(self, *args):
                pass

            def setsockopt(self, *args):
                pass

            def bind(self, address):
                raise OSError

            def listen(self):
                pass

            def close(self):
                pass

        with patch.object(launcher.socket, "socket", side_effect=FakeSocket):
            with self.assertRaisesRegex(OSError, "Aucun port disponible"):
                launcher.reserve_server_socket()

    def test_configured_port_disables_fallback(self):
        class FakeSocket:
            def __init__(self, *args):
                self.bound_address = None

            def setsockopt(self, *args):
                pass

            def bind(self, address):
                self.bound_address = address

            def listen(self):
                pass

            def close(self):
                pass

        with patch.dict(os.environ, {"LAMPYRE_PORT": "40123"}):
            with patch.object(launcher.socket, "socket", return_value=FakeSocket()) as socket_class:
                reserved_socket, port = launcher.reserve_server_socket()

        self.assertEqual(port, 40123)
        self.assertEqual(reserved_socket.bound_address, ("127.0.0.1", 40123))
        socket_class.assert_called_once_with(socket.AF_INET, socket.SOCK_STREAM)

    def test_invalid_configured_port_is_reported(self):
        with patch.dict(os.environ, {"LAMPYRE_PORT": "invalid"}):
            with self.assertRaisesRegex(OSError, "Port LAMPYRE_PORT invalide"):
                launcher.reserve_server_socket()

    def test_unavailable_configured_port_does_not_use_fallback(self):
        port_attempts = []

        class FakeSocket:
            def __init__(self, *args):
                pass

            def setsockopt(self, *args):
                pass

            def bind(self, address):
                port_attempts.append(address[1])
                raise OSError

            def close(self):
                pass

        with patch.dict(os.environ, {"LAMPYRE_PORT": "40123"}):
            with patch.object(launcher.socket, "socket", side_effect=FakeSocket):
                with self.assertRaisesRegex(OSError, "port configuré 40123"):
                    launcher.reserve_server_socket()

        self.assertEqual(port_attempts, [40123])

    def test_run_server_passes_reserved_socket_to_uvicorn(self):
        server_socket = unittest.mock.Mock(spec=socket.socket)
        server_socket.getsockname.return_value = ("127.0.0.1", launcher.DEFAULT_PORT)

        with patch.object(launcher.uvicorn, "Server") as server_class:
            launcher.run_server(server_socket)

        config = server_class.call_args.args[0]
        self.assertEqual(config.port, launcher.DEFAULT_PORT)
        server_class.return_value.run.assert_called_once_with(sockets=[server_socket])

    def test_wait_for_server_times_out_when_status_never_responds(self):
        clock = iter((0.0, 0.0, 2.0))
        with patch.object(launcher.time, "time", side_effect=clock):
            with patch.object(launcher.urllib.request, "urlopen", side_effect=OSError):
                self.assertFalse(
                    launcher.wait_for_server("http://127.0.0.1:9999", timeout=1.0)
                )


class LauncherGpuDetectionTests(unittest.TestCase):
    def test_startup_header_reads_and_displays_version_file(self):
        bat_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "Lancer_Lampyre.bat",
        )
        with open(bat_path, "r", encoding="utf-8") as stream:
            bat_content = stream.read()

        self.assertIn('set "VERSION_FILE=%APP_DIR%VERSION"', bat_content)
        self.assertIn('set /p "LAMPYRE_VERSION="<"%VERSION_FILE%" 2>nul', bat_content)
        self.assertIn("Version %LAMPYRE_VERSION%", bat_content)

    def test_gpu_detection_uses_direct_nvidia_smi_without_python_probe(self):
        bat_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "Lancer_Lampyre.bat",
        )
        with open(bat_path, "r", encoding="utf-8") as stream:
            bat_content = stream.read()

        self.assertIn("nvidia-smi --query-gpu=name --format=csv", bat_content)
        self.assertNotIn("launcher_probe.py", bat_content)
        self.assertNotIn("Start-Job", bat_content)
        self.assertNotIn("Wait-Job", bat_content)

    def test_environment_check_validates_files_without_importing_torch(self):
        bat_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "Lancer_Lampyre.bat",
        )
        with open(bat_path, "r", encoding="utf-8") as stream:
            bat_content = stream.read()

        self.assertIn("[1/4] Verification de votre carte graphique", bat_content)
        self.assertIn("[2/4] Verification des dependances Lampyre", bat_content)
        self.assertIn("[3/4] Verification des composants installes", bat_content)
        self.assertIn("[4/4] Finalisation du demarrage", bat_content)
        self.assertNotIn("[2/2]", bat_content)
        self.assertIn(r'Lib\site-packages\torch\__init__.py', bat_content)
        self.assertIn(r'Lib\site-packages\torch\lib\torch_cuda.dll', bat_content)
        self.assertNotIn("Verification CUDA...", bat_content)
        self.assertNotIn("launcher_probe.py", bat_content)
        self.assertIn("certutil -hashfile", bat_content)
        self.assertIn('copy /b "%REQUIREMENTS_FILE%" "%HASH_INPUT%"', bat_content)
        self.assertIn('copy /b "%HASH_INPUT%"+"%CONSTRAINTS_FILE%"', bat_content)
        self.assertIn('copy /b "%HASH_INPUT%"+"%TORCH_CONSTRAINTS_FILE%"', bat_content)
        self.assertIn('set "FILE_HASH=%FILE_HASH: =%"', bat_content)
        self.assertNotIn("COMPUTE_REQUIREMENTS_HASH_FROM_POWERSHELL", bat_content)
        self.assertIn('show_step "1/3"', bat_content)
        self.assertIn('show_step "2/3"', bat_content)
        self.assertIn('show_step "3/3"', bat_content)

    def test_cloudflare_service_launcher_configures_tunnel_mode(self):
        bat_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "Service_web.bat",
        )
        with open(bat_path, "r", encoding="utf-8") as stream:
            bat_content = stream.read()

        self.assertIn('set "LAMPYRE_DISABLE_SOURCE_FILTERS=1"', bat_content)
        self.assertIn('set "LAMPYRE_NO_BROWSER=1"', bat_content)
        self.assertIn('set "LAMPYRE_PORT=38888"', bat_content)
        self.assertIn("Service_web.active.bat", bat_content)
        self.assertIn('set "LAMPYRE_SERVICE_APP_DIR=%~dp0"', bat_content)
        self.assertIn('call "%SERVICE_APP_DIR%Lancer_Lampyre.bat"', bat_content)
        self.assertIn(r'data\admin_code.txt', bat_content)
        self.assertIn("LAMPYRE_ADMIN_CODE", bat_content)


if __name__ == "__main__":
    unittest.main()
