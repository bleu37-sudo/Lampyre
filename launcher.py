import os
import sys
import socket
import subprocess
import threading
import time
import urllib.request
import webbrowser

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)
LOG_FILE = os.path.join(DATA_DIR, "lampyre.log")
MAX_LOG_BYTES = 5 * 1024 * 1024
MAX_LOG_ARCHIVES = 3


class TeeLogger:
    _file_lock = threading.Lock()
    _shared_file = None
    _filepath = LOG_FILE

    def __init__(self, filepath, stream):
        with self._file_lock:
            if TeeLogger._shared_file is None:
                TeeLogger._filepath = filepath
                self._rotate(filepath)
                TeeLogger._shared_file = open(
                    filepath, "a", encoding="utf-8", buffering=1
                )
        self.file = TeeLogger._shared_file
        self.stream = stream
        self.encoding = getattr(stream, "encoding", None) or "utf-8"

    @staticmethod
    def _rotate(filepath):
        if not os.path.exists(filepath) or os.path.getsize(filepath) < MAX_LOG_BYTES:
            return
        oldest = f"{filepath}.{MAX_LOG_ARCHIVES}"
        if os.path.exists(oldest):
            os.unlink(oldest)
        for index in range(MAX_LOG_ARCHIVES - 1, 0, -1):
            source = f"{filepath}.{index}"
            if os.path.exists(source):
                os.replace(source, f"{filepath}.{index + 1}")
        os.replace(filepath, f"{filepath}.1")

    def write(self, msg):
        if not isinstance(msg, str):
            msg = str(msg)
        with self._file_lock:
            try:
                shared_file = TeeLogger._shared_file
                if (
                    shared_file is not None
                    and shared_file.tell() >= MAX_LOG_BYTES
                ):
                    shared_file.close()
                    self._rotate(TeeLogger._filepath)
                    TeeLogger._shared_file = open(
                        TeeLogger._filepath,
                        "a",
                        encoding="utf-8",
                        buffering=1,
                    )
                    shared_file = TeeLogger._shared_file
                if shared_file is not None:
                    shared_file.write(msg)
            except Exception:
                pass
        if self.stream is not None:
            try:
                self.stream.write(msg)
            except UnicodeEncodeError:
                try:
                    self.stream.write(msg.encode(self.encoding, errors="replace").decode(self.encoding, errors="replace"))
                except Exception:
                    pass
            except Exception:
                pass

    def flush(self):
        with self._file_lock:
            try:
                if TeeLogger._shared_file is not None:
                    TeeLogger._shared_file.flush()
            except Exception:
                pass
        if self.stream is not None:
            try:
                self.stream.flush()
            except Exception:
                pass

    def isatty(self):
        return bool(self.stream and hasattr(self.stream, "isatty") and self.stream.isatty())

    def fileno(self):
        if self.stream is not None and hasattr(self.stream, "fileno"):
            return self.stream.fileno()
        raise OSError("TeeLogger has no fileno")


_tee = TeeLogger(LOG_FILE, sys.stdout)
sys.stdout = _tee
sys.stderr = TeeLogger(LOG_FILE, sys.stderr)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ["LAMPYRE_USER_DATA"] = DATA_DIR
os.environ["LAMPYRE_BUNDLE_DIR"] = APP_ROOT
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from backend.config import load_config
from backend.low_vram.bootstrap import bootstrap_low_vram

bootstrap_low_vram(load_config().get("settings") or {})

import uvicorn
from backend.server import app, updater

RESTART_EXIT_CODE = 3
DEFAULT_PORT = 38888
DEFAULT_HOST = "127.0.0.1"
FALLBACK_PORT_START = 38201
FALLBACK_PORT_END = 38400


def resolve_server_host() -> str:
    configured_host = os.environ.get("LAMPYRE_HOST", DEFAULT_HOST).strip()
    if configured_host not in {DEFAULT_HOST, "0.0.0.0"}:
        raise OSError(f"Adresse LAMPYRE_HOST invalide : {configured_host!r}.")
    return configured_host


def reserve_server_socket() -> tuple[socket.socket, int]:
    host = resolve_server_host()
    configured_port = os.environ.get("LAMPYRE_PORT", "").strip()
    if configured_port:
        try:
            port = int(configured_port)
        except ValueError as exc:
            raise OSError(f"Port LAMPYRE_PORT invalide : {configured_port!r}.") from exc
        if not 1 <= port <= 65535:
            raise OSError(f"Port LAMPYRE_PORT hors plage : {port}.")
        ports = (port,)
    else:
        ports = (DEFAULT_PORT, *range(FALLBACK_PORT_START, FALLBACK_PORT_END + 1))
    for port in ports:
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                server_socket.setsockopt(
                    socket.SOL_SOCKET,
                    socket.SO_EXCLUSIVEADDRUSE,
                    1,
                )
            server_socket.bind((host, port))
            server_socket.listen()
            return server_socket, port
        except OSError:
            server_socket.close()
    if configured_port:
        raise OSError(f"Le port configuré {configured_port} n'est pas disponible.")
    raise OSError(
        f"Aucun port disponible : {DEFAULT_PORT} ou "
        f"{FALLBACK_PORT_START}–{FALLBACK_PORT_END}."
    )


def get_free_port() -> int:
    server_socket, port = reserve_server_socket()
    server_socket.close()
    return port


def run_server(server_socket: socket.socket):
    host, port = server_socket.getsockname()[:2]
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    uvicorn.Server(config).run(sockets=[server_socket])


def wait_for_server(url: str, timeout: float = 45.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/status", timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


if __name__ == "__main__":
    try:
        server_socket, port = reserve_server_socket()
    except OSError as exc:
        print(f"[LAMPYRE] {exc}", flush=True)
        sys.exit(1)
    url = f"http://{DEFAULT_HOST}:{port}"
    server_thread = threading.Thread(
        target=run_server,
        args=(server_socket,),
        daemon=True,
    )
    server_thread.start()
    if not wait_for_server(url):
        print(
            "[LAMPYRE] Le serveur n'a pas démarré dans le délai imparti. "
            f"Consultez {LOG_FILE}.",
            flush=True,
        )
        sys.exit(1)
    print(f"[LAMPYRE] Application disponible sur : {url}", flush=True)
    print("[LAMPYRE] Cette adresse reste accessible si le navigateur ne s'ouvre pas automatiquement.", flush=True)
    admin_code_file = os.environ.get("LAMPYRE_ADMIN_CODE_FILE", "")
    if os.environ.get("LAMPYRE_ADMIN_CODE") and admin_code_file:
        print(
            "[LAMPYRE] Mode service web : accès administrateur distant avec le code "
            f"enregistré dans {admin_code_file} (Réglages & VRAM > Accès administrateur).",
            flush=True,
        )
    if os.environ.get("LAMPYRE_NO_BROWSER") != "1":
        webbrowser.open(url)
    while server_thread.is_alive():
        if updater.restart_event.wait(timeout=0.25):
            if os.environ.get("LAMPYRE_BATCH_ACTIVE_COPY") == "1":
                sys.exit(RESTART_EXIT_CODE)
            bat_path = os.path.join(APP_ROOT, "Lancer_Lampyre.bat")
            if os.name == "nt" and os.path.exists(bat_path):
                subprocess.Popen(
                    [
                        os.environ.get("COMSPEC", "cmd.exe"),
                        "/d",
                        "/s",
                        "/c",
                        f'call ""{bat_path}""',
                    ],
                    cwd=APP_ROOT,
                    close_fds=True,
                )
            else:
                subprocess.Popen(
                    [sys.executable, os.path.join(APP_ROOT, "launcher.py")],
                    cwd=APP_ROOT,
                    close_fds=True,
                )
            sys.exit(0)
        time.sleep(1)
    sys.exit(1)
