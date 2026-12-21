import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


APP_DIR = Path("/app")
DATA_DIR = APP_DIR / "data"
CREDENTIALS_PATH = DATA_DIR / "caddy-credentials.json"
PUBLIC_URL_PATH = DATA_DIR / "public-url.txt"
CADDY_CONFIG_PATH = Path("/tmp/caddy.json")
TUNNEL_LOG_PATH = DATA_DIR / "tunnel.log"
TUNNEL_URL_PATTERN = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def read_credentials() -> tuple[str, str]:
    try:
        credentials = json.loads(CREDENTIALS_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Les identifiants Caddy sont absents. Relancez Docker.bat."
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Le fichier d'identifiants Caddy est invalide.") from exc

    username = str(credentials.get("username", "")).strip()
    password = str(credentials.get("password", ""))
    if not username or not password:
        raise RuntimeError("Le nom d'utilisateur et le mot de passe sont obligatoires.")
    return username, password


def hash_password(password: str) -> str:
    result = subprocess.run(
        ["caddy", "hash-password", "--plaintext", password],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    password_hash = result.stdout.strip()
    if not password_hash:
        raise RuntimeError("Caddy n'a pas pu chiffrer le mot de passe.")
    return password_hash


def write_caddy_config(username: str, password_hash: str) -> None:
    config = {
        "admin": {"disabled": True},
        "apps": {
            "http": {
                "servers": {
                    "lampyre": {
                        "listen": [":8080"],
                        "routes": [
                            {
                                "handle": [
                                    {
                                        "handler": "authentication",
                                        "providers": {
                                            "http_basic": {
                                                "realm": "Lampyre",
                                                "accounts": [
                                                    {
                                                        "username": username,
                                                        "password": password_hash,
                                                    }
                                                ],
                                            }
                                        },
                                    },
                                    {
                                        "handler": "reverse_proxy",
                                        "upstreams": [{"dial": "127.0.0.1:38888"}],
                                    },
                                ]
                            }
                        ],
                    }
                }
            }
        },
    }
    CADDY_CONFIG_PATH.write_text(
        json.dumps(config, ensure_ascii=False),
        encoding="utf-8",
    )


def start_process(command: list[str], *, capture_output: bool = False) -> subprocess.Popen:
    return subprocess.Popen(
        command,
        cwd=APP_DIR,
        env=os.environ.copy(),
        stdout=subprocess.PIPE if capture_output else None,
        stderr=subprocess.STDOUT if capture_output else None,
        text=True,
        bufsize=1,
    )


def capture_tunnel_output(process: subprocess.Popen) -> None:
    assert process.stdout is not None
    TUNNEL_LOG_PATH.write_text("", encoding="utf-8")
    with TUNNEL_LOG_PATH.open("a", encoding="utf-8") as stream:
        for line in process.stdout:
            print(line, end="", flush=True)
            stream.write(line)
            stream.flush()
            match = TUNNEL_URL_PATTERN.search(line)
            if match:
                threading.Thread(
                    target=publish_when_reachable,
                    args=(match.group(0),),
                    daemon=True,
                ).start()


def publish_when_reachable(url: str) -> None:
    print(
        f"[TUNNEL] URL créée : {url}. Vérification de la propagation DNS...",
        flush=True,
    )
    while True:
        try:
            urllib.request.urlopen(url, timeout=15)
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                PUBLIC_URL_PATH.write_text(url, encoding="utf-8")
                print(f"[TUNNEL] Lampyre est publié sur {url}", flush=True)
                return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(5)


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_URL_PATH.unlink(missing_ok=True)
    processes: list[subprocess.Popen] = []

    try:
        username, password = read_credentials()
        password_hash = hash_password(password)
        write_caddy_config(username, password_hash)
        CREDENTIALS_PATH.unlink()

        print("[SERVICE] Démarrage du backend Lampyre...", flush=True)
        processes.append(start_process([sys.executable, str(APP_DIR / "launcher.py")]))
        print("[SERVICE] Démarrage de l'authentification Caddy...", flush=True)
        processes.append(start_process(["caddy", "run", "--config", str(CADDY_CONFIG_PATH)]))
        print("[TUNNEL] Connexion à Cloudflare Quick Tunnel...", flush=True)
        tunnel = start_process(
            [
                "cloudflared",
                "tunnel",
                "--no-autoupdate",
                "--url",
                "http://127.0.0.1:8080",
            ],
            capture_output=True,
        )
        processes.append(tunnel)
        threading.Thread(target=capture_tunnel_output, args=(tunnel,), daemon=True).start()

        while True:
            for process in processes:
                exit_code = process.poll()
                if exit_code is not None:
                    print(
                        f"[SERVICE] Processus {process.args[0]} arrêté (code {exit_code}).",
                        file=sys.stderr,
                        flush=True,
                    )
                    return exit_code or 1
            time.sleep(1)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"[ERREUR] {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
        deadline = time.monotonic() + 10
        for process in processes:
            if process.poll() is None:
                timeout = max(0, deadline - time.monotonic())
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(0))
    raise SystemExit(main())
