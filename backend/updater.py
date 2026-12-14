import hashlib
import json
import os
import re
import shutil
import ssl
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from collections.abc import Callable
from typing import Optional


DEFAULT_REPOSITORY = "https://github.com/bleu37-sudo/Lampyre"
DEFAULT_ASSET = "lampyre.zip"
DEFAULT_BRANCH = "main"
MAX_ARCHIVE_SIZE = 1024 * 1024 * 1024


class Updater:
    def __init__(self, app_root: str, repository: str = DEFAULT_REPOSITORY, asset_name: str = DEFAULT_ASSET, branch: str = DEFAULT_BRANCH):
        self.app_root = Path(app_root).resolve()
        self.repository = repository.rstrip("/")
        self.asset_name = asset_name
        self.branch = branch
        self.owner, self.repo = self._parse_repository(repository)
        self.lock = threading.Lock()
        self.downloading = False
        self.pending_restart = False
        self.last_error = ""
        self.latest_version = ""
        self.remote_branch = self.branch
        self.release_url = ""
        self.download_url = ""
        self.checksum_url = ""
        self.expected_sha256 = ""
        self.checksum_required = False
        self.restart_event = threading.Event()

    @staticmethod
    def _parse_repository(repository: str):
        parts = repository.rstrip("/").split("/")
        if len(parts) < 2:
            raise ValueError("URL de dépôt GitHub invalide")
        return parts[-2], parts[-1].removesuffix(".git")

    def current_version(self) -> str:
        version_file = self.app_root / "VERSION"
        if version_file.exists():
            return version_file.read_text(encoding="utf-8").strip() or "0.0.0"
        return "0.0.0"

    @staticmethod
    def _normalize_version(version: str) -> str:
        value = (version or "").strip()
        if value.lower().startswith("v"):
            value = value[1:]
        return value

    @staticmethod
    def _version_key(version: str):
        value = Updater._normalize_version(version)
        match = re.match(r"^(\d+(?:\.\d+)*)", value)
        if not match:
            return ()
        parts = tuple(int(part) for part in match.group(1).split("."))
        width = max(len(parts), 3)
        parts += (0,) * (width - len(parts))
        prerelease = re.search(r"(?:-|[^0-9])([a-z][a-z0-9]*)", value, re.I)
        return (*parts, 1 if prerelease is None else 0)

    @staticmethod
    def _sha256_from_text(text: str) -> str:
        match = re.search(r"(?i)(?<![0-9a-f])([0-9a-f]{64})(?![0-9a-f])", text or "")
        return match.group(1).lower() if match else ""

    def _urlopen(self, url: str):
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "Lampyre-Updater/1.0",
                "Cache-Control": "no-cache",
            },
        )
        context = ssl.create_default_context()
        return urllib.request.urlopen(request, timeout=30, context=context)

    def _release_details(self):
        api_url = f"https://api.github.com/repos/{self.owner}/{self.repo}/releases/latest"
        with self._urlopen(api_url) as response:
            release = json.load(response)
        version = self._normalize_version(str(release.get("tag_name") or ""))
        if not version:
            return None

        assets = release.get("assets") or []
        asset_by_name = {
            str(asset.get("name") or ""): asset
            for asset in assets
        }
        archive_asset = asset_by_name.get(self.asset_name)
        download_url = (
            str(archive_asset.get("browser_download_url") or "")
            if archive_asset
            else ""
        )
        if not download_url:
            download_url = str(release.get("zipball_url") or "")

        expected_sha256 = self._sha256_from_text(
            str(archive_asset.get("digest") or "") if archive_asset else ""
        )
        checksum_asset = None
        checksum_names = (
            f"{self.asset_name}.sha256",
            f"{self.asset_name}.sha256.txt",
            "SHA256",
            "SHA256.txt",
            "SHA256SUMS",
            "sha256sums.txt",
        )
        for name in checksum_names:
            if name in asset_by_name:
                checksum_asset = asset_by_name[name]
                break

        return {
            "version": version,
            "download_url": download_url,
            "checksum_url": str(checksum_asset.get("browser_download_url") or "") if checksum_asset else "",
            "expected_sha256": expected_sha256,
            "release_url": str(release.get("html_url") or f"{self.repository}/releases"),
        }

    def _branch_details(self):
        branches = [self.branch]
        if self.branch == "main":
            branches.append("master")
        for branch in branches:
            version_url = (
                f"https://raw.githubusercontent.com/"
                f"{self.owner}/{self.repo}/{branch}/VERSION"
                f"?cachebust={int(time.time())}"
            )
            try:
                with self._urlopen(version_url) as response:
                    version = self._normalize_version(response.read().decode("utf-8"))
                if version:
                    return {
                        "version": version,
                        "branch": branch,
                        "download_url": (
                            f"https://raw.githubusercontent.com/"
                            f"{self.owner}/{self.repo}/{branch}/{self.asset_name}"
                            f"?cachebust={int(time.time())}"
                        ),
                        "checksum_url": (
                            f"https://raw.githubusercontent.com/"
                            f"{self.owner}/{self.repo}/{branch}/{self.asset_name}.sha256"
                            f"?cachebust={int(time.time())}"
                        ),
                    }
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
        return None

    def check(self) -> dict:
        with self.lock:
            self.last_error = ""
        try:
            details = None
            try:
                details = self._release_details()
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                details = None

            checksum_required = details is not None
            release_url = f"{self.repository}/releases"
            checksum_url = ""
            expected_sha256 = ""
            remote_branch = self.branch
            if details is None:
                details = self._branch_details()
                checksum_required = True
                if details is None:
                    raise RuntimeError("Aucune version distante n'a été trouvée.")
                remote_branch = details["branch"]
                latest = details["version"]
                download_url = details["download_url"]
                checksum_url = details["checksum_url"]
                release_url = f"{self.repository}/tree/{remote_branch}"
            else:
                latest = details["version"]
                download_url = details["download_url"]
                checksum_url = details["checksum_url"]
                expected_sha256 = details["expected_sha256"]
                release_url = details["release_url"]

            if not download_url:
                raise RuntimeError("La Release ne contient aucune archive de mise à jour.")

            current = self._normalize_version(self.current_version())
            update_available = bool(latest) and bool(current)
            if update_available:
                update_available = self._version_key(latest) > self._version_key(current)
            with self.lock:
                self.latest_version = latest
                self.remote_branch = remote_branch
                self.release_url = release_url
                self.download_url = download_url
                self.checksum_url = checksum_url
                self.expected_sha256 = expected_sha256
                self.checksum_required = checksum_required
            return self.status_locked(update_available)
        except Exception as exc:
            with self.lock:
                self.last_error = str(exc)
            return self.status_locked(False)

    def status_locked(self, update_available: Optional[bool] = None) -> dict:
        if update_available is None:
            current = self.current_version()
            update_available = bool(self.latest_version) and bool(current)
            if update_available:
                update_available = self._version_key(self.latest_version) > self._version_key(current)
        return {
            "current_version": self.current_version(),
            "latest_version": self.latest_version,
            "update_available": update_available,
            "downloading": self.downloading,
            "pending_restart": self.pending_restart,
            "release_url": self.release_url,
            "error": self.last_error,
        }

    def status(self) -> dict:
        with self.lock:
            return self.status_locked()

    @staticmethod
    def _safe_relative_path(name: str) -> Path:
        normalized = (name or "").replace("\\", "/")
        path = Path(normalized)
        if not normalized or path.is_absolute() or path.drive or any(part in ("", ".", "..") for part in path.parts):
            raise RuntimeError("Archive contenant un chemin invalide.")
        return path

    def _read_expected_checksum(self) -> str:
        if self.expected_sha256:
            return self.expected_sha256
        if not self.checksum_url:
            if self.checksum_required:
                raise RuntimeError("La Release ne fournit pas de somme SHA256.")
            return ""
        with self._urlopen(self.checksum_url) as response:
            checksum_data = response.read(65537)
            if len(checksum_data) > 65536:
                raise RuntimeError("Fichier SHA256 trop volumineux.")
        checksum_text = checksum_data.decode("utf-8", errors="replace")
        matching_lines = [
            line
            for line in checksum_text.splitlines()
            if self.asset_name.lower() in line.lower()
        ]
        checksum = self._sha256_from_text(
            "\n".join(matching_lines) if matching_lines else checksum_text
        )
        if not checksum:
            raise RuntimeError("La somme SHA256 de la Release est invalide.")
        return checksum

    def _download_archive(self, url: str, archive: Path) -> None:
        with self._urlopen(url) as response:
            headers = getattr(response, "headers", {})
            raw_length = headers.get("Content-Length") if headers else None
            content_length = None
            if raw_length is not None:
                try:
                    content_length = int(raw_length)
                except (TypeError, ValueError) as exc:
                    raise RuntimeError("Content-Length invalide.") from exc
                if content_length < 0:
                    raise RuntimeError("Content-Length invalide.")
                if content_length > MAX_ARCHIVE_SIZE:
                    raise RuntimeError("Archive de mise à jour trop volumineuse.")

            total = 0
            with open(archive, "wb") as target:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_ARCHIVE_SIZE:
                        raise RuntimeError("Archive de mise à jour trop volumineuse.")
                    target.write(chunk)
            if content_length is not None and total != content_length:
                raise RuntimeError(
                    f"Téléchargement incomplet ({total} octets reçus sur {content_length})."
                )

    @staticmethod
    def _write_manifest_file(path: Path, files: set[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps({"files": sorted(files)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, path)

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as source:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _read_manifest_file(path: Path) -> set[str]:
        if not path.exists():
            return set()
        value = json.loads(path.read_text(encoding="utf-8"))
        files = value.get("files") if isinstance(value, dict) else value
        if not isinstance(files, list) or not all(isinstance(item, str) for item in files):
            raise RuntimeError("Manifeste d'installation invalide.")
        result = set()
        for item in files:
            relative = Updater._safe_relative_path(item)
            if relative.parts[0] in {"runtime", "data", ".git"}:
                continue
            result.add(relative.as_posix())
        return result

    def _read_previous_archive_manifest(self) -> set[str]:
        previous_archive = self.app_root / self.asset_name
        if not previous_archive.exists():
            return set()
        result = set()
        try:
            with zipfile.ZipFile(previous_archive, "r") as archive:
                names = [name for name in archive.namelist() if not name.endswith("/")]
        except (OSError, zipfile.BadZipFile) as exc:
            raise RuntimeError(
                "Impossible d'initialiser le manifeste depuis lampyre.zip."
            ) from exc
        candidates = []
        for name in names:
            relative = self._safe_relative_path(name)
            if relative.parts[0] in {"runtime", "data", ".git"}:
                continue
            candidates.append(relative)
        root_prefix = None
        if candidates and not any(
            path.name == "launcher.py" and len(path.parts) == 1
            for path in candidates
        ):
            launcher_parents = [
                path.parent for path in candidates if path.name == "launcher.py"
            ]
            if len(launcher_parents) == 1:
                root_prefix = launcher_parents[0]
        for relative in candidates:
            if root_prefix is not None:
                try:
                    relative = relative.relative_to(root_prefix)
                except ValueError:
                    continue
            result.add(relative.as_posix())
        return result

    def _locate_package_root(self, staging: Path) -> Path:
        package_root = staging
        if not (package_root / "launcher.py").exists():
            matches = [
                child
                for child in staging.iterdir()
                if child.is_dir() and (child / "launcher.py").exists()
            ]
            if len(matches) == 1:
                package_root = matches[0]
        return package_root

    @staticmethod
    def _remove_empty_parents(path: Path, stop: Path) -> None:
        parent = path.parent
        while parent != stop:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

    def _apply_package(self, package_root: Path, backup_root: Path) -> None:
        required = [
            package_root / "launcher.py",
            package_root / "backend" / "server.py",
            package_root / "backend" / "prompts" / "prompt_to_json.md",
            package_root / "frontend" / "index.html",
            package_root / "frontend" / "styles.css",
            package_root / "frontend" / "api.js",
            package_root / "frontend" / "media.js",
            package_root / "frontend" / "versions-utils.js",
            package_root / "frontend" / "history.js",
            package_root / "frontend" / "versions.js",
            package_root / "frontend" / "settings.js",
            package_root / "frontend" / "prompt-editor.js",
            package_root / "frontend" / "app.js",
            package_root / "frontend" / "lampyre_fin_traitement.wav",
            package_root / "Lancer_Lampyre.bat",
        ]
        missing = [str(path.relative_to(package_root)) for path in required if not path.exists()]
        if missing:
            raise RuntimeError("Archive incomplète : " + ", ".join(missing))

        manifest_path = self.app_root / "data" / ".lampyre-installed-files.json"
        old_files = self._read_manifest_file(manifest_path)
        if not manifest_path.exists():
            old_files = self._read_previous_archive_manifest()
        protected = {"runtime", "data", ".git", ".lampyre-update", ".lampyre-backup"}
        package_files = {}
        for source in package_root.rglob("*"):
            if not source.is_file() or source.is_symlink():
                continue
            relative = self._safe_relative_path(source.relative_to(package_root).as_posix())
            if relative.parts[0] in protected:
                continue
            package_files[relative.as_posix()] = source

        new_files = set(package_files)
        obsolete_files = old_files - new_files
        transaction = new_files | obsolete_files
        if backup_root.exists():
            shutil.rmtree(backup_root)
        backup_root.mkdir(parents=True)

        manifest_existed = manifest_path.exists()
        if manifest_existed:
            shutil.copy2(manifest_path, backup_root / ".manifest.json")

        for relative_name in sorted(transaction):
            relative = self._safe_relative_path(relative_name)
            destination = self.app_root / relative
            if destination.exists() and destination.is_file():
                backup = backup_root / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(destination, backup)

        try:
            for relative_name in sorted(package_files):
                relative = self._safe_relative_path(relative_name)
                destination = self.app_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_name(f".{destination.name}.lampyre-new")
                if temporary.exists():
                    temporary.unlink()
                shutil.copy2(package_files[relative_name], temporary)
                os.replace(temporary, destination)

            for relative_name in sorted(obsolete_files, reverse=True):
                relative = self._safe_relative_path(relative_name)
                destination = self.app_root / relative
                if destination.exists() and destination.is_file():
                    destination.unlink()
                self._remove_empty_parents(destination, self.app_root)

            self._write_manifest_file(manifest_path, new_files)
        except Exception as exc:
            rollback_errors = []
            for relative_name in sorted(transaction, reverse=True):
                relative = self._safe_relative_path(relative_name)
                destination = self.app_root / relative
                backup = backup_root / relative
                try:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if backup.exists():
                        temporary = destination.with_name(f".{destination.name}.lampyre-rollback")
                        shutil.copy2(backup, temporary)
                        os.replace(temporary, destination)
                    elif destination.exists() and destination.is_file():
                        destination.unlink()
                except Exception as rollback_exc:
                    rollback_errors.append(f"{relative_name}: {rollback_exc}")
            try:
                manifest_backup = backup_root / ".manifest.json"
                if manifest_existed:
                    shutil.copy2(manifest_backup, manifest_path)
                elif manifest_path.exists():
                    manifest_path.unlink()
            except Exception as rollback_exc:
                rollback_errors.append(f"manifest: {rollback_exc}")
            if rollback_errors:
                raise RuntimeError(
                    f"{exc} (retour arrière incomplet : {'; '.join(rollback_errors)})"
                ) from exc
            raise

    def _reserve_download(self) -> dict:
        with self.lock:
            if self.downloading:
                return {"ok": False, "started": False, "error": "Une mise à jour est déjà en cours."}
            if self.pending_restart:
                return {
                    "ok": True,
                    "started": False,
                    "message": "La mise à jour est prête. Redémarrage nécessaire.",
                    "restart_required": True,
                }
            self.downloading = True
            self.last_error = ""
        return {"ok": True, "started": True}

    def _set_download_error(self, error: BaseException) -> dict:
        with self.lock:
            self.downloading = False
            self.last_error = str(error)
        return {"ok": False, "started": False, "error": str(error)}

    def start_download_and_apply(
        self,
        before_download: Optional[Callable[[], None]] = None,
        on_finished: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        reservation = self._reserve_download()
        if not reservation["ok"] or not reservation["started"]:
            return reservation

        def run() -> None:
            try:
                if before_download is not None:
                    before_download()
                result = self._download_and_apply_reserved()
            except Exception as exc:
                result = self._set_download_error(exc)
            finally:
                if on_finished is not None:
                    on_finished(result)

        try:
            worker = threading.Thread(target=run, name="lampyre-updater", daemon=True)
            worker.start()
        except Exception as exc:
            return self._set_download_error(exc)
        return {
            "ok": True,
            "started": True,
            "message": "Téléchargement et installation de la mise à jour démarrés en arrière-plan.",
        }

    def download_and_apply(self) -> dict:
        reservation = self._reserve_download()
        if not reservation["ok"] or not reservation["started"]:
            return reservation
        return self._download_and_apply_reserved()

    def _download_and_apply_reserved(self) -> dict:
        with self.lock:
            download_url = self.download_url

        if not download_url:
            checked = self.check()
            with self.lock:
                download_url = self.download_url
            if checked.get("error"):
                with self.lock:
                    self.downloading = False
                return {"ok": False, "error": checked["error"]}

        data_dir = self.app_root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        staging = data_dir / ".lampyre-update"
        backup = data_dir / ".lampyre-backup"
        archive = data_dir / ".lampyre-update.zip"
        try:
            if staging.exists():
                shutil.rmtree(staging)
            if backup.exists():
                shutil.rmtree(backup)
            staging.mkdir(parents=True)
            if archive.exists():
                archive.unlink()

            expected_sha256 = self._read_expected_checksum()
            self._download_archive(download_url, archive)
            if expected_sha256:
                actual_sha256 = self._file_sha256(archive)
                if actual_sha256 != expected_sha256.lower():
                    raise RuntimeError("La somme SHA256 de l'archive ne correspond pas.")

            with zipfile.ZipFile(archive, "r") as package:
                for member in package.infolist():
                    relative = self._safe_relative_path(member.filename)
                    destination = (staging / relative).resolve()
                    staging_resolved = staging.resolve()
                    if os.path.commonpath((str(destination), str(staging_resolved))) != str(staging_resolved):
                        raise RuntimeError("Archive contenant un chemin invalide.")
                if sum(member.file_size for member in package.infolist()) > MAX_ARCHIVE_SIZE:
                    raise RuntimeError("Archive de mise à jour décompressée trop volumineuse.")
                package.extractall(staging)

            package_root = self._locate_package_root(staging)
            self._apply_package(package_root, backup)

            with self.lock:
                self.pending_restart = True
                self.downloading = False
            return {
                "ok": True,
                "message": f"Lampyre {self.latest_version} a été installée. Redémarrage nécessaire.",
                "restart_required": True,
            }
        except Exception as exc:
            with self.lock:
                self.downloading = False
                self.last_error = str(exc)
            return {"ok": False, "error": str(exc)}
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            if not self.last_error and backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            if archive.exists():
                archive.unlink(missing_ok=True)

    def restart(self) -> dict:
        with self.lock:
            if not self.pending_restart:
                return {"ok": False, "error": "Aucune mise à jour installée en attente."}
        threading.Timer(0.8, self.restart_event.set).start()
        return {"ok": True, "message": "Lampyre va redémarrer."}
