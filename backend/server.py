import io
import json
import logging
import os
import socket
import time
import base64
import binascii
import copy
import re
import threading
import webbrowser
from collections import deque
from contextlib import asynccontextmanager
from urllib.parse import urlsplit
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from backend.engine import (
    FiboTurboEngine,
    MODEL_ID,
    DEFAULT_SETTINGS,
    normalize_settings,
    load_config,
    save_config,
)
from backend.change_mask import recommended_proposal_index
from backend.jobs import Job, JobQueue, QueueFullError, SessionBusyError
from backend.low_vram.exceptions import ResolutionPolicyRequiredError
from backend.low_vram.resolution import build_resolution_estimate
from backend.sessions import Session, SessionLimitError, SessionRegistry
from backend.updater import Updater

BUNDLE_DIR = os.environ.get(
    "LAMPYRE_BUNDLE_DIR",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
FRONTEND_HTML = os.path.join(BUNDLE_DIR, "frontend", "index.html")
FRONTEND_LOGO = os.path.join(BUNDLE_DIR, "frontend", "logo.png")
FRONTEND_CSS = os.path.join(BUNDLE_DIR, "frontend", "styles.css")
COMPLETION_SOUND = os.path.join(
    BUNDLE_DIR, "frontend", "lampyre_fin_traitement.wav"
)
FRONTEND_JS_FILES = {
    name: os.path.join(BUNDLE_DIR, "frontend", name)
    for name in (
        "i18n.js",
        "api.js",
        "media.js",
        "versions-utils.js",
        "history.js",
        "versions.js",
        "settings.js",
        "processing.js",
        "prompt-editor.js",
        "app.js",
    )
}

HF_LOGIN_URL = "https://huggingface.co/login"
HF_MODEL_URL = f"https://huggingface.co/{MODEL_ID}"
HF_TOKENS_URL = "https://huggingface.co/settings/tokens"

log_buffer: deque[tuple[int, str]] = deque(maxlen=300)
_log_sequence = 0
logger = logging.getLogger("LampyreServer")
_log_lock = threading.Lock()
MAX_REQUEST_BYTES = int(os.environ.get("LAMPYRE_MAX_REQUEST_BYTES", 512 * 1024 * 1024))
MAX_IMAGE_PIXELS = int(os.environ.get("LAMPYRE_MAX_IMAGE_PIXELS", 64_000_000))
SOURCE_FILTERS_DISABLED = (
    os.environ.get("LAMPYRE_DISABLE_SOURCE_FILTERS", "").strip().lower()
    in {"1", "true", "yes", "on"}
)
IN_DOCKER = (
    os.environ.get("LAMPYRE_IN_DOCKER", "").strip().lower()
    in {"1", "true", "yes", "on"}
)
SESSION_COOKIE = "lampyre_session"
SESSION_HEADERS = ("x-lampyre-session-token", "x-lampyre-session")
ASYNC_HEADER = "x-lampyre-async"
ADMIN_CODE = os.environ.get("LAMPYRE_ADMIN_CODE", "").strip()
ABANDONED_JOB_SECONDS = float(os.environ.get("LAMPYRE_ABANDONED_JOB_SECONDS", 120))
FORWARDED_HEADERS = ("cf-connecting-ip", "x-forwarded-for", "x-real-ip", "forwarded")
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

sessions = SessionRegistry(
    idle_seconds=float(os.environ.get("LAMPYRE_SESSION_IDLE_SECONDS", 2 * 3600)),
    max_sessions=int(os.environ.get("LAMPYRE_MAX_SESSIONS", 200)),
)


def push_log(msg: str):
    global _log_sequence
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    with _log_lock:
        _log_sequence += 1
        log_buffer.append((_log_sequence, line))
    print(line, flush=True)


def _current_log_sequence() -> int:
    with _log_lock:
        return _log_sequence


def _recent_logs(after_sequence: int = 0) -> list[str]:
    with _log_lock:
        return [line for sequence, line in log_buffer if sequence > after_sequence]


def _report_failure(endpoint: str, exc: BaseException) -> str:
    """Journalise une erreur d'endpoint (UI + fichier) et renvoie le détail HTTP."""
    detail = f"{type(exc).__name__}: {exc}"
    is_oom = engine._is_cuda_oom(exc)
    push_log(f"[{endpoint} ERREUR] {detail}")
    if is_oom:
        engine.log_oom_diagnostics(exc, endpoint)
        detail += " — Diagnostic détaillé dans les journaux (balise [OOM])."
    else:
        logger.error("%s : échec de la requête", endpoint, exc_info=exc)
    return detail


engine = FiboTurboEngine(log_callback=push_log)
updater = Updater(BUNDLE_DIR)

status_state = {
    "state": "loading",
    "processing": False,
    "models_restoring": False,
    "message": "Serveur connecté. Vérification du cache local et de l'authentification...",
    "gpu": engine.gpu_name,
    "cuda_available": engine.device == "cuda",
    "hf_login_url": HF_LOGIN_URL,
    "hf_model_url": HF_MODEL_URL,
    "hf_tokens_url": HF_TOKENS_URL,
}
_status_lock = threading.RLock()

_worker_lock = threading.Lock()
_inference_lock = threading.Lock()
_config_lock = threading.RLock()
_config_cache: dict | None = None
_tile_progress_lock = threading.Lock()


class _ProgressState:
    """Progression et choix de masque VHR d'un rendu, rattachés à une session."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.sequence = 0
        self.events: list[dict] = []
        self.mask_event = threading.Event()
        self.mask_selected: int | None = None
        self.mask_pending = False
        # Seul un client asynchrone sonde régulièrement : son silence signifie
        # que la page a été fermée.
        self.track_owner = True


_progress_states: dict[str, _ProgressState] = {}
MAX_PROGRESS_STATES = 256


class EditRequest(BaseModel):
    image_b64: str
    mask_b64: str
    prompt: str = ""
    steps: int | None = None
    seed: int | None = None
    reference_count: int = 1
    settings: dict | None = None
    resolution_policy: str = "auto"
    progress_id: str = ""


class UpscaleRequest(BaseModel):
    image_b64: str
    scale_factor: int = 2
    settings: dict | None = None


class ResolutionEstimateRequest(BaseModel):
    image_b64: str
    mask_b64: str
    settings: dict | None = None


class ResolutionMetadataRequest(BaseModel):
    width: int
    height: int
    settings: dict | None = None


class DescribeRequest(BaseModel):
    image_b64: str
    mask_b64: str = ""
    language: str = "fr"


class EnhancePromptRequest(BaseModel):
    prompt: str
    mode: str = "detailed"
    language: str = "fr"
    image_b64: str = ""
    mask_b64: str = ""


class AuthRequest(BaseModel):
    hf_token: str


class SettingsRequest(BaseModel):
    settings: dict
    reload_model: bool = False


class VhrMaskApprovalRequest(BaseModel):
    progress_id: str
    proposal_index: int


def _set_status(**values):
    with _status_lock:
        status_state.update(values)


def _begin_tile_progress(progress_id: str, session_id: str = ""):
    # Calculé avant de prendre le verrou de progression : la file prend ses
    # propres verrous puis celui-ci lors des purges.
    protected = job_queue.active_progress_ids()
    with _tile_progress_lock:
        existing = _progress_states.get(progress_id)
        if existing is not None and existing.session_id != session_id:
            raise HTTPException(
                status_code=409,
                detail="Identifiant de progression déjà utilisé.",
            )
        if existing is None and len(_progress_states) >= MAX_PROGRESS_STATES:
            evictable = next(
                (key for key in _progress_states if key not in protected), None
            )
            if evictable is None:
                raise HTTPException(
                    status_code=503,
                    detail="Trop de traitements suivis. Réessayez plus tard.",
                )
            _progress_states.pop(evictable)
        _progress_states[progress_id] = _ProgressState(session_id)


def _end_tile_progress(progress_id: str):
    with _tile_progress_lock:
        _progress_states.pop(progress_id, None)


def _publish_tile_progress(progress_id: str, event: dict):
    serialized = {
        key: value
        for key, value in event.items()
        if key not in ("image", "history_image", "proposals")
    }
    image = event.get("image")
    if image is not None:
        buffer = io.BytesIO()
        image.convert("RGB").save(
            buffer,
            format="JPEG",
            quality=88,
            subsampling=0,
            optimize=False,
        )
        serialized["image_b64"] = (
            "data:image/jpeg;base64,"
            + base64.b64encode(buffer.getvalue()).decode("ascii")
        )
    history_image = event.get("history_image")
    if history_image is not None:
        history_buffer = io.BytesIO()
        history_image.convert("RGB").save(
            history_buffer,
            format="PNG",
            compress_level=1,
            optimize=False,
        )
        serialized["history_image_b64"] = (
            "data:image/png;base64,"
            + base64.b64encode(history_buffer.getvalue()).decode("ascii")
        )
    proposals = event.get("proposals")
    if proposals is not None:
        serialized["proposals"] = []
        for proposal in proposals:
            serialized_proposal = {
                key: value for key, value in proposal.items() if key != "image"
            }
            proposal_image = proposal.get("image")
            if proposal_image is not None:
                proposal_buffer = io.BytesIO()
                proposal_image.convert("RGB").save(
                    proposal_buffer,
                    format="JPEG",
                    quality=90,
                    subsampling=0,
                    optimize=False,
                )
                serialized_proposal["image_b64"] = (
                    "data:image/jpeg;base64,"
                    + base64.b64encode(proposal_buffer.getvalue()).decode("ascii")
                )
            serialized["proposals"].append(serialized_proposal)
    with _tile_progress_lock:
        state = _progress_states.get(progress_id)
        if state is None:
            return
        state.sequence += 1
        serialized["sequence"] = state.sequence
        state.events.append(serialized)


def _tile_progress_snapshot(
    progress_id: str, after: int, session_id: str | None = None
) -> dict:
    with _tile_progress_lock:
        state = _progress_states.get(progress_id)
        if state is None or (session_id is not None and state.session_id != session_id):
            return {
                "progress_id": progress_id,
                "matching": False,
                "processing": bool(_status_snapshot()["processing"]),
                "next_sequence": 0,
                "events": [],
            }
        state.events = [
            event for event in state.events if int(event["sequence"]) > after
        ]
        events = [dict(event) for event in state.events]
        return {
            "progress_id": progress_id,
            "matching": True,
            "processing": bool(_status_snapshot()["processing"]),
            "next_sequence": state.sequence,
            "events": events,
        }


def _progress_owner_is_gone(state: _ProgressState) -> bool:
    if not state.session_id or not state.track_owner:
        return False
    idle = sessions.seconds_since_seen(state.session_id)
    return idle is None or idle > ABANDONED_JOB_SECONDS


def _await_vhr_mask_selection(progress_id: str, proposals: list[dict]) -> int:
    with _tile_progress_lock:
        state = _progress_states.get(progress_id)
    if state is None:
        return recommended_proposal_index(proposals)
    state.mask_pending = True
    _publish_tile_progress(progress_id, {
        "kind": "mask_proposals",
        "mode": "global_then_hr_tiles",
        "stage": "mask_approval",
        "step": 2,
        "total_steps": 4,
        "percent": 45,
        "proposals": proposals,
        "recommended": recommended_proposal_index(proposals),
        "label": "VHR 2/4 — choisissez le masque à utiliser",
    })
    try:
        while True:
            engine._check_cancelled()
            if _progress_owner_is_gone(state):
                raise InterruptedError(
                    "Choix du masque VHR abandonné : la page ne répond plus."
                )
            if state.mask_event.wait(0.25):
                selected = state.mask_selected
                if isinstance(selected, int) and 0 <= selected < len(proposals):
                    return selected
                state.mask_selected = None
                state.mask_event.clear()
    finally:
        state.mask_pending = False


def _status_snapshot() -> dict:
    with _status_lock:
        return dict(status_state)


def _job_started(job: Job):
    # Une annulation arrivée juste après le job précédent ne doit pas viser celui-ci.
    engine._cancel_event.clear()
    job.log_start_seq = _current_log_sequence()
    _set_status(processing=True)


def _job_finished(_job: Job):
    engine.set_tile_progress_callback(None)
    engine.set_vhr_mask_selection_callback(None)
    _set_status(processing=False)


def _cancel_running_job(job: Job):
    engine.request_cancel()
    push_log(f"[{job.label}] Arrêt immédiat du traitement demandé.")


def _purge_job(job: Job):
    if job.progress_id:
        _end_tile_progress(job.progress_id)


def _translate_job_error(job: Job, exc: BaseException) -> tuple[int, object]:
    if isinstance(exc, HTTPException):
        return exc.status_code, exc.detail
    if isinstance(exc, ResolutionPolicyRequiredError):
        return 422, _resolution_policy_http_error(exc).detail
    if isinstance(exc, InterruptedError):
        push_log(f"[{job.label} ANNULATION] {exc}")
        return 409, str(exc)
    if isinstance(exc, ValueError):
        push_log(f"[{job.label} AVERTISSEMENT] {exc}")
        return 400, str(exc)
    return 500, _report_failure(job.label, exc)


def _job_is_abandoned(job: Job) -> bool:
    idle = sessions.seconds_since_seen(job.session_id)
    return idle is None or idle > ABANDONED_JOB_SECONDS


job_queue = JobQueue(
    _inference_lock,
    max_queue=int(os.environ.get("LAMPYRE_MAX_QUEUE", 20)),
    on_start=_job_started,
    on_finish=_job_finished,
    on_cancel_running=_cancel_running_job,
    on_purge=_purge_job,
    error_translator=_translate_job_error,
    is_abandoned=_job_is_abandoned,
)


def _get_cached_config() -> dict:
    global _config_cache
    with _config_lock:
        if _config_cache is None:
            _config_cache = load_config()
        return copy.deepcopy(_config_cache)


def _save_cached_config(cfg: dict):
    global _config_cache
    with _config_lock:
        save_config(cfg)
        _config_cache = copy.deepcopy(cfg)


PLACEMENT_SETTINGS = {
    "low_vram_enabled",
    "low_vram_profile",
    "low_vram_profile_override",
    "vram_safety_coefficient",
    "working_vram_mb",
    "working_vram_percent",
    "model_vram_budgets",
    "pinned_memory",
    "partial_pinning",
    "smart_pinning",
    "perc_reserved_mem_max",
    "block_streaming",
    "async_prefetch",
    "prefetch_blocks",
    "transfer_streams",
    "record_stream",
    "quantization_mode",
    "transformer_quantization",
    "extra_models_to_quantize",
    "preserve_sensitive_layers",
    "lock_dtype",
    "convert_float_weights_to",
}


def _update_status(msg: str):
    _set_status(
        message=msg,
        gpu=engine.gpu_name,
        cuda_available=engine.device == "cuda",
    )


def _is_auth_error(err) -> bool:
    if isinstance(err, GatedRepoError):
        return True
    if isinstance(err, (RepositoryNotFoundError, HfHubHTTPError)):
        response = getattr(err, "response", None)
        return getattr(response, "status_code", None) in (401, 403)

    err_text = str(err)
    low = err_text.lower()
    return (
        "authentification requise" in low
        or bool(re.search(r"(?<!\d)(401|403)(?!\d)", low))
        or "gated repo" in low
        or "access to model" in low
        or "unauthorized" in low
    )


def _init_worker(
    explicit_token: str = "",
    force_reload: bool = False,
    inference_lock_acquired: bool = False,
):
    if not inference_lock_acquired:
        _inference_lock.acquire()
    lock_held = True
    try:
        if _run_init_worker(explicit_token, force_reload):
            # Qwen3-VL est prêt : les demandes d'aide au prompt passent avant FIBO.
            _inference_lock.release()
            lock_held = False
            _wait_for_idle_gpu_queue()
            _inference_lock.acquire()
            lock_held = True
            _run_fibo_stage(explicit_token)
    finally:
        if lock_held:
            _inference_lock.release()


def _wait_for_idle_gpu_queue(poll_s: float = 0.25):
    # Laisse un job déjà en attente prendre le verrou GPU avant de vérifier la file.
    time.sleep(poll_s)
    while True:
        summary = job_queue.summary()
        if not summary["queued"] and not summary["running"]:
            return
        time.sleep(poll_s)


def _report_init_failure(exc: Exception):
    err_text = _report_failure("INIT", exc)
    if _is_auth_error(exc):
        _set_status(
            state="needs_auth",
            message=(
                f"Accès refusé ou authentification incomplète ({err_text}). "
                "Vérifiez votre connexion navigateur à Hugging Face, l'acceptation des conditions du modèle et votre jeton."
            ),
        )
    else:
        _set_status(state="error", message=f"Erreur : {err_text}")


def _load_fibo_and_mark_ready(explicit_token: str, settings: dict):
    engine.load_model(
        hf_token=explicit_token,
        progress_callback=_update_status,
        settings=settings,
    )
    _set_status(
        state="ready",
        gpu=engine.gpu_name,
        cuda_available=engine.device == "cuda",
        message=f"Prêt — {engine.gpu_name}",
    )
    push_log(f"[INIT OK] Application prête sur {engine.gpu_name}.")


def _run_fibo_stage(explicit_token: str = ""):
    with _worker_lock:
        cfg = _get_cached_config()
        current_settings = normalize_settings(cfg.get("settings", dict(DEFAULT_SETTINGS)))
        try:
            _load_fibo_and_mark_ready(explicit_token, current_settings)
        except Exception as exc:
            _report_init_failure(exc)


def _run_init_worker(explicit_token: str = "", force_reload: bool = False) -> bool:
    """Prépare le moteur ; True si seul Qwen3-VL est chargé et que FIBO reste à charger."""
    with _worker_lock:
        cfg = _get_cached_config()
        current_settings = normalize_settings(cfg.get("settings", dict(DEFAULT_SETTINGS)))
        _set_status(state="loading")

        if engine.is_model_downloaded():
            push_log("[CACHE OK] Modèle détecté sur disque : chargement local direct.")
            _set_status(message="Modèle détecté sur disque : chargement local...")
        else:
            resolved = engine.resolve_token(explicit_token)
            if not resolved:
                msg = (
                    "Authentification Hugging Face requise pour télécharger le modèle. "
                    "Ouvrez Hugging Face dans votre navigateur, connectez-vous, acceptez l'accès au modèle, "
                    "puis collez votre jeton (Read) ci-dessous."
                )
                _set_status(state="needs_auth", message=msg)
                push_log(f"[AUTH REQUISE] {msg}")
                return False

            ok, auth_msg = engine.verify_token(resolved)
            push_log(f"[AUTH] {auth_msg}")
            if not ok:
                _set_status(state="needs_auth", message=auth_msg)
                return False

        try:
            if engine.pipe is None and engine.load_prompt_encoder(
                progress_callback=_update_status,
                settings=current_settings,
            ):
                _set_status(
                    message="Assistant prompt prêt (Qwen3-VL) — chargement de FIBO 2.0..."
                )
                push_log(
                    "[INIT] Qwen3-VL prêt : l'assistant prompt est utilisable, "
                    "FIBO 2.0 se charge ensuite."
                )
                return True
            _load_fibo_and_mark_ready(explicit_token, current_settings)
        except Exception as exc:
            _report_init_failure(exc)
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = _get_cached_config()
    push_log("[SERVEUR] FastAPI démarré.")
    threading.Thread(target=_init_worker, args=(cfg.get("hf_token", ""), False), daemon=True).start()
    threading.Thread(target=updater.check, daemon=True).start()
    yield
    push_log("[SERVEUR] Arrêt de FastAPI.")


app = FastAPI(title="Lampyre", lifespan=lifespan)


def _is_loopback_host(host: str) -> bool:
    hostname = urlsplit(f"//{host}").hostname
    return hostname in {"127.0.0.1", "localhost", "::1"}


def _is_forwarded(request: Request) -> bool:
    return any(request.headers.get(name) for name in FORWARDED_HEADERS)


def _is_local_request(request: Request) -> bool:
    """Requête faite depuis la machine elle-même (pas via le tunnel)."""
    return _is_loopback_host(request.headers.get("host", "")) and not _is_forwarded(request)


def _client_key(request: Request) -> str:
    forwarded = (
        request.headers.get("cf-connecting-ip")
        or (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        or request.headers.get("x-real-ip")
    )
    if forwarded:
        return forwarded
    return request.client.host if request.client else "inconnu"


def _supplied_session_token(request: Request) -> str:
    for name in SESSION_HEADERS:
        value = request.headers.get(name)
        if value:
            return value
    return request.cookies.get(SESSION_COOKIE) or ""


def _request_is_https(request: Request) -> bool:
    forwarded_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0]
    return request.url.scheme == "https" or forwarded_proto.strip().lower() == "https"


def _may_create_session(request: Request) -> bool:
    path = request.url.path
    return request.method in {"GET", "HEAD"} and (
        not path.startswith("/api/") or path == "/api/status"
    )


@app.middleware("http")
async def local_security(request: Request, call_next):
    host = request.headers.get("host", "")
    if not SOURCE_FILTERS_DISABLED and not _is_loopback_host(host):
        return JSONResponse(status_code=403, content={"detail": "Hôte non autorisé."})

    session = sessions.get(_supplied_session_token(request))
    is_api = request.url.path.startswith("/api/")

    if request.method not in {"GET", "HEAD", "OPTIONS"} and is_api:
        origin = request.headers.get("origin")
        if origin and not SOURCE_FILTERS_DISABLED:
            parsed_origin = urlsplit(origin)
            if parsed_origin.netloc.lower() != host.lower() or parsed_origin.scheme not in {"http", "https"}:
                return JSONResponse(status_code=403, content={"detail": "Origine non autorisée."})

        if session is None:
            return JSONResponse(status_code=403, content={"detail": "Jeton de session invalide."})

        content_length = request.headers.get("content-length")
        try:
            if content_length and int(content_length) > MAX_REQUEST_BYTES:
                return JSONResponse(status_code=413, content={"detail": "Corps de requête trop volumineux."})
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Content-Length invalide."})

        content_type = (request.headers.get("content-type") or "").lower()
        if content_type.startswith("multipart/form-data"):
            # Évite await request.body() sur les uploads multipart (jusqu'à 512 Mo en double en RAM) :
            # la taille est contrôlée en amont par Content-Length et en streaming par _read_upload.
            received_bytes = 0
            original_receive = request._receive

            async def limited_receive():
                nonlocal received_bytes
                message = await original_receive()
                chunk = message.get("body") or b""
                received_bytes += len(chunk)
                if received_bytes > MAX_REQUEST_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Corps de requête trop volumineux.",
                    )
                return message

            request._receive = limited_receive
        elif not content_length:
            body = await request.body()
            if len(body) > MAX_REQUEST_BYTES:
                return JSONResponse(status_code=413, content={"detail": "Corps de requête trop volumineux."})

    created = False
    if session is None and _may_create_session(request):
        try:
            session = sessions.create(
                _client_key(request),
                is_admin=_is_local_request(request),
                busy_session_ids=job_queue.busy_session_ids(),
            )
        except SessionLimitError as exc:
            return JSONResponse(status_code=429, content={"detail": str(exc)})
        created = True
    if session is None and is_api:
        return JSONResponse(status_code=403, content={"detail": "Jeton de session invalide."})
    request.state.session = session

    try:
        response = await call_next(request)
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    if session is not None and (
        created or request.cookies.get(SESSION_COOKIE) != session.token
    ):
        response.set_cookie(
            SESSION_COOKIE,
            session.token,
            httponly=True,
            samesite="lax",
            secure=_request_is_https(request),
            path="/",
        )
    return response


def _session(request: Request) -> Session:
    session = getattr(request.state, "session", None)
    if session is None:
        raise HTTPException(status_code=403, detail="Jeton de session invalide.")
    return session


def _require_admin(request: Request) -> Session:
    session = _session(request)
    if not session.is_admin:
        raise HTTPException(
            status_code=403,
            detail="Action réservée à l'administrateur de Lampyre.",
        )
    return session


def _decode_image_data(data_url: str, label: str) -> Image.Image:
    try:
        encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
        raw = base64.b64decode(encoded, validate=True)
        return _decode_image_bytes(raw, label)
    except (binascii.Error, UnidentifiedImageError, OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(f"{label} trop grande"):
            raise
        raise ValueError(f"{label} invalide ou illisible.") from exc


def _decode_image_bytes(raw: bytes, label: str) -> Image.Image:
    if len(raw) > MAX_REQUEST_BYTES:
        raise ValueError(f"{label} trop volumineuse.")
    stream = io.BytesIO(raw)
    try:
        opened = Image.open(stream)
        width, height = opened.size
        if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
            opened.close()
            raise ValueError(
                f"{label} trop grande ({width}×{height} ; maximum {MAX_IMAGE_PIXELS} pixels)."
            )
        opened.load()
        return opened
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(f"{label} trop grande"):
            raise
        raise ValueError(f"{label} invalide ou illisible.") from exc
    finally:
        stream.close()


async def _read_upload(upload: UploadFile, label: str) -> Image.Image:
    data = await upload.read(MAX_REQUEST_BYTES + 1)
    if upload.size and upload.size > MAX_REQUEST_BYTES:
        raise HTTPException(status_code=413, detail=f"{label} trop volumineuse.")
    if len(data) > MAX_REQUEST_BYTES:
        raise HTTPException(status_code=413, detail=f"{label} trop volumineuse.")
    try:
        return _decode_image_bytes(data, label)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _parse_form_json(value: str | None) -> dict | None:
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Réglages JSON invalides.") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="Les réglages doivent être un objet JSON.")
    return parsed


def _resolution_policy_http_error(exc: ResolutionPolicyRequiredError) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={
            "code": "RESOLUTION_POLICY_REQUIRED",
            "message": "Choisissez une politique de résolution pour cette image.",
            **exc.estimate,
        },
    )


def _ensure_model_ready():
    status = _status_snapshot()
    if status["state"] != "ready" and engine.pipe is None:
        raise HTTPException(status_code=503, detail="Le modèle n'est pas encore prêt.")


def _prompt_assistant_ready(status: dict) -> bool:
    return (
        status["state"] == "ready"
        or engine.pipe is not None
        or engine.is_prompt_encoder_ready()
    )


def _ensure_prompt_assistant_ready():
    # Qwen3-VL est chargé avant FIBO : l'assistant n'attend pas la fin du chargement.
    if not _prompt_assistant_ready(_status_snapshot()):
        raise HTTPException(status_code=503, detail="Le modèle n'est pas encore prêt.")


def _request_settings(session: Session, settings: dict | None) -> dict | None:
    """Les réglages de placement mémoire restent ceux choisis par l'administrateur."""
    if settings is None or session.is_admin:
        return settings
    return {key: value for key, value in settings.items() if key not in PLACEMENT_SETTINGS}


def _validate_progress_id(progress_id: str) -> str:
    progress_id = (progress_id or "").strip()
    if progress_id and (
        len(progress_id) > 64 or not re.fullmatch(r"[A-Za-z0-9_.-]+", progress_id)
    ):
        raise HTTPException(status_code=400, detail="Identifiant de progression invalide.")
    return progress_id


def _submit_job(
    request: Request,
    kind: str,
    label: str,
    func,
    progress_id: str = "",
) -> Job:
    session = _session(request)
    async_mode = request.headers.get(ASYNC_HEADER) == "1"
    if progress_id:
        _begin_tile_progress(progress_id, session.id)
        with _tile_progress_lock:
            _progress_states[progress_id].track_owner = async_mode
    try:
        return job_queue.submit(
            session.id,
            kind,
            label,
            func,
            async_mode=async_mode,
            progress_id=progress_id,
        )
    except SessionBusyError as exc:
        if progress_id:
            _end_tile_progress(progress_id)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except QueueFullError as exc:
        if progress_id:
            _end_tile_progress(progress_id)
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _job_outcome(job: Job):
    job_queue.mark_delivered(job)
    if job.status == "done":
        return job.result
    raise HTTPException(status_code=job.error_status or 500, detail=job.error_detail)


def _accepted(job: Job) -> JSONResponse:
    return JSONResponse(status_code=202, content=job_queue.public(job))


def _respond_with_job(job: Job):
    """Mode asynchrone : 202 + suivi. Sinon (scripts, tests) : attente du résultat."""
    if job.async_mode:
        return _accepted(job)
    job.done.wait()
    return _job_outcome(job)


async def _respond_with_job_async(job: Job):
    if job.async_mode:
        return _accepted(job)
    await run_in_threadpool(job.done.wait)
    return _job_outcome(job)


@app.get("/")
def serve_index():
    return FileResponse(
        FRONTEND_HTML,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/logo.png")
def serve_logo():
    return FileResponse(
        FRONTEND_LOGO,
        media_type="image/png",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/styles.css")
def serve_styles():
    return FileResponse(
        FRONTEND_CSS,
        media_type="text/css",
        headers={"Cache-Control": "no-store, must-revalidate"},
    )


@app.get("/lampyre_fin_traitement.wav")
def serve_completion_sound():
    return FileResponse(
        COMPLETION_SOUND,
        media_type="audio/wav",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/{script_name}")
def serve_script(script_name: str):
    script_path = FRONTEND_JS_FILES.get(script_name)
    if script_path is None:
        raise HTTPException(status_code=404, detail="Fichier introuvable.")
    return FileResponse(
        script_path,
        media_type="text/javascript",
        headers={"Cache-Control": "no-store, must-revalidate"},
    )


@app.get("/api/status")
def get_status(request: Request):
    session = _session(request)
    cfg = _get_cached_config()
    current_settings = normalize_settings(cfg.get("settings", dict(DEFAULT_SETTINGS)))
    telemetry = engine.get_vram_and_model_info(settings=current_settings)
    snapshot = _status_snapshot()
    own_job = job_queue.active_for_session(session.id)
    if session.is_admin:
        recent_logs = _recent_logs()
    elif own_job is not None and own_job.status == "running":
        recent_logs = _recent_logs(own_job.log_start_seq)
    else:
        recent_logs = []
    return JSONResponse(
        content={
            **snapshot,
            "prompt_ready": _prompt_assistant_ready(snapshot),
            "processing": own_job is not None,
            "gpu_busy": bool(snapshot["processing"]),
            "queue": job_queue.summary(),
            "active_job": job_queue.public(own_job) if own_job is not None else None,
            "is_admin": session.is_admin,
            "admin_login_available": bool(ADMIN_CODE) and not session.is_admin,
            "web_service": SOURCE_FILTERS_DISABLED,
            "in_docker": IN_DOCKER,
            "computer_name": socket.gethostname() if SOURCE_FILTERS_DISABLED else None,
            "app_version": updater.current_version(),
            "settings": current_settings,
            "telemetry": telemetry,
            "logs": recent_logs,
            "update": updater.status() if session.is_admin else None,
            "session_token": session.token,
            "capabilities": {
                "multipart_images": True,
                "edit_modes": ["standard", "tiles", "global_then_hr_tiles"],
                "auto_global_hr": True,
                "tile_progress": True,
                "upscale": True,
                "upscale_factors": [2, 4],
                "prompt_enhancement": True,
                "job_queue": True,
            },
            "image_transport": "multipart",
        },
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/api/edit/progress")
def get_edit_progress(request: Request, progress_id: str, after: int = 0):
    session = _session(request)
    return JSONResponse(
        content=_tile_progress_snapshot(progress_id, max(0, after), session.id),
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.post("/api/edit/mask-approval")
def approve_vhr_mask(request: Request, req: VhrMaskApprovalRequest):
    session = _session(request)
    progress_id = req.progress_id.strip()
    with _tile_progress_lock:
        state = _progress_states.get(progress_id)
    if state is None or state.session_id != session.id or not state.mask_pending:
        raise HTTPException(status_code=409, detail="Aucun choix de masque VHR en attente.")
    if req.proposal_index < 0:
        raise HTTPException(status_code=400, detail="Indice de proposition invalide.")
    state.mask_selected = req.proposal_index
    state.mask_event.set()
    return {"ok": True, "proposal_index": req.proposal_index}


def _owned_job(request: Request, job_id: str) -> Job:
    session = _session(request)
    job = job_queue.get(job_id)
    if job is None or job.session_id != session.id:
        raise HTTPException(status_code=404, detail="Traitement introuvable ou expiré.")
    return job


@app.get("/api/jobs/{job_id}")
def get_job(request: Request, job_id: str):
    job = _owned_job(request, job_id)
    payload = job_queue.public(job, include_result=True)
    if not job.active:
        job_queue.mark_delivered(job)
    return JSONResponse(
        content=payload,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str):
    job = _owned_job(request, job_id)
    return {"ok": job_queue.cancel(job), "status": job.status}


class AdminLoginRequest(BaseModel):
    code: str


@app.post("/api/admin/login")
def admin_login(request: Request, req: AdminLoginRequest):
    session = _session(request)
    if session.is_admin:
        return {"ok": True, "is_admin": True}
    if not ADMIN_CODE:
        raise HTTPException(
            status_code=403,
            detail="Accès administrateur distant désactivé (aucun code défini).",
        )
    try:
        granted = sessions.try_admin_login(session, req.code.strip(), ADMIN_CODE)
    except SessionLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    if not granted:
        raise HTTPException(status_code=403, detail="Code administrateur incorrect.")
    push_log("[ADMIN] Accès administrateur accordé à une session distante.")
    return {"ok": True, "is_admin": True}


@app.get("/api/update/check")
def check_for_update(request: Request):
    _require_admin(request)
    return updater.check()


@app.post("/api/update/install")
def install_update(request: Request):
    _require_admin(request)
    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Une retouche ou une mise à jour est déjà en cours.",
        )

    def prepare_update():
        if engine.pipe is not None:
            engine.flush_vram("mise à jour Lampyre")

    def finish_update(_result: dict):
        _inference_lock.release()

    try:
        result = updater.start_download_and_apply(
            before_download=prepare_update,
            on_finished=finish_update,
        )
    except Exception:
        _inference_lock.release()
        raise
    if not result.get("started"):
        _inference_lock.release()
    return result


@app.post("/api/update/restart")
def restart_after_update(request: Request):
    _require_admin(request)
    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Une retouche est déjà en cours. Redémarrage reporté.",
        )
    try:
        return updater.restart()
    finally:
        _inference_lock.release()


@app.post("/api/settings")
def update_settings(request: Request, req: SettingsRequest):
    _require_admin(request)
    cfg = _get_cached_config()
    current = {
        **DEFAULT_SETTINGS,
        **normalize_settings(cfg.get("settings") or {}),
    }
    merged = {
        **DEFAULT_SETTINGS,
        **normalize_settings(cfg.get("settings") or {}),
        **normalize_settings(req.settings or {}),
    }
    changed_placement = {
        key for key in PLACEMENT_SETTINGS if current[key] != merged[key]
    }
    if changed_placement and not req.reload_model:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "MODEL_RELOAD_REQUIRED",
                "message": "Ces réglages modifient le placement mémoire. Rechargez le modèle.",
                "changed": sorted(changed_placement),
            },
        )
    reload_lock_acquired = False
    if req.reload_model and not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Une retouche est déjà en cours. Impossible de recharger le modèle maintenant.",
        )
    if req.reload_model:
        reload_lock_acquired = True

    cfg["settings"] = merged
    try:
        _save_cached_config(cfg)
    except Exception:
        if reload_lock_acquired:
            _inference_lock.release()
        raise
    push_log(f"[RÉGLAGES] Paramètres enregistrés : {merged}")

    if req.reload_model:
        try:
            threading.Thread(
                target=_init_worker,
                args=(cfg.get("hf_token", ""), True, True),
                daemon=True,
            ).start()
        except Exception:
            _inference_lock.release()
            raise

    return {
        "ok": True,
        "settings": merged,
        "telemetry": engine.get_vram_and_model_info(settings=merged),
    }


@app.post("/api/flush-vram")
def flush_vram_endpoint(request: Request):
    _require_admin(request)
    engine.flush_vram("action utilisateur")
    cfg = _get_cached_config()
    return {
        "ok": True,
        "telemetry": engine.get_vram_and_model_info(settings=cfg.get("settings")),
    }


@app.post("/api/open-hf-browser")
def open_hf_browser(request: Request):
    _require_admin(request)
    if not _is_local_request(request):
        return {"ok": True, "opened_on_server": False}
    push_log(f"[NAVIGATEUR] Ouverture de {HF_LOGIN_URL} et {HF_MODEL_URL}")
    webbrowser.open(HF_LOGIN_URL)
    webbrowser.open(HF_MODEL_URL)
    return {"ok": True}


@app.post("/api/auth")
def submit_auth(request: Request, req: AuthRequest):
    _require_admin(request)
    token = (req.hf_token or "").strip()
    if not token:
        raise HTTPException(status_code=400, detail="Veuillez coller votre jeton Hugging Face.")

    ok, auth_msg = engine.verify_token(token)
    push_log(f"[AUTH] {auth_msg}")
    if not ok:
        raise HTTPException(status_code=401, detail=auth_msg)

    cfg = _get_cached_config()
    cfg["hf_token"] = token
    _save_cached_config(cfg)
    push_log("[AUTH] Jeton enregistré localement. Démarrage du téléchargement...")
    threading.Thread(target=_init_worker, args=(token, False), daemon=True).start()
    return {"ok": True, "message": auth_msg}


@app.post("/api/edit")
def edit_image_endpoint(request: Request, req: EditRequest):
    status = _status_snapshot()
    if status["state"] != "ready" and engine.pipe is None:
        push_log("[API /edit] Requête rejetée : modèle pas encore prêt.")
        raise HTTPException(status_code=503, detail="Le modèle n'est pas encore prêt.")

    session = _session(request)
    push_log("[API /edit] Réception d'une demande de retouche...")
    try:
        image = _decode_image_data(req.image_b64, "Image")
        mask = _decode_image_data(req.mask_b64, "Masque")
    except ValueError as val_exc:
        push_log(f"[API /edit AVERTISSEMENT] {val_exc}")
        raise HTTPException(status_code=400, detail=str(val_exc)) from val_exc
    req.settings = _request_settings(session, req.settings)
    req.progress_id = _validate_progress_id(req.progress_id)
    job = _submit_job(
        request,
        "edit",
        "API /edit",
        lambda _job: _edit_decoded_images(image, mask, req),
        progress_id=req.progress_id,
    )
    return _respond_with_job(job)


def _edit_decoded_images(
    image: Image.Image,
    mask: Image.Image,
    req: EditRequest,
) -> dict:
    """Exécuté par la file GPU : le verrou d'inférence est déjà détenu."""
    cfg = _get_cached_config()
    merged_settings = {
        **DEFAULT_SETTINGS,
        **normalize_settings(cfg.get("settings") or {}),
        **normalize_settings(req.settings or {}),
    }
    progress_id = (req.progress_id or "").strip()
    try:
        if progress_id:
            engine.set_tile_progress_callback(
                lambda event: _publish_tile_progress(progress_id, event)
            )
            engine.set_vhr_mask_selection_callback(
                lambda proposals: _await_vhr_mask_selection(progress_id, proposals)
            )
        output_img = engine.edit_image(
            image=image,
            mask=mask,
            prompt=req.prompt,
            steps=req.steps,
            seed=req.seed,
            reference_count=req.reference_count,
            settings=merged_settings,
            resolution_policy=req.resolution_policy,
        )
        _set_status(state="ready")
    finally:
        engine.set_tile_progress_callback(None)
        engine.set_vhr_mask_selection_callback(None)
    buffer = io.BytesIO()
    png_metadata = {
        key: output_img.info[key]
        for key in ("icc_profile", "exif", "dpi")
        if key in output_img.info
    }
    output_img.save(buffer, format="PNG", compress_level=1, **png_metadata)
    result_b64 = (
        "data:image/png;base64,"
        + base64.b64encode(buffer.getvalue()).decode("utf-8")
    )
    vhr_global_b64 = ""
    vhr_global_image = getattr(engine, "last_vhr_global_image", None)
    # L'image globale VHR appartient à ce rendu : elle ne doit pas réapparaître
    # dans la réponse d'un autre utilisateur.
    engine.last_vhr_global_image = None
    vhr_global_size = None
    if vhr_global_image is not None:
        vhr_global_size = [vhr_global_image.width, vhr_global_image.height]
        vhr_buffer = io.BytesIO()
        vhr_global_image.save(
            vhr_buffer,
            format="PNG",
            compress_level=1,
            **png_metadata,
        )
        vhr_global_b64 = (
            "data:image/png;base64,"
            + base64.b64encode(vhr_buffer.getvalue()).decode("utf-8")
        )
    push_log("[API /edit] Réponse renvoyée au navigateur.")
    response = {
        "result_b64": result_b64,
        "telemetry": engine.get_vram_and_model_info(
            settings=merged_settings
        ),
    }
    if vhr_global_b64:
        response["vhr_global_b64"] = vhr_global_b64
    if vhr_global_size:
        response["vhr_global_size"] = vhr_global_size
    return response


@app.post("/api/edit-multipart")
async def edit_image_multipart_endpoint(
    request: Request,
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
    prompt: str = Form(""),
    steps: str = Form(""),
    seed: str = Form(""),
    reference_count: str = Form("1"),
    resolution_policy: str = Form("auto"),
    settings: str = Form(""),
    progress_id: str = Form(""),
):
    _ensure_model_ready()
    session = _session(request)
    decoded_image = await _read_upload(image, "Image")
    decoded_mask = await _read_upload(mask, "Masque")
    try:
        edit_request = EditRequest(
            image_b64="",
            mask_b64="",
            prompt=prompt,
            steps=int(steps) if steps else None,
            seed=int(seed) if seed else None,
            reference_count=int(reference_count or "1"),
            settings=_request_settings(session, _parse_form_json(settings)),
            resolution_policy=resolution_policy,
            progress_id=_validate_progress_id(progress_id),
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # Résolution dynamique : permet aux tests de remplacer _edit_decoded_images.
    job = _submit_job(
        request,
        "edit",
        "API /edit-multipart",
        lambda _job: _edit_decoded_images(decoded_image, decoded_mask, edit_request),
        progress_id=edit_request.progress_id,
    )
    return await _respond_with_job_async(job)


@app.post("/api/edit/estimate-resolution")
def estimate_edit_resolution(req: ResolutionEstimateRequest):
    try:
        image = _decode_image_data(req.image_b64, "Image")
        mask = _decode_image_data(req.mask_b64, "Masque")
        merged_settings = {
            **DEFAULT_SETTINGS,
            **normalize_settings(_get_cached_config().get("settings") or {}),
            **normalize_settings(req.settings or {}),
        }
        return engine.estimate_processing_resolution(
            image=image,
            mask=mask,
            settings=merged_settings,
        )
    except HTTPException:
        raise
    except ValueError as val_exc:
        raise HTTPException(status_code=400, detail=str(val_exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=_report_failure("API /edit/estimate-resolution", exc),
        )


@app.post("/api/edit/estimate-resolution-metadata")
def estimate_edit_resolution_metadata(req: ResolutionMetadataRequest):
    try:
        merged_settings = {
            **DEFAULT_SETTINGS,
            **normalize_settings(_get_cached_config().get("settings") or {}),
            **normalize_settings(req.settings or {}),
        }
        if req.width <= 0 or req.height <= 0:
            raise ValueError("Dimensions d'image invalides.")
        if req.width * req.height > MAX_IMAGE_PIXELS:
            raise ValueError(
                f"Image trop grande ({req.width}×{req.height} ; "
                f"maximum {MAX_IMAGE_PIXELS} pixels)."
            )
        estimate = build_resolution_estimate(
            req.width,
            req.height,
            merged_settings,
        )
        return {
            **estimate,
            "original_size": [req.width, req.height],
            "output_size": estimate["resize_proposal"]
            if estimate["resolution_policy"] == "resize"
            else [req.width, req.height],
            "regions": [],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/edit/estimate-resolution-multipart")
async def estimate_edit_resolution_multipart_endpoint(
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
    settings: str = Form(""),
):
    decoded_image = await _read_upload(image, "Image")
    decoded_mask = await _read_upload(mask, "Masque")
    merged_settings = {
        **DEFAULT_SETTINGS,
        **normalize_settings(_get_cached_config().get("settings") or {}),
        **normalize_settings(_parse_form_json(settings) or {}),
    }
    try:
        return await run_in_threadpool(
            engine.estimate_processing_resolution,
            decoded_image,
            decoded_mask,
            merged_settings,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=_report_failure("API /edit/estimate-resolution-multipart", exc),
        )


@app.post("/api/edit/cancel")
def cancel_edit_endpoint(request: Request):
    session = _session(request)
    job = job_queue.active_for_session(session.id)
    if job is None:
        return {"ok": False, "message": "Aucune retouche en cours."}
    was_running = job.status == "running"
    job_queue.cancel(job)
    if not was_running:
        push_log(f"[{job.label}] Traitement retiré de la file d'attente.")
    return {"ok": True}


def _upscale_decoded_image(
    image: Image.Image,
    scale_factor: int,
    settings: dict | None = None,
) -> dict:
    cfg = _get_cached_config()
    merged_settings = {
        **DEFAULT_SETTINGS,
        **normalize_settings(cfg.get("settings") or {}),
        **normalize_settings(settings or {}),
    }
    output_img = engine.upscale_image(
        image=image,
        scale_factor=scale_factor,
        settings=merged_settings,
        defer_model_restore=True,
    )
    _set_status(state="ready")
    buffer = io.BytesIO()
    png_metadata = {
        key: output_img.info[key]
        for key in ("icc_profile", "exif", "dpi")
        if key in output_img.info
    }
    output_img.save(buffer, format="PNG", compress_level=1, **png_metadata)
    result_b64 = (
        "data:image/png;base64,"
        + base64.b64encode(buffer.getvalue()).decode("utf-8")
    )
    push_log("[API /upscale] Réponse renvoyée au navigateur.")
    response = {
        "result_b64": result_b64,
        "width": output_img.size[0],
        "height": output_img.size[1],
        "scale_factor": int(scale_factor),
        "telemetry": engine.get_vram_and_model_info(settings=merged_settings),
    }
    if engine.pipe is None:
        push_log(
            "[SR VRAM] FIBO reste déchargé après l'agrandissement ; "
            "rechargement différé jusqu'à la prochaine retouche."
        )
    return response


@app.post("/api/upscale")
def upscale_image_endpoint(request: Request, req: UpscaleRequest):
    session = _session(request)
    push_log(f"[API /upscale] Demande d'agrandissement ×{req.scale_factor}...")
    try:
        image = _decode_image_data(req.image_b64, "Image")
    except ValueError as val_exc:
        push_log(f"[API /upscale AVERTISSEMENT] {val_exc}")
        raise HTTPException(status_code=400, detail=str(val_exc)) from val_exc
    settings = _request_settings(session, req.settings)
    job = _submit_job(
        request,
        "upscale",
        "API /upscale",
        lambda _job: _upscale_decoded_image(image, req.scale_factor, settings),
    )
    return _respond_with_job(job)


@app.post("/api/upscale-multipart")
async def upscale_image_multipart_endpoint(
    request: Request,
    image: UploadFile = File(...),
    scale_factor: str = Form("2"),
    settings: str = Form(""),
):
    session = _session(request)
    decoded_image = await _read_upload(image, "Image")
    try:
        parsed_factor = int(scale_factor)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Coefficient d'agrandissement invalide (attendu : 2 ou 4).",
        ) from exc
    parsed_settings = _request_settings(session, _parse_form_json(settings))
    push_log(f"[API /upscale-multipart] Demande d'agrandissement ×{parsed_factor}...")
    job = _submit_job(
        request,
        "upscale",
        "API /upscale-multipart",
        lambda _job: _upscale_decoded_image(decoded_image, parsed_factor, parsed_settings),
    )
    return await _respond_with_job_async(job)


def _describe_region_job(image: Image.Image, mask: Image.Image | None, language: str) -> dict:
    cfg = _get_cached_config()
    info = engine.describe_masked_region(
        image=image,
        mask=mask,
        language=language,
        settings=cfg.get("settings"),
    )
    # FIBO peut encore se charger : seul Qwen3-VL a servi.
    if engine.pipe is not None:
        _set_status(state="ready")
    return {
        **info,
        "telemetry": engine.get_vram_and_model_info(settings=cfg.get("settings")),
    }


@app.post("/api/describe-region")
def describe_region_endpoint(request: Request, req: DescribeRequest):
    _ensure_prompt_assistant_ready()
    push_log("[API /describe-region] Extraction du prompt de la zone sélectionnée...")
    try:
        image = _decode_image_data(req.image_b64, "Image")
        mask = None
        if req.mask_b64 and req.mask_b64.strip():
            mask = _decode_image_data(req.mask_b64, "Masque")
    except ValueError as val_exc:
        push_log(f"[API /describe-region AVERTISSEMENT] {val_exc}")
        raise HTTPException(status_code=400, detail=str(val_exc)) from val_exc
    job = _submit_job(
        request,
        "describe",
        "API /describe-region",
        lambda _job: _describe_region_job(image, mask, req.language),
    )
    return _respond_with_job(job)


@app.post("/api/describe-region-multipart")
async def describe_region_multipart_endpoint(
    request: Request,
    image: UploadFile = File(...),
    language: str = Form("fr"),
):
    _ensure_prompt_assistant_ready()
    decoded_image = await _read_upload(image, "Image")
    job = _submit_job(
        request,
        "describe",
        "API /describe-region-multipart",
        lambda _job: _describe_region_job(decoded_image, None, language),
    )
    return await _respond_with_job_async(job)


def _validate_enhancement(prompt: str, mode: str, has_image: bool):
    if not prompt.strip():
        raise HTTPException(status_code=400, detail="Veuillez saisir un prompt à améliorer.")
    if mode.strip().lower() not in ("detailed", "json"):
        raise HTTPException(
            status_code=400,
            detail="Le mode d'amélioration doit être 'detailed' ou 'json'.",
        )
    if mode.strip().lower() == "json" and not has_image:
        raise HTTPException(
            status_code=400,
            detail="Une image est requise pour transformer le prompt en JSON.",
        )


def _enhance_prompt_job(
    prompt: str,
    mode: str,
    language: str,
    image: Image.Image | None,
    mask: Image.Image | None,
) -> dict:
    cfg = _get_cached_config()
    info = engine.enhance_prompt(
        prompt=prompt,
        mode=mode,
        language=language,
        image=image,
        mask=mask,
        settings=cfg.get("settings"),
    )
    # FIBO peut encore se charger : seul Qwen3-VL a servi.
    if engine.pipe is not None:
        _set_status(state="ready")
    return {
        **info,
        "telemetry": engine.get_vram_and_model_info(settings=cfg.get("settings")),
    }


@app.post("/api/enhance-prompt")
def enhance_prompt_endpoint(request: Request, req: EnhancePromptRequest):
    _ensure_prompt_assistant_ready()
    _validate_enhancement(req.prompt, req.mode, bool(req.image_b64.strip()))
    try:
        image = (
            _decode_image_data(req.image_b64, "Image")
            if req.image_b64.strip()
            else None
        )
        mask = (
            _decode_image_data(req.mask_b64, "Masque")
            if req.mask_b64.strip()
            else None
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    job = _submit_job(
        request,
        "enhance",
        "API /enhance-prompt",
        lambda _job: _enhance_prompt_job(req.prompt, req.mode, req.language, image, mask),
    )
    return _respond_with_job(job)


@app.post("/api/enhance-prompt-multipart")
async def enhance_prompt_multipart_endpoint(
    request: Request,
    prompt: str = Form(...),
    mode: str = Form("detailed"),
    language: str = Form("fr"),
    image: UploadFile | None = File(None),
    mask: UploadFile | None = File(None),
):
    _ensure_prompt_assistant_ready()
    _validate_enhancement(prompt, mode, image is not None)
    decoded_image = await _read_upload(image, "Image") if image is not None else None
    decoded_mask = await _read_upload(mask, "Masque") if mask is not None else None
    job = _submit_job(
        request,
        "enhance",
        "API /enhance-prompt-multipart",
        lambda _job: _enhance_prompt_job(
            prompt, mode, language, decoded_image, decoded_mask
        ),
    )
    return await _respond_with_job_async(job)

