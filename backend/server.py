import io
import json
import logging
import os
import time
import base64
import binascii
import copy
import re
import secrets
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
from backend.low_vram.exceptions import ResolutionPolicyRequiredError
from backend.low_vram.resolution import build_resolution_estimate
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

log_buffer = deque(maxlen=300)
logger = logging.getLogger("LampyreServer")
_log_lock = threading.Lock()
MAX_REQUEST_BYTES = int(os.environ.get("LAMPYRE_MAX_REQUEST_BYTES", 512 * 1024 * 1024))
MAX_IMAGE_PIXELS = int(os.environ.get("LAMPYRE_MAX_IMAGE_PIXELS", 64_000_000))
SESSION_TOKEN = secrets.token_urlsafe(32)
SESSION_COOKIE = "lampyre_session"
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def push_log(msg: str):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    with _log_lock:
        log_buffer.append(line)
    print(line, flush=True)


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
_tile_progress_state = {
    "progress_id": "",
    "sequence": 0,
    "events": [],
}
_vhr_mask_selection_state = {
    "progress_id": "",
    "event": threading.Event(),
    "selected": None,
}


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


def _begin_tile_progress(progress_id: str):
    with _tile_progress_lock:
        _tile_progress_state["progress_id"] = progress_id
        _tile_progress_state["sequence"] = 0
        _tile_progress_state["events"] = []
        _vhr_mask_selection_state["progress_id"] = progress_id
        _vhr_mask_selection_state["selected"] = None
        _vhr_mask_selection_state["event"].clear()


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
        if _tile_progress_state["progress_id"] != progress_id:
            return
        sequence = int(_tile_progress_state["sequence"]) + 1
        serialized["sequence"] = sequence
        _tile_progress_state["sequence"] = sequence
        _tile_progress_state["events"].append(serialized)


def _tile_progress_snapshot(progress_id: str, after: int) -> dict:
    with _tile_progress_lock:
        if _tile_progress_state["progress_id"] != progress_id:
            return {
                "progress_id": progress_id,
                "matching": False,
                "processing": bool(_status_snapshot()["processing"]),
                "next_sequence": 0,
                "events": [],
            }
        _tile_progress_state["events"] = [
            event
            for event in _tile_progress_state["events"]
            if int(event["sequence"]) > after
        ]
        events = [
            dict(event)
            for event in _tile_progress_state["events"]
            if int(event["sequence"]) > after
        ]
        return {
            "progress_id": progress_id,
            "matching": True,
            "processing": bool(_status_snapshot()["processing"]),
            "next_sequence": int(_tile_progress_state["sequence"]),
            "events": events,
        }


def _await_vhr_mask_selection(progress_id: str, proposals: list[dict]) -> int:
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
    while True:
        engine._check_cancelled()
        if _vhr_mask_selection_state["event"].wait(0.25):
            selected = _vhr_mask_selection_state["selected"]
            if isinstance(selected, int) and 0 <= selected < len(proposals):
                return selected
            _vhr_mask_selection_state["selected"] = None
            _vhr_mask_selection_state["event"].clear()


def _status_snapshot() -> dict:
    with _status_lock:
        return dict(status_state)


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
    try:
        _run_init_worker(explicit_token, force_reload)
    finally:
        _inference_lock.release()


def _run_init_worker(explicit_token: str = "", force_reload: bool = False):
    with _worker_lock:
        cfg = _get_cached_config()
        current_settings = normalize_settings(cfg.get("settings", dict(DEFAULT_SETTINGS)))
        _set_status(state="loading")

        if force_reload and engine.pipe is not None:
            engine.unload_model()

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
                return

            ok, auth_msg = engine.verify_token(resolved)
            push_log(f"[AUTH] {auth_msg}")
            if not ok:
                _set_status(state="needs_auth", message=auth_msg)
                return

        try:
            engine.load_model(
                hf_token=explicit_token,
                progress_callback=_update_status,
                settings=current_settings,
            )
            _set_status(
                state="ready",
                gpu=engine.gpu_name,
                cuda_available=engine.device == "cuda",
                message=f"Prêt — {engine.gpu_name}",
            )
            push_log(f"[INIT OK] Application prête sur {engine.gpu_name}.")
        except Exception as exc:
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


@app.middleware("http")
async def local_security(request: Request, call_next):
    host = request.headers.get("host", "")
    if not _is_loopback_host(host):
        return JSONResponse(status_code=403, content={"detail": "Hôte non autorisé."})

    if request.method not in {"GET", "HEAD", "OPTIONS"} and request.url.path.startswith("/api/"):
        origin = request.headers.get("origin")
        if origin:
            parsed_origin = urlsplit(origin)
            if parsed_origin.netloc.lower() != host.lower() or parsed_origin.scheme not in {"http", "https"}:
                return JSONResponse(status_code=403, content={"detail": "Origine non autorisée."})

        supplied_token = (
            request.headers.get("x-lampyre-session-token")
            or request.headers.get("x-lampyre-session")
            or request.cookies.get(SESSION_COOKIE)
        )
        if not supplied_token or not secrets.compare_digest(supplied_token, SESSION_TOKEN):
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

    try:
        response = await call_next(request)
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    if not request.cookies.get(SESSION_COOKIE):
        response.set_cookie(
            SESSION_COOKIE,
            SESSION_TOKEN,
            httponly=True,
            samesite="strict",
            secure=False,
            path="/",
        )
    return response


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
def get_status():
    cfg = _get_cached_config()
    current_settings = normalize_settings(cfg.get("settings", dict(DEFAULT_SETTINGS)))
    telemetry = engine.get_vram_and_model_info(settings=current_settings)
    with _log_lock:
        recent_logs = list(log_buffer)
    return JSONResponse(
        content={
            **_status_snapshot(),
            "settings": current_settings,
            "telemetry": telemetry,
            "logs": recent_logs,
            "update": updater.status(),
            "session_token": SESSION_TOKEN,
            "capabilities": {
                "multipart_images": True,
                "edit_modes": ["standard", "tiles", "global_then_hr_tiles"],
                "auto_global_hr": True,
                "tile_progress": True,
                "upscale": True,
                "upscale_factors": [2, 4],
                "prompt_enhancement": True,
            },
            "image_transport": "multipart",
        },
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/api/edit/progress")
def get_edit_progress(progress_id: str, after: int = 0):
    return JSONResponse(
        content=_tile_progress_snapshot(progress_id, max(0, after)),
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.post("/api/edit/mask-approval")
def approve_vhr_mask(req: VhrMaskApprovalRequest):
    progress_id = req.progress_id.strip()
    if (
        _vhr_mask_selection_state["progress_id"] != progress_id
        or not _status_snapshot()["processing"]
    ):
        raise HTTPException(status_code=409, detail="Aucun choix de masque VHR en attente.")
    if req.proposal_index < 0:
        raise HTTPException(status_code=400, detail="Indice de proposition invalide.")
    _vhr_mask_selection_state["selected"] = req.proposal_index
    _vhr_mask_selection_state["event"].set()
    return {"ok": True, "proposal_index": req.proposal_index}


@app.get("/api/update/check")
def check_for_update():
    return updater.check()


@app.post("/api/update/install")
def install_update():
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
def restart_after_update():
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
def update_settings(req: SettingsRequest):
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
def flush_vram_endpoint():
    engine.flush_vram("action utilisateur")
    cfg = _get_cached_config()
    return {
        "ok": True,
        "telemetry": engine.get_vram_and_model_info(settings=cfg.get("settings")),
    }


@app.post("/api/open-hf-browser")
def open_hf_browser():
    push_log(f"[NAVIGATEUR] Ouverture de {HF_LOGIN_URL} et {HF_MODEL_URL}")
    webbrowser.open(HF_LOGIN_URL)
    webbrowser.open(HF_MODEL_URL)
    return {"ok": True}


@app.post("/api/auth")
def submit_auth(req: AuthRequest):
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
def edit_image_endpoint(req: EditRequest):
    status = _status_snapshot()
    if status["state"] != "ready" and engine.pipe is None:
        push_log("[API /edit] Requête rejetée : modèle pas encore prêt.")
        raise HTTPException(status_code=503, detail="Le modèle n'est pas encore prêt.")

    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Une retouche est déjà en cours. Veuillez patienter.",
        )
    _set_status(processing=True)
    try:
        push_log("[API /edit] Réception d'une demande de retouche...")
        image = _decode_image_data(req.image_b64, "Image")
        mask = _decode_image_data(req.mask_b64, "Masque")
        return _edit_decoded_images(
            image, mask, req, inference_lock_acquired=True
        )
    except HTTPException:
        raise
    except ResolutionPolicyRequiredError as resolution_exc:
        raise _resolution_policy_http_error(resolution_exc) from resolution_exc
    except InterruptedError as cancel_exc:
        push_log(f"[API /edit ANNULATION] {cancel_exc}")
        raise HTTPException(status_code=409, detail=str(cancel_exc))
    except ValueError as val_exc:
        err_text = str(val_exc)
        push_log(f"[API /edit AVERTISSEMENT] {err_text}")
        raise HTTPException(status_code=400, detail=err_text)
    except Exception as exc:
        err_text = _report_failure("API /edit", exc)
        raise HTTPException(status_code=500, detail=err_text)
    finally:
        _set_status(processing=False)
        _inference_lock.release()


def _edit_decoded_images(
    image: Image.Image,
    mask: Image.Image,
    req: EditRequest,
    inference_lock_acquired: bool = False,
) -> dict:
    cfg = _get_cached_config()
    merged_settings = {
        **DEFAULT_SETTINGS,
        **normalize_settings(cfg.get("settings") or {}),
        **normalize_settings(req.settings or {}),
    }
    if not inference_lock_acquired and not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Une retouche est déjà en cours. Veuillez patienter.",
        )
    _set_status(processing=True)
    progress_id = (req.progress_id or "").strip()
    try:
        if progress_id:
            if len(progress_id) > 64 or not re.fullmatch(
                r"[A-Za-z0-9_.-]+", progress_id
            ):
                raise HTTPException(
                    status_code=400,
                    detail="Identifiant de progression invalide.",
                )
            _begin_tile_progress(progress_id)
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
        _set_status(processing=False)
        if not inference_lock_acquired:
            _inference_lock.release()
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
    status = _status_snapshot()
    if status["state"] != "ready" and engine.pipe is None:
        raise HTTPException(status_code=503, detail="Le modèle n'est pas encore prêt.")
    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Une retouche est déjà en cours. Veuillez patienter.",
        )
    _set_status(processing=True)
    try:
        decoded_image = await _read_upload(image, "Image")
        decoded_mask = await _read_upload(mask, "Masque")
        request = EditRequest(
            image_b64="",
            mask_b64="",
            prompt=prompt,
            steps=int(steps) if steps else None,
            seed=int(seed) if seed else None,
            reference_count=int(reference_count or "1"),
            settings=_parse_form_json(settings),
            resolution_policy=resolution_policy,
            progress_id=progress_id,
        )
        return await run_in_threadpool(
            _edit_decoded_images,
            decoded_image,
            decoded_mask,
            request,
            True,
        )
    except ResolutionPolicyRequiredError as exc:
        raise _resolution_policy_http_error(exc) from exc
    except HTTPException:
        raise
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except InterruptedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=_report_failure("API /edit-multipart", exc)
        ) from exc
    finally:
        _set_status(processing=False)
        _inference_lock.release()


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
def cancel_edit_endpoint():
    if not _status_snapshot()["processing"]:
        return {"ok": False, "message": "Aucune retouche en cours."}
    engine.request_cancel()
    push_log("[API /edit] Arrêt immédiat du rendu demandé.")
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
    fibo_was_loaded = engine.pipe is not None
    molmo_model_id = getattr(engine, "molmo_model_id", None)
    molmo_was_loaded = getattr(engine, "molmo_model", None) is not None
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
    restore_fibo = fibo_was_loaded and engine.pipe is None
    restore_molmo = (
        molmo_was_loaded
        and bool(molmo_model_id)
        and getattr(engine, "molmo_model", None) is None
    )
    if restore_fibo or restore_molmo:
        response["models_restoring"] = True
        response["_model_restoration"] = {
            "fibo": restore_fibo,
            "molmo_model_id": molmo_model_id if restore_molmo else None,
            "settings": merged_settings,
        }
    return response


def _restore_models_after_upscale(restoration: dict):
    try:
        with _worker_lock:
            _set_status(
                models_restoring=True,
                message="Image agrandie prête ; rechargement des modèles en arrière-plan...",
            )
            if restoration.get("fibo"):
                engine.emit_log(
                    "[SR VRAM] Restauration de FIBO 2.0 en arrière-plan après l'agrandissement..."
                )
                engine.load_model(
                    settings=restoration["settings"],
                    progress_callback=_update_status,
                )

            molmo_model_id = restoration.get("molmo_model_id")
            if molmo_model_id:
                molmo_choice = (
                    "molmo2-8b" if molmo_model_id.endswith("Molmo2-8B") else "molmo2-4b"
                )
                engine.emit_log(
                    f"[SR VRAM] Restauration de {molmo_model_id} en arrière-plan..."
                )
                engine._load_molmo_encoder(molmo_choice)

            _set_status(
                state="ready",
                models_restoring=False,
                message=f"Prêt — {engine.gpu_name}",
            )
            push_log("[SR VRAM] Modèles restaurés en arrière-plan.")
    except BaseException as exc:
        _report_failure("API /upscale RESTAURATION", exc)
        _set_status(
            state="error",
            models_restoring=False,
            message=f"Erreur de restauration des modèles : {exc}",
        )
    finally:
        _set_status(processing=False, models_restoring=False)
        _inference_lock.release()


def _start_model_restoration(restoration: dict | None) -> bool:
    if not restoration:
        return False
    try:
        _set_status(
            models_restoring=True,
            message="Image agrandie prête ; rechargement des modèles en arrière-plan...",
        )
        worker = threading.Thread(
            target=_restore_models_after_upscale,
            args=(restoration,),
            name="lampyre-upscale-restore",
            daemon=True,
        )
        worker.start()
        return True
    except Exception:
        _set_status(models_restoring=False)
        raise


@app.post("/api/upscale")
def upscale_image_endpoint(req: UpscaleRequest):
    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Un traitement GPU est déjà en cours. Veuillez patienter.",
        )
    _set_status(processing=True)
    release_inference_lock = True
    try:
        push_log(f"[API /upscale] Demande d'agrandissement ×{req.scale_factor}...")
        image = _decode_image_data(req.image_b64, "Image")
        response = _upscale_decoded_image(image, req.scale_factor, req.settings)
        restoration = response.pop("_model_restoration", None)
        if _start_model_restoration(restoration):
            release_inference_lock = False
        return response
    except HTTPException:
        raise
    except InterruptedError as cancel_exc:
        push_log(f"[API /upscale ANNULATION] {cancel_exc}")
        raise HTTPException(status_code=409, detail=str(cancel_exc))
    except ValueError as val_exc:
        err_text = str(val_exc)
        push_log(f"[API /upscale AVERTISSEMENT] {err_text}")
        raise HTTPException(status_code=400, detail=err_text)
    except Exception as exc:
        err_text = _report_failure("API /upscale", exc)
        raise HTTPException(status_code=500, detail=err_text)
    finally:
        _set_status(processing=False)
        if release_inference_lock:
            _inference_lock.release()


@app.post("/api/upscale-multipart")
async def upscale_image_multipart_endpoint(
    image: UploadFile = File(...),
    scale_factor: str = Form("2"),
    settings: str = Form(""),
):
    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Un traitement GPU est déjà en cours. Veuillez patienter.",
        )
    _set_status(processing=True)
    release_inference_lock = True
    try:
        decoded_image = await _read_upload(image, "Image")
        try:
            parsed_factor = int(scale_factor)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail="Coefficient d'agrandissement invalide (attendu : 2 ou 4).",
            ) from exc
        parsed_settings = _parse_form_json(settings)
        push_log(f"[API /upscale-multipart] Demande d'agrandissement ×{parsed_factor}...")
        response = await run_in_threadpool(
            _upscale_decoded_image,
            decoded_image,
            parsed_factor,
            parsed_settings,
        )
        restoration = response.pop("_model_restoration", None)
        if _start_model_restoration(restoration):
            release_inference_lock = False
        return response
    except HTTPException:
        raise
    except InterruptedError as cancel_exc:
        push_log(f"[API /upscale ANNULATION] {cancel_exc}")
        raise HTTPException(status_code=409, detail=str(cancel_exc))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        err_text = _report_failure("API /upscale-multipart", exc)
        raise HTTPException(status_code=500, detail=err_text)
    finally:
        _set_status(processing=False)
        if release_inference_lock:
            _inference_lock.release()


@app.post("/api/describe-region")
def describe_region_endpoint(req: DescribeRequest):
    status = _status_snapshot()
    if status["state"] != "ready" and engine.pipe is None:
        raise HTTPException(status_code=503, detail="Le modèle n'est pas encore prêt.")

    try:
        push_log("[API /describe-region] Extraction du prompt de la zone sélectionnée...")
        image = _decode_image_data(req.image_b64, "Image")

        mask = None
        if req.mask_b64 and req.mask_b64.strip():
            mask = _decode_image_data(req.mask_b64, "Masque")

        if not _inference_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Un traitement GPU est déjà en cours. Veuillez patienter.")

        _set_status(processing=True)
        try:
            cfg = _get_cached_config()
            info = engine.describe_masked_region(
                image=image,
                mask=mask,
                language=req.language,
                settings=cfg.get("settings"),
            )
            _set_status(state="ready")
        finally:
            _set_status(processing=False)
            _inference_lock.release()

        cfg = _get_cached_config()
        return {
            **info,
            "telemetry": engine.get_vram_and_model_info(settings=cfg.get("settings")),
        }
    except HTTPException:
        raise
    except ValueError as val_exc:
        err_text = str(val_exc)
        push_log(f"[API /describe-region AVERTISSEMENT] {err_text}")
        raise HTTPException(status_code=400, detail=err_text)
    except Exception as exc:
        err_text = _report_failure("API /describe-region", exc)
        raise HTTPException(status_code=500, detail=err_text)


@app.post("/api/describe-region-multipart")
async def describe_region_multipart_endpoint(
    image: UploadFile = File(...),
    language: str = Form("fr"),
):
    decoded_image = await _read_upload(image, "Image")
    request = DescribeRequest(
        image_b64="",
        mask_b64="",
        language=language,
    )
    status = _status_snapshot()
    if status["state"] != "ready" and engine.pipe is None:
        raise HTTPException(status_code=503, detail="Le modèle n'est pas encore prêt.")
    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Un traitement GPU est déjà en cours. Veuillez patienter.",
        )
    _set_status(processing=True)
    try:
        cfg = _get_cached_config()
        info = await run_in_threadpool(
            engine.describe_masked_region,
            decoded_image,
            None,
            request.language,
            48,
            cfg.get("settings"),
        )
        _set_status(state="ready")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=_report_failure("API /describe-region-multipart", exc),
        ) from exc
    finally:
        _set_status(processing=False)
        _inference_lock.release()
    cfg = _get_cached_config()
    return {
        **info,
        "telemetry": engine.get_vram_and_model_info(
            settings=cfg.get("settings")
        ),
    }


@app.post("/api/enhance-prompt")
def enhance_prompt_endpoint(req: EnhancePromptRequest):
    status = _status_snapshot()
    if status["state"] != "ready" and engine.pipe is None:
        raise HTTPException(status_code=503, detail="Le modèle n'est pas encore prêt.")
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Veuillez saisir un prompt à améliorer.")
    if req.mode.strip().lower() not in ("detailed", "json"):
        raise HTTPException(
            status_code=400,
            detail="Le mode d'amélioration doit être 'detailed' ou 'json'.",
        )
    if req.mode.strip().lower() == "json" and not req.image_b64.strip():
        raise HTTPException(
            status_code=400,
            detail="Une image est requise pour transformer le prompt en JSON.",
        )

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
        if not _inference_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=409,
                detail="Un traitement GPU est déjà en cours. Veuillez patienter.",
            )
        _set_status(processing=True)
        try:
            cfg = _get_cached_config()
            info = engine.enhance_prompt(
                prompt=req.prompt,
                mode=req.mode,
                language=req.language,
                image=image,
                mask=mask,
                settings=cfg.get("settings"),
            )
            _set_status(state="ready")
        finally:
            _set_status(processing=False)
            _inference_lock.release()
        cfg = _get_cached_config()
        return {
            **info,
            "telemetry": engine.get_vram_and_model_info(
                settings=cfg.get("settings")
            ),
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        err_text = _report_failure("API /enhance-prompt", exc)
        raise HTTPException(status_code=500, detail=err_text) from exc


@app.post("/api/enhance-prompt-multipart")
async def enhance_prompt_multipart_endpoint(
    prompt: str = Form(...),
    mode: str = Form("detailed"),
    language: str = Form("fr"),
    image: UploadFile | None = File(None),
    mask: UploadFile | None = File(None),
):
    request = EnhancePromptRequest(
        prompt=prompt,
        mode=mode,
        language=language,
    )
    status = _status_snapshot()
    if status["state"] != "ready" and engine.pipe is None:
        raise HTTPException(status_code=503, detail="Le modèle n'est pas encore prêt.")
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="Veuillez saisir un prompt à améliorer.")
    if request.mode.strip().lower() not in ("detailed", "json"):
        raise HTTPException(
            status_code=400,
            detail="Le mode d'amélioration doit être 'detailed' ou 'json'.",
        )
    if request.mode.strip().lower() == "json" and image is None:
        raise HTTPException(
            status_code=400,
            detail="Une image est requise pour transformer le prompt en JSON.",
        )

    decoded_image = await _read_upload(image, "Image") if image is not None else None
    decoded_mask = await _read_upload(mask, "Masque") if mask is not None else None
    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Un traitement GPU est déjà en cours. Veuillez patienter.",
        )
    _set_status(processing=True)
    try:
        cfg = _get_cached_config()
        info = await run_in_threadpool(
            engine.enhance_prompt,
            request.prompt,
            request.mode,
            request.language,
            decoded_image,
            decoded_mask,
            None,
            cfg.get("settings"),
        )
        _set_status(state="ready")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        err_text = _report_failure("API /enhance-prompt-multipart", exc)
        raise HTTPException(status_code=500, detail=err_text) from exc
    finally:
        _set_status(processing=False)
        _inference_lock.release()
    cfg = _get_cached_config()
    return {
        **info,
        "telemetry": engine.get_vram_and_model_info(
            settings=cfg.get("settings")
        ),
    }

