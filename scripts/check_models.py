#!/usr/bin/env python
"""Vérifie le fonctionnement réel de chaque modèle Lampyre (docs/plan-petites-cartes-nf4.md §8.3).

Chaque cas charge un vrai modèle, exécute une retouche (ou une description, ou un
agrandissement) sur une image synthétique, contrôle le résultat, mesure le temps et la
mémoire, puis décharge tout. Un cas en échec n'interrompt pas les suivants.

Les petites cartes sont simulées sur une grande via LAMPYRE_SIMULATE_VRAM_MB,
LAMPYRE_SIMULATE_GPU_NAME et LAMPYRE_SIMULATE_COMPUTE_CAPABILITY : la mémoire, les
réglages et les chemins de code sont reproduits, pas la vitesse ni le PCIe.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import json
import os
import shutil
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SIM_ENV_KEYS = (
    "LAMPYRE_SIMULATE_VRAM_MB",
    "LAMPYRE_SIMULATE_VRAM_IGNORE_MB",
    "LAMPYRE_SIMULATE_GPU_NAME",
    "LAMPYRE_SIMULATE_COMPUTE_CAPABILITY",
)
# VRAM qu'occupent le bureau Windows et le contexte CUDA sur une vraie petite carte.
SIMULATED_DESKTOP_MB = 600.0
EDIT_PROMPT = "replace the blue square with a shiny red apple"
ASSISTANT_PROMPT = "remplace le carré bleu par une pomme rouge"
OK, FAIL, SKIP, WARN = "OK", "ÉCHEC", "IGNORÉ", "ALERTE"
LEAK_TOLERANCE_MB = 300.0


@dataclass(frozen=True)
class Case:
    case_id: str
    kind: str  # fibo | molmo | sr
    label: str
    settings: dict[str, Any] = field(default_factory=dict)
    simulate_vram_mb: int | None = None
    simulate_gpu: str | None = None
    simulate_cc: str | None = None
    expect: dict[str, Any] = field(default_factory=dict)
    requires: tuple[str, ...] = ()
    compare_to: str | None = None
    ssim_min: float | None = None
    identical_to: str | None = None
    quick: bool = True
    reload_twice: bool = False


def build_cases() -> list[Case]:
    nf4_off = {"transformer_nf4_cache": "off"}
    return [
        Case("F1", "fibo", "Officielle BF16 native (référence)",
             {"vram_profile": "high", "transformer_weight_format": "native"},
             expect={"weight": "native", "variant": "official"}),
        Case("F2", "fibo", "Officielle FP8 stockage en streaming (6 Go)",
             {"vram_profile": "6gb", "transformer_weight_format": "fp8_storage"},
             simulate_vram_mb=6144,
             expect={"weight": "fp8_storage", "placement": "stream", "variant": "official"},
             compare_to="F1", ssim_min=0.80),
        Case("F3", "fibo", "Officielle NF4 à la volée, résident (8 Go)",
             {"vram_profile": "8gb", "transformer_weight_format": "nf4", **nf4_off},
             simulate_vram_mb=8192, requires=("bitsandbytes",),
             expect={"weight": "nf4", "placement": "resident", "variant": "official"},
             compare_to="F1", ssim_min=0.75),
        Case("F4", "fibo", "Officielle NF4 à la volée, résident (12 Go, phase 1)",
             {"vram_profile": "auto", **nf4_off},
             simulate_vram_mb=12288, requires=("bitsandbytes",),
             expect={"profile": "12gb", "weight": "nf4", "placement": "resident",
                     "pin_not": "on_the_fly", "variant": "official"},
             compare_to="F1", ssim_min=0.75),
        Case("F5", "fibo", "Officielle INT8 weight-only TorchAO (8 Go)",
             {"vram_profile": "8gb", "transformer_weight_format": "int8_wo"},
             simulate_vram_mb=8192, requires=("torchao",),
             expect={"weight": "int8_wo"}, compare_to="F1", ssim_min=0.80, quick=False),
        Case("F6", "fibo", "Cache NF4 local : création puis rechargement (12 Go, phase 2)",
             {"vram_profile": "12gb", "transformer_nf4_cache": "auto"},
             simulate_vram_mb=12288, requires=("bitsandbytes",),
             expect={"weight": "nf4", "placement": "resident", "variant": "official",
                     "nf4_cache": "utilisé"},
             identical_to="F4", reload_twice=True),
        Case("F7a", "fibo", "Variante hybride NF4 (8 Go, phase 3a)",
             {"vram_profile": "8gb", "model_variant": "hybrid_nf4"},
             simulate_vram_mb=8192, requires=("bitsandbytes",),
             expect={"weight": "nf4", "placement": "resident", "variant": "hybrid_nf4",
                     "fonts": True},
             compare_to="F1", ssim_min=0.75),
        Case("F7b", "fibo", "Variante hybride NF4 (12 Go, phase 3a)",
             {"vram_profile": "12gb", "model_variant": "hybrid_nf4"},
             simulate_vram_mb=12288, requires=("bitsandbytes",),
             expect={"weight": "nf4", "placement": "resident", "variant": "hybrid_nf4",
                     "fonts": True},
             identical_to="F4", quick=False),
        Case("F8", "fibo", "Variante NF4 complète, text encoder NF4 (12 Go, phase 3b)",
             {"vram_profile": "12gb", "model_variant": "full_nf4"},
             simulate_vram_mb=12288, requires=("bitsandbytes",),
             expect={"weight": "nf4", "placement": "resident", "variant": "full_nf4",
                     "text_encoder_4bit": True, "fonts": True},
             compare_to="F1", ssim_min=0.70),
        Case("F9a", "fibo", "Variante NF4 refusée en profil high → officielle",
             {"vram_profile": "high", "model_variant": "hybrid_nf4",
              "transformer_weight_format": "native"},
             expect={"variant": "official", "weight": "native"}, quick=False),
        Case("F9b", "fibo", "Variante NF4 refusée en 6 Go → officielle FP8",
             {"vram_profile": "6gb", "model_variant": "full_nf4"},
             simulate_vram_mb=6144,
             expect={"variant": "official", "placement": "stream"}, quick=False),
        Case("L1", "fibo", "GTX 1070 Ti simulée (Pascal, NF4 calcul FP32)",
             {"vram_profile": "auto"},
             simulate_vram_mb=8192, simulate_gpu="NVIDIA GeForce GTX 1070 Ti",
             simulate_cc="6.1", requires=("bitsandbytes",),
             expect={"legacy": "gtx_1070_ti", "weight": "nf4"}, quick=False),
        Case("L2", "fibo", "GTX 1660 simulée (Turing 6 Go, FP16)",
             {"vram_profile": "auto"},
             simulate_vram_mb=6144, simulate_gpu="NVIDIA GeForce GTX 1660",
             simulate_cc="7.5",
             expect={"legacy": "gtx_1660", "placement": "stream"}, quick=False),
        Case("H16", "fibo", "Carte 16 Go simulée (RTX 4060 Ti 16 Go / 4080), profil auto",
             {"vram_profile": "auto"},
             simulate_vram_mb=16384, simulate_gpu="NVIDIA GeForce RTX 4080", simulate_cc="8.9",
             expect={"profile": "16gb", "weight": "nf4", "placement": "resident"},
             compare_to="F1", ssim_min=0.75, quick=False),
        Case("H24", "fibo", "Carte 24 Go simulée (RTX 3090 / 4090), profil auto",
             {"vram_profile": "auto"},
             simulate_vram_mb=24576, simulate_gpu="NVIDIA GeForce RTX 4090", simulate_cc="8.9",
             expect={"profile": "24gb", "weight": "native", "placement": "resident"},
             compare_to="F1", ssim_min=0.75, quick=False),
        Case("M1", "molmo", "Molmo2-4B avec FIBO chargé (12 Go)",
             {"vram_profile": "12gb", "prompt_encoder": "molmo2-4b"},
             simulate_vram_mb=12288, requires=("hf:allenai/Molmo2-4B",)),
        Case("M2", "molmo", "Molmo2-8B avec FIBO chargé (12 Go)",
             {"vram_profile": "12gb", "prompt_encoder": "molmo2-8b"},
             simulate_vram_mb=12288, requires=("hf:allenai/Molmo2-8B",), quick=False),
        Case("S1", "sr", "Kandinsky ImageSR ×2 puis rechargement FIBO (12 Go)",
             {"vram_profile": "12gb"},
             simulate_vram_mb=12288, requires=("sr_model",)),
    ]


def select_cases(cases: list[Case], ids: str | None, quick: bool) -> list[Case]:
    if ids:
        wanted = [item.strip() for item in ids.split(",") if item.strip()]
        known = {case.case_id: case for case in cases}
        unknown = [item for item in wanted if item not in known]
        if unknown:
            raise ValueError(f"Cas inconnus : {', '.join(unknown)}")
        return [known[item] for item in wanted]
    return [case for case in cases if case.quick or not quick]


# ---------------------------------------------------------------- image et métriques

def synthetic_scene(side: int = 768) -> tuple[Image.Image, Image.Image, tuple[int, int, int, int]]:
    """Image déterministe (dégradé, formes, texte) et masque rectangulaire centré."""
    ys, xs = np.mgrid[0:side, 0:side].astype(np.float32) / max(1, side - 1)
    rgb = np.stack(
        (60 + 150 * xs, 90 + 110 * ys, 170 - 90 * xs * ys), axis=-1
    ).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(image)
    s = side / 768.0
    box = tuple(int(v * s) for v in (288, 288, 480, 480))
    draw.rectangle(box, fill=(30, 60, 220))
    draw.ellipse(tuple(int(v * s) for v in (40, 40, 220, 220)), fill=(240, 200, 40))
    draw.rectangle(tuple(int(v * s) for v in (560, 520, 720, 720)), fill=(40, 160, 70))
    draw.text((int(40 * s), int(680 * s)), "LAMPYRE", fill=(255, 255, 255))
    mask = Image.new("L", (side, side), 0)
    pad = int(24 * s)
    mask_box = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
    ImageDraw.Draw(mask).rectangle(mask_box, fill=255)
    return image, mask, mask_box


def _as_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32)


def _uniform_filter(values: np.ndarray, size: int) -> np.ndarray:
    pad = size // 2
    padded = np.pad(values, pad, mode="reflect")
    integral = padded.cumsum(0).cumsum(1)
    integral = np.pad(integral, ((1, 0), (1, 0)))
    total = (
        integral[size:, size:] - integral[:-size, size:]
        - integral[size:, :-size] + integral[:-size, :-size]
    )
    return total / float(size * size)


def ssim(first: Image.Image, second: Image.Image, window: int = 7) -> float:
    """SSIM (luminance) à fenêtre uniforme, sans dépendance externe."""
    a = _as_array(first).mean(axis=-1)
    b = _as_array(second.resize(first.size)).mean(axis=-1)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = _uniform_filter(a, window), _uniform_filter(b, window)
    var_a = _uniform_filter(a * a, window) - mu_a ** 2
    var_b = _uniform_filter(b * b, window) - mu_b ** 2
    cov = _uniform_filter(a * b, window) - mu_a * mu_b
    numerator = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    denominator = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(np.mean(numerator / denominator))


def crop(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    return image.crop(box)


def output_checks(
    source: Image.Image,
    result: Image.Image,
    mask_box: tuple[int, int, int, int],
    *,
    outside_margin: int = 112,
) -> dict[str, Any]:
    """Contrôles fonctionnels d'une retouche : taille, image non noire, zone modifiée/préservée."""
    checks: dict[str, Any] = {"size_ok": result.size == source.size}
    out = _as_array(result)
    checks["finite"] = bool(np.isfinite(out).all())
    checks["mean"] = round(float(out.mean()), 2)
    checks["std"] = round(float(out.std()), 2)
    checks["not_black"] = checks["mean"] > 5.0 and checks["std"] > 2.0
    if not checks["size_ok"]:
        checks["passed"] = False
        return checks
    src = _as_array(source)
    x0, y0, x1, y1 = mask_box
    inside = np.abs(out[y0:y1, x0:x1] - src[y0:y1, x0:x1]).mean()
    outside_mask = np.ones(src.shape[:2], dtype=bool)
    outside_mask[
        max(0, y0 - outside_margin):y1 + outside_margin,
        max(0, x0 - outside_margin):x1 + outside_margin,
    ] = False
    outside = np.abs(out - src)[outside_mask].mean() if outside_mask.any() else 0.0
    checks["inside_diff"] = round(float(inside), 2)
    checks["outside_diff"] = round(float(outside), 2)
    checks["inside_changed"] = checks["inside_diff"] > 8.0
    checks["outside_preserved"] = checks["outside_diff"] <= 4.0
    checks["passed"] = all(
        checks[key]
        for key in ("size_ok", "finite", "not_black", "inside_changed", "outside_preserved")
    )
    return checks


def meaningful_text(text: str, minimum: int = 10) -> bool:
    """Texte généré exploitable : assez long et majoritairement fait de lettres.

    Des logits NaN produisent une suite du token 0 (« !!!! ») qui passerait un simple test de
    longueur.
    """
    stripped = (text or "").strip()
    if len(stripped) < minimum:
        return False
    letters = sum(1 for char in stripped if char.isalpha())
    return letters >= 0.5 * len(stripped.replace(" ", ""))


def simulated_fraction(simulated_mb: float | None, real_total_mb: float) -> float:
    """Fraction de l'allocateur qui borne le processus à la VRAM simulée."""
    if not simulated_mb or real_total_mb <= 0:
        return 1.0
    return max(0.01, min(1.0, float(simulated_mb) / float(real_total_mb)))


def missing_requirements(
    case: Case,
    *,
    package_available: Callable[[str], bool],
    hf_cached: Callable[[str], bool],
    sr_downloaded: Callable[[], bool],
    real_total_mb: float,
) -> str | None:
    for requirement in case.requires:
        if requirement.startswith("hf:"):
            if not hf_cached(requirement[3:]):
                return f"{requirement[3:]} non téléchargé (utilisez --download)"
        elif requirement == "sr_model":
            if not sr_downloaded():
                return "Kandinsky ImageSR non téléchargé (utilisez --download)"
        elif not package_available(requirement):
            return f"dépendance {requirement} absente"
    if case.simulate_vram_mb and real_total_mb and case.simulate_vram_mb > real_total_mb:
        return f"carte trop petite pour simuler {case.simulate_vram_mb} Mo"
    if not case.simulate_vram_mb and case.settings.get("vram_profile") == "high" and real_total_mb < 23000:
        return "le cas de référence BF16 natif demande ≥ 24 Go de VRAM"
    return None


def evaluate_expectations(expect: dict[str, Any], state: dict[str, Any]) -> list[str]:
    errors = []
    mapping = {
        "weight": "weight_format",
        "placement": "placement",
        "variant": "variant",
        "profile": "profile",
        "nf4_cache": "nf4_cache",
        "legacy": "legacy",
        "text_encoder_4bit": "text_encoder_4bit",
        "fonts": "fonts",
    }
    for key, expected in expect.items():
        if key == "pin_not":
            if state.get("pin_mode") == expected:
                errors.append(f"épinglage={state.get('pin_mode')} (attendu ≠ {expected})")
            continue
        actual = state.get(mapping.get(key, key))
        if actual != expected:
            errors.append(f"{key}={actual!r} (attendu {expected!r})")
    return errors


# ---------------------------------------------------------------- exécution réelle

class RamSampler:
    def __init__(self, query: Callable[[], tuple[float, float]], interval: float = 0.5):
        self.query = query
        self.interval = interval
        self.min_available_mb: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                _, available = self.query()
                if available > 0:
                    self.min_available_mb = (
                        available if self.min_available_mb is None
                        else min(self.min_available_mb, available)
                    )
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        self._thread.join(timeout=2)


class Runner:
    def __init__(self, args: argparse.Namespace):
        import torch

        from backend import hardware, upscaling
        from backend.engine import FiboTurboEngine
        from backend.low_vram.profiler import query_system_ram_mb

        self.torch = torch
        self.hardware = hardware
        self.upscaling = upscaling
        self.query_ram = query_system_ram_mb
        self.args = args
        self.logs: list[str] = []
        self.engine = FiboTurboEngine(log_callback=self._log)
        self.outputs: dict[str, Image.Image] = {}
        self.real_total_mb = 0.0
        self.external_used_mb = 0.0
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            self.real_total_mb = total / (1024 ** 2)
            self.external_used_mb = (total - free) / (1024 ** 2)
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        from backend.config import DATA_DIR

        self.report_dir = os.path.join(DATA_DIR, "tests", f"check_models_{stamp}")
        os.makedirs(self.report_dir, exist_ok=True)
        self.side = 512 if args.quick else 768
        self.steps = 2 if args.quick else 4

    def _log(self, message: str):
        self.logs.append(message)
        if self.args.verbose:
            print("    " + message, flush=True)

    # -- environnement simulé ----------------------------------------------------------
    def _apply_simulation(self, case: Case):
        for key in SIM_ENV_KEYS:
            os.environ.pop(key, None)
        if case.simulate_vram_mb:
            os.environ["LAMPYRE_SIMULATE_VRAM_MB"] = str(case.simulate_vram_mb)
            os.environ["LAMPYRE_SIMULATE_VRAM_IGNORE_MB"] = str(
                round(max(0.0, self.external_used_mb - SIMULATED_DESKTOP_MB))
            )
        if case.simulate_gpu:
            os.environ["LAMPYRE_SIMULATE_GPU_NAME"] = case.simulate_gpu
        if case.simulate_cc:
            os.environ["LAMPYRE_SIMULATE_COMPUTE_CAPABILITY"] = case.simulate_cc
        if self.torch.cuda.is_available():
            self.torch.cuda.set_per_process_memory_fraction(
                simulated_fraction(case.simulate_vram_mb, self.real_total_mb), 0
            )

    def _clear_simulation(self):
        for key in SIM_ENV_KEYS:
            os.environ.pop(key, None)
        if self.torch.cuda.is_available():
            self.torch.cuda.set_per_process_memory_fraction(1.0, 0)

    def _release(self):
        try:
            self.engine.unload_model()
        except Exception:
            traceback.print_exc()
        try:
            self.engine.unload_sr_model()
        except Exception:
            traceback.print_exc()
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def _allocated_mb(self) -> float:
        if not self.torch.cuda.is_available():
            return 0.0
        return self.torch.cuda.memory_allocated(0) / (1024 ** 2)

    def _settings(self, case: Case) -> dict[str, Any]:
        settings = {
            "prompt_condense": False,
            "edit_mode": "standard",
            "steps": self.steps,
            "seed": 42,
        }
        settings.update(case.settings)
        return settings

    def _state(self) -> dict[str, Any]:
        engine = self.engine
        pipe = engine.pipe
        text_encoder = getattr(pipe, "text_encoder", None) if pipe is not None else None
        tuning = engine._small_vram_tuning
        legacy = engine._active_legacy_spec
        return {
            "profile": tuning.profile if tuning is not None else None,
            "weight_format": engine._transformer_weight_format_applied,
            "placement": engine._transformer_placement_applied,
            "pin_mode": engine._transformer_pin_mode_applied,
            "offload_mode": engine.offload_mode,
            "dtype": str(engine.loaded_dtype).replace("torch.", ""),
            "variant": engine._model_variant_applied,
            "nf4_cache": engine._nf4_cache_state,
            "legacy": legacy.tier if legacy is not None else None,
            "text_encoder_4bit": bool(getattr(text_encoder, "is_loaded_in_4bit", False)),
            "fonts": bool(engine._get_local_fonts()),
            "vram_cap_mb": engine._vram_cap_mb,
        }

    def _load(self, settings: dict[str, Any]) -> float:
        started = time.perf_counter()
        self.engine.load_model(settings=settings)
        return round(time.perf_counter() - started, 1)

    def _edit(self, settings: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
        image, mask, mask_box = synthetic_scene(self.side)
        started = time.perf_counter()
        result = self.engine.edit_image(
            image, mask, EDIT_PROMPT, steps=self.steps, seed=42, settings=settings
        )
        elapsed = round(time.perf_counter() - started, 1)
        checks = output_checks(image, result, mask_box)
        timings = self.engine.last_phase_timings_ms or {}
        checks.update({
            "edit_s": elapsed,
            "steps_ms": timings.get("steps_ms"),
            "pipeline_ms": timings.get("pipeline_ms"),
        })
        return result, checks

    def _assistant(self, settings: dict[str, Any]) -> dict[str, Any]:
        image, mask, _ = synthetic_scene(self.side)
        started = time.perf_counter()
        response = self.engine.enhance_prompt(
            ASSISTANT_PROMPT, mode="detailed", language="fr",
            image=image, mask=mask, settings=settings,
        )
        text = ""
        if isinstance(response, dict):
            text = str(response.get("enhanced_prompt") or "")
        return {
            "assistant_s": round(time.perf_counter() - started, 1),
            "assistant_ok": meaningful_text(text),
            "assistant_text": text[:200],
        }

    def run_case(self, case: Case) -> dict[str, Any]:
        record: dict[str, Any] = {"case": case.case_id, "label": case.label, "kind": case.kind}
        reason = missing_requirements(
            case,
            package_available=self.hardware.package_available,
            hf_cached=hf_cached,
            sr_downloaded=self.upscaling.is_sr_model_downloaded,
            real_total_mb=self.real_total_mb,
        )
        if reason and not (self.args.download and reason.endswith("--download)")):
            record.update(status=SKIP, reason=reason)
            return record
        if case.identical_to and case.identical_to not in self.outputs:
            record["note"] = f"{case.identical_to} non exécuté : comparaison d'identité ignorée"
        self._release()
        baseline_mb = self._allocated_mb()
        settings = self._settings(case)
        errors: list[str] = []
        warnings: list[str] = []
        try:
            self._apply_simulation(case)
            if self.torch.cuda.is_available():
                self.torch.cuda.reset_peak_memory_stats()
            with RamSampler(self.query_ram) as sampler:
                if case.reload_twice:
                    from backend.engine import MODELS_ROOT
                    from backend.model_variants import nf4_cache_dir

                    # Le cas teste la création : il part d'un cache vide.
                    shutil.rmtree(nf4_cache_dir(MODELS_ROOT), ignore_errors=True)
                record["load_s"] = self._load(settings)
                if case.reload_twice:
                    record["first_state"] = self._state()
                    self._release()
                    self._apply_simulation(case)
                    record["reload_s"] = self._load(settings)
                record["state"] = self._state()
                errors += evaluate_expectations(case.expect, record["state"])
                if case.kind == "fibo":
                    self._run_fibo(case, settings, record, errors, warnings)
                elif case.kind == "molmo":
                    self._run_molmo(settings, record, errors)
                elif case.kind == "sr":
                    self._run_sr(settings, record, errors)
            record["ram_min_available_mb"] = (
                round(sampler.min_available_mb) if sampler.min_available_mb else None
            )
            if self.torch.cuda.is_available():
                record["peak_vram_mb"] = round(
                    self.torch.cuda.max_memory_allocated(0) / (1024 ** 2)
                )
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            record["traceback"] = traceback.format_exc(limit=12)
        finally:
            self._release()
            self._clear_simulation()
        leaked = self._allocated_mb() - baseline_mb
        record["vram_after_unload_mb"] = round(leaked, 1)
        if leaked > LEAK_TOLERANCE_MB:
            errors.append(f"fuite VRAM après déchargement : {leaked:.0f} Mo")
        record["errors"] = errors
        record["warnings"] = warnings
        record["status"] = FAIL if errors else (WARN if warnings else OK)
        return record

    def _run_fibo(self, case, settings, record, errors, warnings):
        if case.reload_twice and record["first_state"].get("nf4_cache") != "créé":
            errors.append(
                f"1er chargement : cache NF4={record['first_state'].get('nf4_cache')!r} (attendu 'créé')"
            )
        result, checks = self._edit(settings)
        record["edit"] = checks
        result.save(os.path.join(self.report_dir, f"{case.case_id}.png"))
        self.outputs[case.case_id] = result
        if not checks.get("passed"):
            errors.append("retouche invalide : " + json.dumps(
                {k: checks.get(k) for k in ("size_ok", "not_black", "inside_diff", "outside_diff")}
            ))
        _, _, mask_box = synthetic_scene(self.side)
        if case.compare_to and case.compare_to in self.outputs:
            score = ssim(crop(self.outputs[case.compare_to], mask_box), crop(result, mask_box))
            record["ssim_vs_" + case.compare_to] = round(score, 4)
            if case.ssim_min is not None and score < case.ssim_min:
                warnings.append(
                    f"SSIM {score:.3f} < {case.ssim_min} par rapport à {case.compare_to}"
                )
        if case.identical_to and case.identical_to in self.outputs:
            reference = self.outputs[case.identical_to]
            diff = float(np.abs(_as_array(reference) - _as_array(result)).mean())
            record["mean_abs_diff_vs_" + case.identical_to] = round(diff, 3)
            if diff > 1.0:
                errors.append(f"sortie différente de {case.identical_to} (écart moyen {diff:.2f})")
        record.update(self._assistant(settings))
        if not record["assistant_ok"]:
            errors.append("assistant Qwen3-VL : réponse vide")

    def _run_molmo(self, settings, record, errors):
        image, mask, _ = synthetic_scene(self.side)
        started = time.perf_counter()
        description = self.engine.describe_masked_region(
            image, mask, language="fr", settings=settings
        )
        text = str(description.get("extracted_prompt") or "")
        record["molmo_s"] = round(time.perf_counter() - started, 1)
        record["molmo_text"] = text[:200]
        record["molmo_model"] = self.engine.molmo_model_id
        if not meaningful_text(text, minimum=5):
            errors.append(f"Molmo : description vide ou incohérente ({text[:60]!r})")
        _, checks = self._edit(settings)
        record["edit_after_molmo"] = checks
        if not checks.get("passed"):
            errors.append("retouche FIBO invalide après Molmo")

    def _run_sr(self, settings, record, errors):
        image, _, _ = synthetic_scene(512)
        started = time.perf_counter()
        upscaled = self.engine.upscale_image(image, scale_factor=2, settings=settings)
        record["sr_s"] = round(time.perf_counter() - started, 1)
        arr = _as_array(upscaled)
        record["sr_size"] = list(upscaled.size)
        if upscaled.size != (1024, 1024) or arr.mean() <= 5.0:
            errors.append(f"agrandissement invalide (taille {upscaled.size}, moyenne {arr.mean():.1f})")
        upscaled.save(os.path.join(self.report_dir, "S1_upscaled.png"))
        record["fibo_reloaded"] = self.engine.pipe is not None
        _, checks = self._edit(settings)
        record["edit_after_sr"] = checks
        if not checks.get("passed"):
            errors.append("retouche FIBO invalide après l'agrandissement")

    def environment(self) -> dict[str, Any]:
        torch = self.torch
        from backend.model_variants import package_version

        info = {
            "date": _dt.datetime.now().isoformat(timespec="seconds"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "vram_total_mb": round(self.real_total_mb),
            "ram_total_mb": round(sum(self.query_ram())),
            "pcie": self.hardware.query_pcie_link(),
            "external_vram_used_mb": round(self.external_used_mb),
            "simulated_desktop_mb": SIMULATED_DESKTOP_MB,
            "quick": bool(self.args.quick),
            "side": self.side,
            "steps": self.steps,
        }
        for name in ("torch", "diffusers", "transformers", "bitsandbytes", "accelerate"):
            info[name] = package_version(name)
        return info


def hf_cached(repo_id: str) -> bool:
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id, local_files_only=True)
        return True
    except Exception:
        return False


def format_record(record: dict[str, Any]) -> str:
    parts = [f"[{record['status']}] {record['case']} — {record['label']}"]
    if record.get("reason"):
        parts.append(f"raison : {record['reason']}")
    for key in ("load_s", "reload_s", "peak_vram_mb", "ram_min_available_mb"):
        if record.get(key) is not None:
            parts.append(f"{key}={record[key]}")
    edit = record.get("edit") or {}
    if edit.get("steps_ms"):
        parts.append("étapes_ms=" + ",".join(f"{v:.0f}" for v in edit["steps_ms"]))
    for key, value in record.items():
        if key.startswith(("ssim_vs_", "mean_abs_diff_vs_")):
            parts.append(f"{key}={value}")
    for message in record.get("errors", []) + record.get("warnings", []):
        parts.append("→ " + message)
    return "\n    ".join(parts)


def write_report(report_dir: str, environment: dict[str, Any], records: list[dict[str, Any]]) -> str:
    with open(os.path.join(report_dir, "report.json"), "w", encoding="utf-8") as stream:
        json.dump({"environment": environment, "cases": records}, stream, indent=2, ensure_ascii=False, default=str)
    lines = [
        "# Vérification des modèles Lampyre",
        "",
        f"- GPU : {environment.get('gpu')} ({environment.get('vram_total_mb')} Mo)",
        f"- RAM : {environment.get('ram_total_mb')} Mo",
        f"- Versions : torch {environment.get('torch')}, diffusers {environment.get('diffusers')}, "
        f"transformers {environment.get('transformers')}, bitsandbytes {environment.get('bitsandbytes')}",
        f"- Image {environment.get('side')} px, {environment.get('steps')} étapes",
        "- Simulation : mémoire, réglages et chemins de code ; pas la vitesse ni le PCIe.",
        "",
        "| Cas | Statut | Chargement (s) | Retouche (s) | Pic VRAM (Mo) | Format / placement / variante | Détails |",
        "|---|---|---|---|---|---|---|",
    ]
    for record in records:
        state = record.get("state") or {}
        edit = record.get("edit") or record.get("edit_after_molmo") or record.get("edit_after_sr") or {}
        details = "; ".join(record.get("errors", []) + record.get("warnings", [])) or record.get("reason", "")
        fmt = (
            f"{state.get('weight_format')} / {state.get('placement')} / {state.get('variant')}"
            if state else ""
        )
        lines.append(
            f"| {record['case']} {record['label']} | {record['status']} | {record.get('load_s', '')} | "
            f"{edit.get('edit_s', '')} | {record.get('peak_vram_mb', '')} | {fmt} | {details} |"
        )
    path = os.path.join(report_dir, "report.md")
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Vérifie le fonctionnement réel de chaque modèle Lampyre.")
    parser.add_argument("--quick", action="store_true", help="512 px, 2 étapes, cas essentiels")
    parser.add_argument("--cases", help="liste de cas séparés par des virgules (ex. F1,F4,S1)")
    parser.add_argument("--download", action="store_true", help="autorise le téléchargement des modèles manquants")
    parser.add_argument("--list", action="store_true", help="affiche la matrice des cas")
    parser.add_argument("--verbose", action="store_true", help="affiche les journaux du moteur")
    args = parser.parse_args(argv)

    cases = select_cases(build_cases(), args.cases, args.quick)
    if args.list:
        for case in cases:
            print(f"{case.case_id:4} {case.kind:5} {case.label}")
        return 0
    runner = Runner(args)
    environment = runner.environment()
    print(f"[MATÉRIEL] {environment['gpu']} | {environment['vram_total_mb']} Mo | rapport : {runner.report_dir}")
    records = []
    for case in cases:
        print(f"[CAS] {case.case_id} — {case.label}...", flush=True)
        record = runner.run_case(case)
        records.append(record)
        print(format_record(record), flush=True)
        write_report(runner.report_dir, environment, records)
    report = write_report(runner.report_dir, environment, records)
    failures = [r for r in records if r["status"] == FAIL]
    summary = {status: sum(1 for r in records if r["status"] == status) for status in (OK, WARN, SKIP, FAIL)}
    print(f"[BILAN] {summary} — rapport : {report}")
    with open(os.path.join(runner.report_dir, "engine.log"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(runner.logs))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
