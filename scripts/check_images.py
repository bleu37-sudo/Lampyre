#!/usr/bin/env python
"""Retouche réelle d'un lot d'images sur la carte de la machine et sur des cartes simulées.

Entrée : un dossier d'images et un fichier ``prompts.json`` (un prompt et, éventuellement,
un masque rectangulaire normalisé par image). Sans masque, toute l'image est utilisée.
Sortie : ``<dossier>/tests/v<VERSION>/<date_heure>/``
(une exécution par dossier, les précédentes sont conservées) avec, par configuration, les
images retouchées en pleine résolution et toutes les étapes intermédiaires, les masques,
des planches de comparaison et un rapport (report.md / report.json).

Les cartes simulées (LAMPYRE_SIMULATE_*) reproduisent la mémoire, les réglages et les
chemins de code, pas la vitesse ni le PCIe : les temps sont ceux de la carte réelle.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import json
import os
import re
import shutil
import sys
import time
import traceback
from html import escape
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

from check_models import (  # noqa: E402
    SIM_ENV_KEYS,
    SIMULATED_DESKTOP_MB,
    RamSampler,
    simulated_fraction,
)

Image.MAX_IMAGE_PIXELS = None
METRIC_SIDE = 2048
COLOR_METRIC_SIDE = 1024
# Écart ΔE00 au-delà duquel une dérive de couleur devient perceptible pour un œil exercé.
COLOR_MAX_DE = 2.0
# Écart ΔE00 au-delà duquel un pixel est considéré comme redessiné par la retouche.
COLOR_CHANGED_DE = 8.0
SIMULATED_CONFIGS = {
    "rtx3060_simulee": {
        "label": "RTX 3060 12 Go (simulée)",
        "vram_mb": 12288,
        "gpu": "NVIDIA GeForce RTX 3060",
        "cc": "8.6",
    },
    "gtx1660_simulee": {
        "label": "GTX 1660 6 Go (simulée)",
        "vram_mb": 6144,
        "gpu": "NVIDIA GeForce GTX 1660",
        "cc": "7.5",
    },
}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower().replace("nvidia", "").replace("geforce", ""))


def load_manifest(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as stream:
        data = json.load(stream)
    cases = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path} : liste « cases » absente ou vide")
    for case in cases:
        normalized = case.get("mask")
        if normalized is not None:
            if not isinstance(normalized, list) or len(normalized) != 4:
                raise ValueError(f"Masque invalide pour {case['image']} : {normalized}")
            try:
                x0, y0, x1, y1 = (float(v) for v in normalized)
            except (TypeError, ValueError):
                raise ValueError(f"Masque invalide pour {case['image']} : {normalized}")
            if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                raise ValueError(f"Masque invalide pour {case['image']} : {normalized}")
        if not str(case.get("prompt", "")).strip():
            raise ValueError(f"Prompt vide pour {case['image']}")
    return cases


def case_mask_box(size: tuple[int, int], case: dict[str, Any]) -> tuple[int, int, int, int]:
    normalized = case.get("mask")
    if normalized is None:
        return (0, 0, size[0], size[1])
    return mask_box(size, normalized)


def case_edit_mask(size: tuple[int, int], case: dict[str, Any]) -> Image.Image:
    if case.get("mask") is None:
        return Image.new("L", size, 0)
    return build_mask(size, case_mask_box(size, case))


def build_original_mask_overlay(source: Image.Image, case: dict[str, Any]) -> Image.Image | None:
    if case.get("mask") is None:
        return None
    overlay = Image.new("RGBA", source.size, (0, 0, 0, 0))
    box = case_mask_box(source.size, case)
    line_width = max(3, round(max(source.size) / 600))
    draw = ImageDraw.Draw(overlay)
    for inset in range(line_width):
        draw.rectangle(
            (
                box[0] + inset,
                box[1] + inset,
                box[2] - 1 - inset,
                box[3] - 1 - inset,
            ),
            outline=(57, 255, 57, 255),
        )
    return overlay


def mask_box(size: tuple[int, int], normalized: list[float]) -> tuple[int, int, int, int]:
    width, height = size
    x0, y0, x1, y1 = normalized
    return (
        int(round(x0 * width)), int(round(y0 * height)),
        int(round(x1 * width)), int(round(y1 * height)),
    )


def build_mask(size: tuple[int, int], box: tuple[int, int, int, int]) -> Image.Image:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=255)
    return mask


def load_rgb(path: str) -> Image.Image:
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def _downscaled(image: Image.Image, side: int = METRIC_SIDE) -> tuple[np.ndarray, float]:
    scale = min(1.0, side / float(max(image.size)))
    if scale < 1.0:
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.BOX)
    return np.asarray(image, dtype=np.float32), scale


def edit_metrics(source: Image.Image, result: Image.Image, box: tuple[int, int, int, int]) -> dict[str, Any]:
    """Contrôles sur une version réduite : taille, image non noire, zone modifiée et reste préservé."""
    metrics: dict[str, Any] = {"size_ok": result.size == source.size}
    if not metrics["size_ok"]:
        metrics["passed"] = False
        return metrics
    src, scale = _downscaled(source)
    out, _ = _downscaled(result)
    metrics["mean"] = round(float(out.mean()), 2)
    metrics["not_black"] = float(out.mean()) > 5.0 and float(out.std()) > 2.0
    x0, y0, x1, y1 = (int(round(v * scale)) for v in box)
    x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
    inside = float(np.abs(out[y0:y1, x0:x1] - src[y0:y1, x0:x1]).mean())
    margin = int(round(max(x1 - x0, y1 - y0) * 0.5)) + 32
    keep = np.ones(src.shape[:2], dtype=bool)
    keep[max(0, y0 - margin):y1 + margin, max(0, x0 - margin):x1 + margin] = False
    outside = float(np.abs(out - src)[keep].mean()) if keep.any() else 0.0
    metrics.update(
        inside_diff=round(inside, 2),
        outside_diff=round(outside, 2),
        inside_changed=inside > 3.0,
        outside_preserved=outside <= 2.0,
    )
    metrics["passed"] = all(
        metrics[key] for key in ("size_ok", "not_black", "inside_changed", "outside_preserved")
    )
    metrics.update(color_metrics(source, result, box))
    metrics["passed"] = metrics["passed"] and metrics.get("color_faithful", True)
    return metrics


def metric_reasons(metrics: dict[str, Any]) -> list[str]:
    reasons = []
    if not metrics.get("size_ok", True):
        reasons.append("dimensions de sortie différentes")
    if not metrics.get("not_black", True):
        reasons.append("image vide ou trop sombre")
    if metrics.get("inside_changed") is False:
        inside = metrics.get("inside_diff")
        reasons.append(
            f"zone ciblée peu modifiée (écart intérieur {inside if inside is not None else '?'} ; seuil > 3)"
        )
    if metrics.get("outside_preserved") is False:
        reasons.append(
            f"pixels hors zone modifiés (écart extérieur {metrics.get('outside_diff')} ; seuil ≤ 2)"
        )
    if metrics.get("color_faithful") is False:
        reasons.append(
            f"fidélité colorimétrique insuffisante (ΔE00 {metrics.get('color_untouched_de')} ; seuil ≤ 2)"
        )
    return reasons


def color_metrics(source: Image.Image, result: Image.Image, box: tuple[int, int, int, int]) -> dict[str, Any]:
    """Fidélité colorimétrique (CIEDE2000) du résultat.

    - hors masque : la retouche ne doit rien changer (ΔE00 médian) ;
    - dans le masque, sur les parties que la retouche n'a pas redessinées :
      dominante de couleur (ΔL, Δa, Δb) et ΔE00 médian. Au-delà de 2 ΔE00 —
      écart perceptible pour un œil exercé — le cas passe en ALERTE.
    """

    # Imports locaux : le backend n'est chargé que pour mesurer les couleurs.
    from backend.change_mask import _dilate_binary, gaussian_blur_array
    from backend.colorimetry import color_fidelity, delta_e_2000, srgb_to_lab

    src, scale = _downscaled(source, COLOR_METRIC_SIDE)
    out, _ = _downscaled(result, COLOR_METRIC_SIDE)
    x0, y0, x1, y1 = (int(round(v * scale)) for v in box)
    inside = np.zeros(src.shape[:2], dtype=bool)
    inside[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)] = True
    outside = ~_dilate_binary(inside, 8)
    fidelity_out = color_fidelity(src, out, outside)
    difference = delta_e_2000(
        srgb_to_lab(gaussian_blur_array(src, 1.5)), srgb_to_lab(gaussian_blur_array(out, 1.5))
    )
    untouched = inside & ~_dilate_binary(difference > COLOR_CHANGED_DE, 6)
    fidelity_in = color_fidelity(src, out, untouched)
    metrics: dict[str, Any] = {
        "color_outside_de": fidelity_out.get("delta_e_median"),
        "color_untouched_share": round(float(untouched.sum()) / max(1, int(inside.sum())), 3),
    }
    if fidelity_in:
        cast = np.hypot(fidelity_in["cast_a"], fidelity_in["cast_b"])
        metrics.update(
            color_untouched_de=fidelity_in["delta_e_median"],
            color_cast=[fidelity_in["cast_l"], fidelity_in["cast_a"], fidelity_in["cast_b"]],
            color_faithful=bool(
                fidelity_in["delta_e_median"] <= COLOR_MAX_DE
                and max(abs(fidelity_in["cast_l"]), cast) <= COLOR_MAX_DE
            ),
        )
    return metrics


class IntermediateRecorder:
    """Enregistre les étapes intermédiaires d'une retouche sans modifier le moteur.

    - chaque appel FIBO (passe standard, passe globale, tuiles HR) : entrée, masque, sortie brute ;
    - chaque événement de progression porteur d'image (passe globale, propositions de
      masque VHR, tuiles HR fusionnées).
    """

    def __init__(self, engine):
        self.engine = engine
        self.directory: str | None = None
        self.counter = 0
        self.events: list[dict[str, Any]] = []
        self._original_call = engine._call_pipeline_adaptively
        engine._call_pipeline_adaptively = self._recording_call
        engine.set_tile_progress_callback(self._on_progress)

    def start(self, directory: str | None):
        self.directory = directory
        self.counter = 0
        self.events = []
        if directory:
            os.makedirs(directory, exist_ok=True)

    def stop(self):
        if self.directory and self.events:
            with open(os.path.join(self.directory, "etapes.json"), "w", encoding="utf-8") as stream:
                json.dump(self.events, stream, indent=2, ensure_ascii=False, default=str)
        self.directory = None

    def _name(self, label: str) -> str:
        self.counter += 1
        return f"{self.counter:03d}_{re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')[:60]}"

    def _save(self, image, name: str, suffix: str) -> str | None:
        if self.directory is None or image is None:
            return None
        filename = f"{name}_{suffix}"
        if getattr(image, "mode", "") in ("L", "1"):
            filename += ".png"
            image.save(os.path.join(self.directory, filename), optimize=True)
        else:
            filename += ".jpg"
            image.convert("RGB").save(os.path.join(self.directory, filename), quality=90)
        return filename

    def _recording_call(self, prompt, img_rgb, mask_l, steps, guidance_scale, width, height,
                        generator, reference_count=1, prompt_context="inférence"):
        name = self._name(f"fibo {prompt_context}") if self.directory else ""
        started = time.perf_counter()
        output = self._original_call(
            prompt, img_rgb, mask_l, steps, guidance_scale, width, height, generator,
            reference_count=reference_count, prompt_context=prompt_context,
        )
        if self.directory:
            self.events.append({
                "type": "fibo",
                "context": prompt_context,
                "prompt": prompt,
                "size": [int(width), int(height)],
                "steps": int(steps),
                "duration_s": round(time.perf_counter() - started, 2),
                "files": [
                    self._save(img_rgb, name, "entree"),
                    self._save(mask_l, name, "masque"),
                    self._save(output, name, "sortie_fibo"),
                ],
            })
        return output

    def _on_progress(self, event: dict[str, Any]):
        if self.directory is None:
            return
        summary = {
            key: value for key, value in event.items()
            if key not in ("image", "history_image", "proposals", "tiles")
        }
        label = " ".join(str(event.get(key, "")) for key in ("kind", "stage", "index") if event.get(key) is not None)
        files = []
        if event.get("image") is not None or event.get("history_image") is not None:
            name = self._name(f"etape {label}")
            files.append(self._save(event.get("image"), name, "image"))
            files.append(self._save(event.get("history_image"), name, "image_globale"))
        for index, proposal in enumerate(event.get("proposals") or []):
            name = self._name(f"proposition masque {index}")
            files.append(self._save(proposal.get("image"), name, "apercu"))
        summary["type"] = "progression"
        summary["files"] = [item for item in files if item]
        if event.get("tiles"):
            summary["tiles"] = len(event["tiles"])
        self.events.append(summary)


def comparison_crop(box: tuple[int, int, int, int], size: tuple[int, int]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    pad = int(max(x1 - x0, y1 - y0) * 0.6) + 32
    return (max(0, x0 - pad), max(0, y0 - pad), min(size[0], x1 + pad), min(size[1], y1 + pad))


def _label_font(size: int = 15):
    from PIL import ImageFont

    from backend.engine import MODELS_DIR

    try:
        return ImageFont.truetype(os.path.join(MODELS_DIR, "fonts", "DejaVuSans.ttf"), size)
    except OSError:
        return ImageFont.load_default()


def comparison_sheet(
    panels: list[tuple[str, Image.Image]],
    crop: tuple[int, int, int, int],
    box: tuple[int, int, int, int],
    height: int = 512,
) -> Image.Image:
    tiles = []
    for index, (_label, image) in enumerate(panels):
        tile = image.crop(crop)
        scale = height / float(tile.height)
        tile = tile.resize((max(1, round(tile.width * scale)), height), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(tile)
        if index == 0:
            rect = [(v - o) * scale for v, o in zip(box, (crop[0], crop[1], crop[0], crop[1]))]
            draw.rectangle(rect, outline=(255, 40, 40), width=3)
        tiles.append(tile)
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 6 * (len(tiles) - 1), height), (30, 30, 30))
    x = 0
    for tile in tiles:
        sheet.paste(tile, (x, 0))
        x += tile.width + 6
    return sheet


class ImageSuite:
    def __init__(self, args: argparse.Namespace):
        import torch

        from backend import hardware
        from backend.engine import FiboTurboEngine
        from backend.low_vram.profiler import query_system_ram_mb

        self.torch = torch
        self.hardware = hardware
        self.query_ram = query_system_ram_mb
        self.args = args
        self.logs: list[str] = []
        self.engine = FiboTurboEngine(log_callback=self._log)
        self.recorder = None if args.no_intermediates else IntermediateRecorder(self.engine)
        free, total = torch.cuda.mem_get_info()
        self.real_total_mb = total / (1024 ** 2)
        self.external_used_mb = (total - free) / (1024 ** 2)
        self.real_gpu = torch.cuda.get_device_name(0)

    def _log(self, message: str):
        self.logs.append(message)
        if self.args.verbose:
            print("    " + message, flush=True)

    def configs(self) -> list[tuple[str, dict[str, Any]]]:
        real = {"label": f"{self.real_gpu.replace('NVIDIA GeForce ', '')} (réelle)", "vram_mb": None}
        available = [(f"{slug(self.real_gpu)}_reelle", real)] + list(SIMULATED_CONFIGS.items())
        if self.args.configs:
            wanted = {item.strip() for item in self.args.configs.split(",")}
            available = [
                item
                for item in available
                if item[0] in wanted
                or item[0].split("_")[0] in wanted
                or ("reelle" in wanted and item[0].endswith("_reelle"))
            ]
        return available

    def _apply(self, config: dict[str, Any]):
        for key in SIM_ENV_KEYS:
            os.environ.pop(key, None)
        if config.get("vram_mb"):
            os.environ["LAMPYRE_SIMULATE_VRAM_MB"] = str(config["vram_mb"])
            os.environ["LAMPYRE_SIMULATE_VRAM_IGNORE_MB"] = str(
                round(max(0.0, self.external_used_mb - SIMULATED_DESKTOP_MB))
            )
            os.environ["LAMPYRE_SIMULATE_GPU_NAME"] = config["gpu"]
            os.environ["LAMPYRE_SIMULATE_COMPUTE_CAPABILITY"] = config["cc"]
        self.torch.cuda.set_per_process_memory_fraction(
            simulated_fraction(config.get("vram_mb"), self.real_total_mb), 0
        )

    def _clear(self):
        for key in SIM_ENV_KEYS:
            os.environ.pop(key, None)
        self.torch.cuda.set_per_process_memory_fraction(1.0, 0)

    def _release(self):
        for method in (self.engine.unload_model, self.engine.unload_sr_model):
            try:
                method()
            except Exception:
                traceback.print_exc()
        gc.collect()
        self.torch.cuda.empty_cache()

    def settings(self) -> dict[str, Any]:
        return {"vram_profile": "auto", "seed": self.args.seed, "steps": self.args.steps}

    def engine_state(self) -> dict[str, Any]:
        engine = self.engine
        tuning = engine._small_vram_tuning
        legacy = engine._active_legacy_spec
        return {
            "gpu": engine.gpu_name,
            "profile": tuning.profile if tuning is not None else "high",
            "legacy": legacy.tier if legacy is not None else None,
            "weight_format": engine._transformer_weight_format_applied,
            "placement": engine._transformer_placement_applied,
            "offload_mode": engine.offload_mode,
            "dtype": str(engine.loaded_dtype).replace("torch.", ""),
            "vram_cap_mb": engine._vram_cap_mb,
        }

    def run_config(self, config_id: str, config: dict[str, Any], cases, out_dir: str) -> dict[str, Any]:
        record: dict[str, Any] = {"config": config_id, "label": config["label"], "cases": []}
        result_dir = os.path.join(out_dir, config_id)
        os.makedirs(result_dir, exist_ok=True)
        self._release()
        try:
            self._apply(config)
            started = time.perf_counter()
            self.engine.load_model(settings=self.settings())
            record["load_s"] = round(time.perf_counter() - started, 1)
            record["state"] = self.engine_state()
            print(f"  chargé en {record['load_s']} s : {record['state']}", flush=True)
            for case in cases:
                record["cases"].append(self.run_case(case, result_dir))
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["traceback"] = traceback.format_exc(limit=12)
        finally:
            self._release()
            self._clear()
        return record

    def run_case(self, case: dict[str, Any], result_dir: str) -> dict[str, Any]:
        stem = os.path.splitext(case["image"])[0]
        entry: dict[str, Any] = {"image": case["image"], "prompt": case["prompt"], "type": case.get("type")}
        print(f"  [{stem}] « {case['prompt']} »...", flush=True)
        try:
            source = load_rgb(os.path.join(self.args.images, case["image"]))
            box = case_mask_box(source.size, case)
            entry.update(size=list(source.size), mask_box=list(box))
            if self.engine.pipe is None:
                self.engine.load_model(settings=self.settings())
            self.torch.cuda.reset_peak_memory_stats()
            if self.recorder is not None:
                self.recorder.start(os.path.join(result_dir, "intermediaires", stem))
            started = time.perf_counter()
            try:
                with RamSampler(self.query_ram) as sampler:
                    result = self.engine.edit_image(
                        source, case_edit_mask(source.size, case), case["prompt"],
                        steps=self.args.steps, seed=self.args.seed,
                        settings=self.settings(), resolution_policy="native",
                    )
            finally:
                if self.recorder is not None:
                    entry["intermediates"] = len(self.recorder.events)
                    self.recorder.stop()
            entry["edit_s"] = round(time.perf_counter() - started, 1)
            entry["peak_vram_mb"] = round(self.torch.cuda.max_memory_allocated(0) / (1024 ** 2))
            entry["ram_min_available_mb"] = (
                round(sampler.min_available_mb) if sampler.min_available_mb else None
            )
            timings = self.engine.last_phase_timings_ms or {}
            entry["steps_ms"] = timings.get("steps_ms")
            stats = self.engine.last_hq_stats
            if isinstance(stats, dict):
                entry["hq"] = {
                    key: stats[key] for key in list(stats)[:12]
                    if isinstance(stats[key], (int, float, str, bool, type(None)))
                }
            entry["metrics"] = edit_metrics(source, result, box)
            entry["alert_reasons"] = (
                metric_reasons(entry["metrics"]) if entry["metrics"]["passed"] is False else []
            )
            output = os.path.join(result_dir, f"{stem}.jpg")
            result.save(output, quality=92, subsampling=0)
            entry["output"] = os.path.relpath(output, os.path.dirname(result_dir))
            entry["status"] = "OK" if entry["metrics"]["passed"] else "ALERTE"
        except Exception as exc:
            entry["status"] = "ÉCHEC"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["traceback"] = traceback.format_exc(limit=10)
            self._release()
        metrics = entry.get("metrics") or {}
        print(
            f"    -> {entry['status']} {entry.get('edit_s', '')} s | intérieur {metrics.get('inside_diff')} "
            f"| extérieur {metrics.get('outside_diff')} | ΔE00 non retouché "
            f"{metrics.get('color_untouched_de')} {entry.get('error', '')}",
            flush=True,
        )
        return entry


def write_html(args, cases, records, out_dir: str, environment: dict[str, Any]) -> str:
    originals_dir = os.path.join(out_dir, "originaux")
    os.makedirs(originals_dir, exist_ok=True)
    data_cases = []

    for case in cases:
        stem = os.path.splitext(case["image"])[0]
        source = os.path.join(args.images, case["image"])
        original = os.path.join(originals_dir, case["image"])
        if os.path.isfile(source) and not os.path.exists(original):
            shutil.copy2(source, original)
        original_overlay_path = os.path.join(out_dir, "masques", f"{stem}_superpose.png")
        original_mask_public = None
        if os.path.isfile(source) and case.get("mask") is not None:
            base = load_rgb(source)
            overlay = build_original_mask_overlay(base, case)
            if overlay is not None:
                overlay.save(original_overlay_path)
                original_mask_public = os.path.relpath(original_overlay_path, out_dir).replace("\\", "/")

        configurations = []
        for record in records:
            config_id = record["config"]
            entry = next((item for item in record["cases"] if item["image"] == case["image"]), None)
            if entry is None:
                continue
            output = os.path.join(out_dir, config_id, f"{stem}.jpg")
            if not os.path.isfile(output):
                continue
            intermediate_dir = os.path.join(out_dir, config_id, "intermediaires", stem)
            intermediates = []
            if os.path.isdir(intermediate_dir):
                for name in sorted(os.listdir(intermediate_dir)):
                    path = os.path.join(intermediate_dir, name)
                    if os.path.isfile(path) and name.lower().endswith((".jpg", ".jpeg", ".png")):
                        intermediates.append(
                            os.path.relpath(path, out_dir).replace("\\", "/")
                        )
            calculated = None
            for relative in intermediates:
                name = os.path.basename(relative)
                if "change_mask" in name:
                    calculated = relative
                    break
            configurations.append({
                "id": config_id,
                "label": record["label"],
                "output": os.path.relpath(output, out_dir).replace("\\", "/"),
                "calculated": calculated,
                "intermediates": intermediates,
                "entry": entry,
            })

        data_cases.append({
            "image": case["image"],
            "stem": stem,
            "prompt": case.get("prompt", ""),
            "type": case.get("type", ""),
            "original": os.path.relpath(original, out_dir).replace("\\", "/"),
            "original_mask": original_mask_public,
            "configurations": configurations,
        })

    for record in records:
        for entry in record["cases"]:
            if entry.get("status") == "ALERTE":
                entry["alert_reasons"] = metric_reasons(entry.get("metrics") or {})

    payload = json.dumps({
        "environment": environment,
        "cases": data_cases,
        "configs": records,
    }, ensure_ascii=False)

    html = f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Comparaison Lampyre {escape(str(environment.get('version', '')))}</title>
<style>
:root {{ color-scheme: dark; --bg:#11151d; --panel:#1a202b; --accent:#67b7ff; --good:#65d38a; --warn:#ffc866; }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:var(--bg); color:#edf2fa; font:15px system-ui,sans-serif; }}
header {{ position:sticky; top:0; z-index:10; background:#11151df2; border-bottom:1px solid #303848; padding:14px 20px; }}
header h1 {{ margin:0 0 8px; font-size:20px; }} header label {{ margin-right:18px; }}
main {{ max-width:1400px; margin:auto; padding:18px; }} .case {{ background:var(--panel); border:1px solid #303848; border-radius:10px; margin:18px 0; padding:14px; }}
.case-head {{ display:flex; gap:12px; align-items:center; justify-content:space-between; }} .case-head h2 {{ margin:0; font-size:17px; font-weight:400; }} .case-head h2 strong {{ font-weight:700; }} .case-head .prompt-label, .case-head .type-label {{ font-weight:400; }}
.prompt {{ color:#bac5d5; margin:6px 0 12px; }} .config-tabs {{ display:flex; flex-wrap:wrap; gap:6px; margin:10px 0; }}
.config-tabs button {{ border:1px solid #465166; background:#252d3a; color:white; padding:7px 10px; border-radius:6px; cursor:pointer; }}
.config-tabs button.active {{ border-color:var(--accent); background:#183650; }} .status {{ font-size:12px; border-radius:999px; padding:3px 8px; }}
.status.OK {{ background:#174c2b; color:var(--good); }} .status.ALERTE {{ background:#594516; color:var(--warn); }} .status.ÉCHEC {{ background:#612a2a; color:#ff9a9a; }}
.compare {{ position:relative; width:100%; max-height:72vh; overflow:hidden; background:#080a0d; border-radius:8px; }}
.compare img {{ display:block; width:100%; height:auto; max-height:72vh; object-fit:contain; }}
.after {{ position:absolute; inset:0; overflow:hidden; clip-path:inset(0 0 0 50%); }} .after img {{ position:absolute; inset:0; width:100%; height:100%; object-fit:contain; }}
.overlay {{ position:absolute; inset:0; pointer-events:none; object-fit:contain; opacity:.58; mix-blend-mode:normal; }}
.overlay.original {{ filter:none; }} .overlay.calculated {{ opacity:.58; }} .overlay.original {{ z-index:3; }}
.slider {{ position:absolute; z-index:5; left:0; top:0; width:100%; height:100%; margin:0; opacity:0; cursor:ew-resize; }}
.divider {{ position:absolute; z-index:4; top:0; bottom:0; left:50%; width:2px; background:white; pointer-events:none; box-shadow:0 0 4px #000; }}
.watermark {{ position:absolute; z-index:7; bottom:12px; color:rgba(255,255,255,.72); background:rgba(0,0,0,.38); border:1px solid rgba(255,255,255,.18); border-radius:4px; padding:4px 8px; font-size:12px; font-weight:700; letter-spacing:.12em; pointer-events:none; text-shadow:0 1px 2px #000; }}
.watermark-before {{ left:12px; }} .watermark-after {{ right:12px; }}
.zoom-bar {{ display:flex; align-items:center; gap:6px; margin:10px 0; }} .zoom-bar button {{ min-width:34px; height:30px; border:1px solid #465166; background:#252d3a; color:white; border-radius:6px; cursor:pointer; }} .zoom-value {{ min-width:52px; text-align:center; color:#cad3e1; }}
.compare {{ user-select:none; -webkit-user-select:none; }}
.comparison-row {{ display:grid; grid-template-columns:minmax(0,1fr) 170px; align-items:start; gap:14px; margin-top:12px; }}
.comparison-main {{ min-width:0; }}
.resolution-bar {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; margin:0 0 6px; color:#cad3e1; font-size:12px; }}
.resolution-bar span {{ text-align:left; }} .resolution-bar span:last-child {{ text-align:right; }}
.temporary {{ width:170px; max-height:72vh; overflow-y:auto; overflow-x:hidden; background:#111720; border:1px solid #303848; border-radius:8px; padding:8px; display:flex; flex-direction:column; gap:8px; }}
.temporary a {{ color:#a9d4ff; text-decoration:none; }} .temporary img {{ width:100%; height:90px; object-fit:cover; margin:5px 0; border-radius:5px; }} .temporary figure {{ margin:0; min-width:0; }} .temporary figcaption {{ font-size:11px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }} .metrics {{ white-space:pre-line; color:#cad3e1; }}
.mask-button {{ border:1px solid #465166; background:#252d3a; color:white; padding:7px 10px; border-radius:6px; cursor:pointer; }} .mask-button.active {{ border-color:#67b7ff; background:#183650; }}
.report {{ margin-top:24px; background:var(--panel); border:1px solid #303848; border-radius:10px; padding:14px; }}
.report h2 {{ margin-top:0; }} .report h3 {{ margin-bottom:8px; }}
.report-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:12px; }}
.report-card {{ background:#111720; border:1px solid #303848; border-radius:8px; padding:12px; }}
.report-card dl {{ display:grid; grid-template-columns:150px 1fr; gap:5px 10px; margin:0; }}
.report-card dt {{ color:#97a4b8; }} .report-card dd {{ margin:0; }}
.report-table-wrap {{ overflow-x:auto; }} .report table {{ width:100%; border-collapse:collapse; margin:8px 0 14px; }}
.report th,.report td {{ border:1px solid #303848; padding:7px 8px; text-align:left; vertical-align:top; }}
.report th {{ background:#252d3a; }} .report td {{ background:#111720; }}
.report a {{ color:#a9d4ff; }} .alert-reasons {{ color:#ffc866; margin:5px 0 0; }}
@media(max-width:800px) {{ .comparison-row {{ grid-template-columns:1fr; }} .temporary {{ width:100%; max-height:260px; }} }}
</style>
</head>
<body>
<header>
  <h1>Comparaison Lampyre — <span id="env"></span></h1>
  <button type="button" id="toggleMasks" class="mask-button">Afficher les masques</button>
  <label><input id="showTemps" type="checkbox" checked> Images temporaires</label>
</header>
<main id="cases"></main>
<section id="full-report" class="report"></section>
<script>
const data = {payload};
document.getElementById('env').textContent = data.environment.gpu + ' · ' + data.environment.version;
const tempsToggle = document.getElementById('showTemps');
const maskToggle = document.getElementById('toggleMasks');
let masksVisible = false;
maskToggle.classList.remove('active');
maskToggle.textContent = 'Afficher les masques';

function esc(value) {{ return String(value ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}})[c]); }}

function renderTemporary(container, config) {{
  container.innerHTML = config.intermediates.map(path =>
    `<figure>
       <a href="${{esc(path)}}" target="_blank"><img src="${{esc(path)}}" loading="lazy" alt="${{esc(path.split('/').pop())}}"></a>
       <figcaption><a href="${{esc(path)}}" target="_blank" title="${{esc(path.split('/').pop())}}">${{esc(path.split('/').pop())}}</a></figcaption>
     </figure>`
  ).join('');
}}

try {{
  renderFullReport();
}} catch (error) {{
  document.getElementById('full-report').innerHTML =
    '<h2>Rapport complet</h2><p>Impossible d’afficher les données : ' +
    esc(error && error.message ? error.message : String(error)) + '</p>';
}}

for (const item of data.cases) {{
  const section = document.createElement('section');
  section.className = 'case';
  section.innerHTML = `<div class="case-head"><h2><strong>${{esc(item.image)}}</strong> - <span class="prompt-label">« ${{esc(item.prompt)}} »</span>${{item.type ? ' <span class="type-label">(' + esc(item.type) + ')</span>' : ''}}</h2><span class="status"></span></div>
    <div class="config-tabs"></div>
      <div class="zoom-bar">
        <button type="button" class="zoom-out" title="Dézoomer">−</button>
        <span class="zoom-value">100%</span>
        <button type="button" class="zoom-in" title="Zoomer">+</button>
        <button type="button" class="zoom-reset" title="Réinitialiser le zoom">Réinitialiser</button>
      </div>
    <div class="comparison-row">
      <div class="comparison-main">
        <div class="resolution-bar">
          <span class="resolution-before">Entrée : —</span>
          <span class="resolution-after">Sortie : —</span>
        </div>
        <div class="compare">
          <img class="before" alt="Avant">
          <div class="after"><img alt="Après"></div>
          <img class="overlay original" alt="Masque original" hidden>
          <img class="overlay calculated" alt="Masque calculé" hidden>
          <div class="divider"></div>
          <span class="watermark watermark-before">AVANT</span>
          <span class="watermark watermark-after">APRÈS</span>
          <input class="slider" type="range" min="0" max="100" value="50" aria-label="Comparer avant-après">
        </div>
      </div>
      <div class="temporary" hidden></div>
    </div>
    <div class="metrics"></div>`;

  const tabs = section.querySelector('.config-tabs');
  const status = section.querySelector('.status');
  const before = section.querySelector('.before');
  const after = section.querySelector('.after img');
  const afterWrap = section.querySelector('.after');
  const compare = section.querySelector('.compare');
  const divider = section.querySelector('.divider');
  const originalOverlay = section.querySelector('.overlay.original');
  const calculatedOverlay = section.querySelector('.overlay.calculated');
  const temporary = section.querySelector('.temporary');
  const metrics = section.querySelector('.metrics');
  const zoomValue = section.querySelector('.zoom-value');
  const resolutionBefore = section.querySelector('.resolution-before');
  const resolutionAfter = section.querySelector('.resolution-after');
  let selected = null;
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  let dragging = false;
  let dragStartX = 0;
  let dragStartY = 0;

  function applyZoom() {{
    const transform = `translate(${{panX}}px,${{panY}}px) scale(${{zoom}})`;
    [before, after, originalOverlay, calculatedOverlay].forEach(image => {{
      image.style.transform = transform;
      image.style.transformOrigin = '50% 50%';
    }});
    zoomValue.textContent = Math.round(zoom * 100) + '%';
    compare.style.cursor = zoom > 1 ? 'grab' : 'default';
  }}

  function setZoom(nextZoom) {{
    zoom = Math.max(1, Math.min(8, nextZoom));
    if (zoom === 1) {{ panX = 0; panY = 0; }}
    applyZoom();
  }}

  section.querySelector('.zoom-in').onclick = () => setZoom(zoom * 1.25);
  section.querySelector('.zoom-out').onclick = () => setZoom(zoom / 1.25);
  section.querySelector('.zoom-reset').onclick = () => setZoom(1);

  compare.addEventListener('wheel', event => {{
    event.preventDefault();
    setZoom(zoom * (event.deltaY < 0 ? 1.25 : 0.8));
  }}, {{ passive: false }});

  compare.addEventListener('contextmenu', event => event.preventDefault());
  compare.addEventListener('mousedown', event => {{
    if (event.button !== 2 || zoom <= 1) return;
    event.preventDefault();
    dragging = true;
    dragStartX = event.clientX - panX;
    dragStartY = event.clientY - panY;
    compare.style.cursor = 'grabbing';
  }});
  window.addEventListener('mousemove', event => {{
    if (!dragging) return;
    panX = event.clientX - dragStartX;
    panY = event.clientY - dragStartY;
    applyZoom();
  }});
  window.addEventListener('mouseup', event => {{
    if (event.button !== 2) return;
    dragging = false;
    compare.style.cursor = zoom > 1 ? 'grab' : 'default';
  }});

  function updateMasks() {{
    originalOverlay.hidden = !masksVisible || !item.original_mask;
    calculatedOverlay.hidden = !masksVisible || !selected?.calculated;
    originalOverlay.style.display = (masksVisible && item.original_mask) ? 'block' : 'none';
    calculatedOverlay.style.display = (masksVisible && selected?.calculated) ? 'block' : 'none';
  }}

  function selectConfig(config, button) {{
    selected = config;
    tabs.querySelectorAll('button').forEach(el => el.classList.remove('active'));
    button.classList.add('active');
    before.src = item.original;
    after.src = config.output;
    const fallbackSize = config.entry.size;
    const fallbackBefore = fallbackSize ? `${{fallbackSize[0]}} × ${{fallbackSize[1]}}` : '—';
    resolutionBefore.textContent = `Entrée : ${{fallbackBefore}} px`;
    resolutionAfter.textContent = `Sortie : ${{fallbackBefore}} px`;
    before.onload = () => {{
      resolutionBefore.textContent = `Entrée : ${{before.naturalWidth}} × ${{before.naturalHeight}} px`;
    }};
    after.onload = () => {{
      resolutionAfter.textContent = `Sortie : ${{after.naturalWidth}} × ${{after.naturalHeight}} px`;
    }};
    originalOverlay.src = item.original_mask || '';
    calculatedOverlay.src = config.calculated || '';
    const alertReasons = config.entry.alert_reasons || [];
    status.textContent = config.entry.status === 'ALERTE'
      ? `ALERTE — ${{alertReasons[0] || 'contrôle automatique non conforme'}}`
      : config.entry.status;
    status.title = alertReasons.join(' · ');
    status.className = 'status ' + config.entry.status;
    const m = config.entry.metrics || {{}};
    const metricLines = [
      `Retouche : ${{config.entry.edit_s ?? ''}} s`,
      `Pic VRAM : ${{config.entry.peak_vram_mb ?? ''}} Mo`,
      `Écart intérieur : ${{m.inside_diff ?? ''}}`,
      `Écart extérieur : ${{m.outside_diff ?? ''}}`,
      `ΔE00 non retouché : ${{m.color_untouched_de ?? ''}}`,
    ];
    if (alertReasons.length) {{
      metricLines.push('', 'Pourquoi :', ...alertReasons.map(reason => `• ${{reason}}`));
    }}
    metrics.textContent = metricLines.join('\\n');
    renderTemporary(temporary, config);
    updateMasks();
  }}

  item.configurations.forEach((config, index) => {{
    const button = document.createElement('button');
    button.textContent = config.label;
    button.onclick = () => selectConfig(config, button);
    tabs.appendChild(button);
    if (index === 0) selectConfig(config, button);
  }});

  const slider = section.querySelector('.slider');
  slider.oninput = () => {{
    const value = slider.value + '%';
    afterWrap.style.clipPath = `inset(0 0 0 ${{slider.value}}%)`;
    divider.style.left = value;
  }};
  section.querySelector('.temporary').hidden = !tempsToggle.checked;
  document.getElementById('cases').appendChild(section);
}}

function refreshOptions() {{
  updateAllMasks();
  document.querySelectorAll('.temporary').forEach(el => el.hidden = !tempsToggle.checked);
}}
function updateAllMasks() {{
  document.querySelectorAll('.case').forEach(section => {{
    const overlayOriginal = section.querySelector('.overlay.original');
    const overlayCalculated = section.querySelector('.overlay.calculated');
    const originalMaskEnabled = Boolean(overlayOriginal.getAttribute('src'));
    overlayOriginal.hidden = !masksVisible || !originalMaskEnabled;
    overlayCalculated.hidden = !masksVisible || !overlayCalculated.src || overlayCalculated.src.endsWith('/');
    overlayOriginal.style.display = (masksVisible && originalMaskEnabled) ? 'block' : 'none';
    overlayCalculated.style.display = (masksVisible && overlayCalculated.src && !overlayCalculated.src.endsWith('/')) ? 'block' : 'none';
  }});
}}
maskToggle.onclick = () => {{
  masksVisible = !masksVisible;
  maskToggle.classList.toggle('active', masksVisible);
  maskToggle.textContent = masksVisible ? 'Masques affichés' : 'Afficher les masques';
  refreshOptions();
}};
tempsToggle.onchange = refreshOptions;
refreshOptions();

function renderFullReport() {{
  const env = data.environment;
  const report = document.getElementById('full-report');
  if (!env || !Array.isArray(data.configs) || !Array.isArray(data.cases)) {{
    report.innerHTML = '<h2>Rapport complet</h2><p>Les données du rapport sont absentes.</p>';
    return;
  }}
  const statusCount = {{}};
  let configurationRows = '';
  for (const config of data.configs || []) {{
    const state = config.state || {{}};
    const statuses = (config.cases || []).map(entry => entry.status);
    for (const status of statuses) statusCount[status] = (statusCount[status] || 0) + 1;
    configurationRows += `<tr>
      <td>${{esc(config.label)}}</td>
      <td>${{esc(state.profile || '')}}</td>
      <td>${{esc(state.weight_format || '')}} / ${{esc(state.placement || '')}}</td>
      <td>${{esc(state.dtype || '')}}</td>
      <td>${{esc(config.load_s ?? '')}}</td>
      <td>${{statuses.filter(status => status === 'OK').length}} OK, ${{statuses.filter(status => status === 'ALERTE').length}} ALERTE, ${{statuses.filter(status => status === 'ÉCHEC').length}} ÉCHEC</td>
    </tr>`;
  }}

  let resultSections = '';
  for (const item of data.cases) {{
    const rows = [];
    for (const config of data.configs || []) {{
      const entry = (config.cases || []).find(candidate => candidate.image === item.image);
      if (!entry) continue;
      const m = entry.metrics || {{}};
      const cast = m.color_cast;
      const reasons = entry.alert_reasons || [];
      rows.push(`<tr>
        <td>${{esc(config.label)}}</td>
        <td>${{esc(entry.status)}}</td>
        <td>${{esc(entry.edit_s ?? '')}}</td>
        <td>${{esc(entry.peak_vram_mb ?? '')}}</td>
        <td>${{esc(m.inside_diff ?? '')}}</td>
        <td>${{esc(m.outside_diff ?? '')}}</td>
        <td>${{esc(m.color_untouched_de ?? '')}}</td>
        <td>${{cast ? cast.map(value => (value >= 0 ? '+' : '') + Number(value).toFixed(1)).join(' / ') : ''}}</td>
        <td><a href="${{esc(config.config + '/' + item.stem + '.jpg')}}" target="_blank">Image sortie</a>${{entry.intermediates ? ` · <a href="${{esc(config.config + '/intermediaires/' + item.stem + '/etapes.json')}}" target="_blank">${{entry.intermediates}} étapes</a>` : ''}}${{reasons.length ? `<div class="alert-reasons">• ${{reasons.map(esc).join('<br>• ')}}</div>` : ''}}</td>
      </tr>`);
    }}
    resultSections += `<section>
      <h3>${{esc(item.image)}} - « ${{esc(item.prompt)}} »${{item.type ? ' (' + esc(item.type) + ')' : ''}}</h3>
      <div class="report-table-wrap"><table>
        <thead><tr><th>Configuration</th><th>Statut</th><th>Retouche (s)</th><th>VRAM pic (Mo)</th><th>Écart intérieur</th><th>Écart extérieur</th><th>ΔE00</th><th>ΔL / Δa / Δb</th><th>Résultat</th></tr></thead>
        <tbody>${{rows.join('')}}</tbody>
      </table></div>
    </section>`;
  }}

  report.innerHTML = `<h2>Rapport complet</h2>
    <div class="report-grid">
      <article class="report-card"><h3>Environnement</h3><dl>
        <dt>Version</dt><dd>${{esc(env.version)}}</dd>
        <dt>Date</dt><dd>${{esc(env.date)}}</dd>
        <dt>Carte réelle</dt><dd>${{esc(env.gpu)}} (${{esc(env.vram_total_mb)}} Mo)</dd>
        <dt>RAM</dt><dd>${{esc(env.ram_total_mb)}} Mo</dd>
      </dl></article>
      <article class="report-card"><h3>Versions</h3><dl>
        <dt>PyTorch</dt><dd>${{esc(env.torch)}}</dd>
        <dt>Diffusers</dt><dd>${{esc(env.diffusers)}}</dd>
        <dt>Transformers</dt><dd>${{esc(env.transformers)}}</dd>
        <dt>bitsandbytes</dt><dd>${{esc(env.bitsandbytes)}}</dd>
      </dl></article>
    </div>
    <h3>Configurations</h3>
    <div class="report-table-wrap"><table>
      <thead><tr><th>Configuration</th><th>Profil</th><th>Format / placement</th><th>dtype</th><th>Chargement (s)</th><th>Bilan</th></tr></thead>
      <tbody>${{configurationRows}}</tbody>
    </table></div>
    <h3>Résultats par image</h3>${{resultSections}}`;
}}
</script>
</body>
</html>
"""
    html_path = os.path.join(out_dir, "index.html")
    with open(html_path, "w", encoding="utf-8") as stream:
        stream.write(html)
    return html_path


def write_outputs(args, suite: ImageSuite, cases, records, out_dir: str, environment: dict[str, Any]):
    masks_dir = os.path.join(out_dir, "masques")
    sheets_dir = os.path.join(out_dir, "comparaisons")
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(sheets_dir, exist_ok=True)
    for case in cases:
        stem = os.path.splitext(case["image"])[0]
        source = load_rgb(os.path.join(args.images, case["image"]))
        box = case_mask_box(source.size, case)
        case_edit_mask(source.size, case).save(os.path.join(masks_dir, f"{stem}.png"), optimize=True)
        panels = [("Original + masque", source)]
        for record in records:
            path = os.path.join(out_dir, record["config"], f"{stem}.jpg")
            if os.path.isfile(path):
                panels.append((record["label"], Image.open(path).convert("RGB")))
        if len(panels) > 1:
            sheet = comparison_sheet(panels, comparison_crop(box, source.size), box)
            sheet.save(os.path.join(sheets_dir, f"{stem}.jpg"), quality=90)
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as stream:
        json.dump(
            {"environment": environment, "cases": cases, "configs": records},
            stream, indent=2, ensure_ascii=False, default=str,
        )
    lines = [
        f"# Lampyre {environment['version']} — retouche des images libres",
        "",
        f"- Date : {environment['date']}",
        f"- Carte réelle : {environment['gpu']} ({environment['vram_total_mb']} Mo), "
        f"RAM {environment['ram_total_mb']} Mo",
        f"- Versions : torch {environment['torch']}, diffusers {environment['diffusers']}, "
        f"transformers {environment['transformers']}, bitsandbytes {environment['bitsandbytes']}",
        f"- {args.steps} étapes, graine {args.seed}, résolution native (l'application bascule "
        "seule en passe globale + tuiles HR pour les grandes zones).",
        "- Cartes simulées : mémoire, réglages et chemins de code reproduits ; "
        "**les temps sont ceux de la carte réelle**.",
        "- Contrôles : taille identique, image non noire, zone masquée modifiée (écart moyen > 3), "
        "reste de l'image préservé (écart moyen ≤ 2, hors marge autour du masque), "
        "**fidélité colorimétrique** : sur les parties du masque non redessinées, ΔE00 médian "
        "et dominante (ΔL, |Δa,Δb|) ≤ 2 (seuil de perception d'un œil exercé).",
        "",
        "## Configurations",
        "",
        "| Configuration | Profil | Format / placement | dtype | Chargement (s) | Bilan |",
        "|---|---|---|---|---|---|",
    ]
    for record in records:
        state = record.get("state") or {}
        statuses = [case.get("status") for case in record["cases"]]
        summary = ", ".join(f"{statuses.count(s)} {s}" for s in ("OK", "ALERTE", "ÉCHEC") if statuses.count(s))
        if record.get("error"):
            summary = f"ÉCHEC du chargement : {record['error']}"
        lines.append(
            f"| {record['label']} | {state.get('profile', '')}"
            f"{' / ' + state['legacy'] if state.get('legacy') else ''} | "
            f"{state.get('weight_format', '')} / {state.get('placement', '')} | {state.get('dtype', '')} | "
            f"{record.get('load_s', '')} | {summary} |"
        )
    lines += ["", "## Résultats par image", ""]
    for case in cases:
        stem = os.path.splitext(case["image"])[0]
        lines += [
            f"### {case['image']}",
            "",
            f"Prompt : « {case['prompt']} » ({case.get('type', '')}) — "
            f"[comparaison](comparaisons/{stem}.jpg), [masque](masques/{stem}.png)",
            "",
            "| Configuration | Statut | Retouche (s) | Pic VRAM (Mo) | Écart intérieur | Écart extérieur | ΔE00 non retouché | Dominante ΔL/Δa/Δb | Résultat |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for record in records:
            entry = next((e for e in record["cases"] if e["image"] == case["image"]), None)
            if entry is None:
                continue
            metrics = entry.get("metrics") or {}
            result = f"[{record['config']}/{stem}.jpg]({record['config']}/{stem}.jpg)" if entry.get("output") else entry.get("error", "")
            if entry.get("intermediates"):
                result += (
                    f" · [{entry['intermediates']} étapes]"
                    f"({record['config']}/intermediaires/{stem}/etapes.json)"
                )
            cast = metrics.get("color_cast")
            detail = ""
            if entry.get("alert_reasons"):
                detail = "<br>" + " ; ".join(entry["alert_reasons"])
            lines.append(
                f"| {record['label']} | {entry.get('status')} | {entry.get('edit_s', '')} | "
                f"{entry.get('peak_vram_mb', '')} | {metrics.get('inside_diff', '')} | "
                f"{metrics.get('outside_diff', '')} | {metrics.get('color_untouched_de', '')} | "
                f"{'/'.join(f'{value:+.1f}' for value in cast) if cast else ''} | "
                f"{result}{detail} |"
            )
        lines.append("")
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    with open(os.path.join(out_dir, "engine.log"), "w", encoding="utf-8") as stream:
        stream.write("\n".join(suite.logs))
    write_html(args, cases, records, out_dir, environment)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Retouche réelle d'un lot d'images (prompts.json).")
    parser.add_argument("--images", required=True, help="dossier des images")
    parser.add_argument("--manifest", help="prompts.json (défaut : <images>/tests/prompts.json)")
    parser.add_argument("--out", help="dossier de sortie (défaut : <images>/tests/v<VERSION>/<date_heure>)")
    parser.add_argument("--configs", help="sous-ensemble de configurations (ex. rtx3060_simulee)")
    parser.add_argument("--cases", help="sous-ensemble d'images (noms séparés par des virgules)")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-intermediates", action="store_true", help="n'enregistre pas les étapes intermédiaires")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    with open(os.path.join(ROOT, "VERSION"), encoding="utf-8") as stream:
        version = stream.read().strip()
    manifest = args.manifest or os.path.join(args.images, "tests", "prompts.json")
    cases = load_manifest(manifest)
    if args.cases:
        wanted = {item.strip() for item in args.cases.split(",")}
        cases = [case for case in cases if case["image"] in wanted or os.path.splitext(case["image"])[0] in wanted]
    out_dir = args.out or os.path.join(
        args.images, "tests", f"v{version}", _dt.datetime.now().strftime("%Y-%m-%d_%Hh%M-%S")
    )
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "prompts.json"), "w", encoding="utf-8") as stream:
        json.dump({"cases": cases}, stream, indent=2, ensure_ascii=False)

    suite = ImageSuite(args)
    from backend.model_variants import package_version

    environment = {
        "version": version,
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
        "gpu": suite.real_gpu,
        "vram_total_mb": round(suite.real_total_mb),
        "ram_total_mb": round(sum(suite.query_ram())),
    }
    for name in ("torch", "diffusers", "transformers", "bitsandbytes"):
        environment[name] = package_version(name)
    records = []
    for config_id, config in suite.configs():
        print(f"[CONFIG] {config_id} — {config['label']}", flush=True)
        records.append(suite.run_config(config_id, config, cases, out_dir))
        write_outputs(args, suite, cases, records, out_dir, environment)
    failures = [
        entry for record in records for entry in record["cases"] if entry.get("status") == "ÉCHEC"
    ] + [record for record in records if record.get("error")]
    print(f"[BILAN] {len(failures)} échec(s) — rapport : {os.path.join(out_dir, 'report.md')}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
