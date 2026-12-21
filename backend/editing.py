import gc
import json
import logging
import time

import torch
import numpy as np
from PIL import Image

from backend.colorimetry import (
    PROMPT_FIDELITY_CLAUSE,
    match_global_color,
    requests_global_color_change,
)
from backend.change_mask import _dilate_binary
from backend.config import DEFAULT_SETTINGS, resolve_edit_mode
from backend.tiling import (
    AUTO_TILE_MIN_SIDE,
    auto_tile_side_candidates,
    choose_tile_side,
    plan_crop_tiles,
)

logger = logging.getLogger("LampyreEditing")
VAE_TILING_THRESHOLD = 512
MIN_HQ_FALLBACK_SIDE = 512
OUTPUT_METADATA_KEYS = ("icc_profile", "exif", "dpi")


def _resident_headroom(engine) -> float | None:
    probe = getattr(engine, "_resident_tile_headroom_mb", None)
    return probe() if callable(probe) else None


def _cheapest_tile_side(
    engine, max_side: int, active_tiles_for_side, steps: int, tag: str,
    needs_generation=None,
) -> int:
    """Taille de tuile (≤ plafond VRAM) qui minimise le coût estimé de la grille réelle."""
    candidates = auto_tile_side_candidates(
        max_side, min(AUTO_TILE_MIN_SIDE, int(max_side))
    )
    if len(candidates) < 2:
        return int(max_side)
    side, evaluations = choose_tile_side(
        candidates, active_tiles_for_side, steps, needs_generation
    )
    engine.emit_log(
        f"[{tag} TAILLE AUTO] {side}px retenu (plafond VRAM {max_side}px) | "
        + " | ".join(
            f"{candidate}px: {count} tuile(s), coût {cost:.1f}"
            for candidate, count, cost in evaluations
        )
    )
    return side


def _with_color_fidelity(prompt: str) -> str:
    try:
        structured_prompt = json.loads(prompt)
    except json.JSONDecodeError:
        structured_prompt = None
    if isinstance(structured_prompt, dict):
        constraints = structured_prompt.get("constraints")
        if not isinstance(constraints, list):
            constraints = []
        constraints.append(PROMPT_FIDELITY_CLAUSE)
        structured_prompt["constraints"] = constraints
        return json.dumps(structured_prompt, ensure_ascii=False)
    text = prompt.rstrip()
    separator = " " if not text or text[-1] in ".!?" else ". "
    return f"{text}{separator}{PROMPT_FIDELITY_CLAUSE}"


def match_patch_color(
    engine,
    source_crop: Image.Image,
    edited_patch: Image.Image,
    mask_crop: Image.Image,
    label: str,
) -> Image.Image:
    """Retire la dominante de couleur de la sortie FIBO (mesurée hors masque).

    Correction globale du patch : elle s'applique aussi au contenu nouveau et
    supprime la marche de couleur au bord du masque. Étape facultative : une
    erreur la saute sans annuler la retouche.
    """
    try:
        size = edited_patch.size
        source = np.asarray(
            source_crop.convert("RGB").resize(size, Image.Resampling.LANCZOS)
            if source_crop.size != size else source_crop.convert("RGB"),
            dtype=np.float32,
        )
        edited = np.asarray(edited_patch.convert("RGB"), dtype=np.float32)
        mask = np.asarray(
            mask_crop.convert("L").resize(size, Image.Resampling.NEAREST),
            dtype=np.uint8,
        ) > 127
        reference = ~_dilate_binary(mask, max(2, round(0.01 * max(size))))
        corrected, stats = match_global_color(source, edited, reference)
    except InterruptedError:
        raise
    except Exception as exc:
        engine.emit_log(f"[COLORIMÉTRIE] Correction ignorée ({type(exc).__name__}: {exc}).")
        return edited_patch
    if not stats.get("color_matched"):
        engine.emit_log(
            f"[COLORIMÉTRIE] {label} : aucune dominante corrigée ({stats.get('reason')})."
        )
        return edited_patch
    engine.emit_log(
        f"[COLORIMÉTRIE] {label} : dominante de la retouche retirée, ΔE00 "
        f"{stats['delta_e_before']:.2f} → {stats['delta_e_after']:.2f} sur la "
        f"zone non retouchée (correction {stats['strength_delta_e']:.1f} ΔE00)."
    )
    return Image.fromarray(np.rint(np.clip(corrected, 0, 255)).astype(np.uint8), mode="RGB")


def _finalize_output(
    engine, final_img: Image.Image, original_alpha, source: Image.Image
) -> Image.Image:
    """Réapplique l'alpha d'origine et les métadonnées (ICC, EXIF, DPI) quel
    que soit le chemin de rendu (standard, tuiles ou VHR)."""
    output = engine._restore_alpha(final_img, original_alpha)
    for key in OUTPUT_METADATA_KEYS:
        if key in source.info:
            output.info[key] = source.info[key]
    return output


def build_effective_prompt(
    prompt: str,
    has_mask_pixels: bool,
    has_native_mask: bool,
    color_fidelity: bool = False,
) -> str:
    """Prompt envoyé à FIBO ; ``color_fidelity`` ajoute la consigne de
    préservation des couleurs (sauf retouche globale de couleur demandée)."""
    effective = _build_effective_prompt(prompt, has_mask_pixels, has_native_mask)
    if color_fidelity and not requests_global_color_change(prompt):
        return _with_color_fidelity(effective)
    return effective


def _build_effective_prompt(
    prompt: str,
    has_mask_pixels: bool,
    has_native_mask: bool,
) -> str:
    clean_prompt = (prompt or "").strip()
    if has_mask_pixels and not has_native_mask:
        if not clean_prompt:
            return (
                "Remove the object or content inside the red-highlighted masked area "
                "and fill in the background naturally, matching surrounding textures, "
                "lighting, and perspective. Keep the rest of the image unchanged."
            )
        try:
            structured_prompt = json.loads(clean_prompt)
        except json.JSONDecodeError:
            structured_prompt = None
        if isinstance(structured_prompt, dict):
            constraints = structured_prompt.get("constraints")
            if not isinstance(constraints, list):
                constraints = []
            constraints.append(
                "Apply the edit only inside the red-highlighted masked area. "
                "Keep the rest of the image completely unchanged and blend seamlessly."
            )
            structured_prompt["constraints"] = constraints
            return json.dumps(structured_prompt, ensure_ascii=False)
        return (
            f"In the red-highlighted masked area, {clean_prompt}. "
            "Keep the rest of the image completely unchanged and blend seamlessly."
        )
    return clean_prompt or (
        "Remove the masked object or region cleanly and fill in the background naturally "
        "matching surrounding textures, lighting, and perspective."
    )


def edit_image(
    engine,
    image: Image.Image,
    mask: Image.Image,
    prompt: str = "",
    steps: int | None = None,
    seed: int | None = None,
    reference_count: int = 1,
    settings: dict | None = None,
    resolution_policy: str = "auto",
) -> Image.Image:
    engine.last_vhr_global_image = None
    t0 = time.perf_counter()
    engine._check_cancelled()
    mask_mode = (settings or {}).get("mask_mode")
    if mask_mode in ("auto", "semi_auto"):
        mask = Image.new("L", image.size, 0)
        engine.emit_log(
            "[MASQUE] Mode "
            f"{'AUTO' if mask_mode == 'auto' else 'Semi-Auto'} : masque peint ignoré, "
            "zone déterminée par les différences"
            + (" (choix automatique)." if mask_mode == "auto" else " (propositions à valider).")
        )
    image, mask, settings, resolution = engine.prepare_edit_resolution(
        image=image,
        mask=mask,
        settings=settings,
        resolution_policy=resolution_policy,
    )
    engine.emit_log(
        "[RÉSOLUTION] "
        f"politique={resolution['applied_policy']} | "
        f"source={int(resolution.get('input_megapixels', 0) * 1_000_000)} px | "
        f"travail={resolution['applied_size'][0]}x{resolution['applied_size'][1]}"
    )
    engine.last_hq_stats = None
    plan = engine._resolve_processing_plan(image=image, mask=mask, settings=settings)
    engine._check_cancelled()
    merged_settings = plan["settings"]
    max_side = plan["max_side"]
    adaptive_max_side = plan["adaptive_max_side"]
    feather_px = plan["feather_px"]
    full_rgb = plan["full_rgb"]
    original_alpha = plan["original_alpha"]
    mask_full_l = plan["mask"]
    has_mask_pixels = plan["has_mask_pixels"]
    crop_boxes = plan["crop_boxes"]
    is_cropped = plan["is_cropped"]
    eff_steps = max(2, min(12, int(steps if steps is not None else (merged_settings.get("steps") or 4))))
    eff_cfg = float(merged_settings.get("guidance_scale") if merged_settings.get("guidance_scale") is not None else 1.0)
    eff_seed = seed if seed is not None else merged_settings.get("seed")

    orig_w, orig_h = image.size
    clean_prompt = (prompt or "").strip()

    if not has_mask_pixels and not clean_prompt:
        raise ValueError("Veuillez colorier une zone au pinceau ou saisir une description de retouche.")

    if engine.pipe is None:
        engine.load_model(settings=merged_settings)

    accepted = engine._get_pipe_call_params()
    has_native_mask = any(k in accepted for k in ("mask_image", "mask", "inpaint_mask", "edit_mask"))

    if clean_prompt and merged_settings.get("prompt_condense", True):
        condensed = engine.condense_edit_prompt(
            clean_prompt,
            full_rgb,
            mask_full_l if has_mask_pixels else None,
        )
        if condensed and condensed != clean_prompt:
            engine.emit_log(
                f"[PROMPT REFORMULÉ] « {clean_prompt} » -> « {condensed} »"
            )
            clean_prompt = condensed
        engine._check_cancelled()

    # La retouche globale de couleur/lumière se lit dans la demande d'origine
    # comme dans sa reformulation : elle n'est alors ni « préservée » ni
    # corrigée.
    color_fidelity = bool(merged_settings.get("color_fidelity", True)) and not (
        requests_global_color_change(prompt)
        or requests_global_color_change(clean_prompt)
    )
    if merged_settings.get("color_fidelity", True) and not color_fidelity:
        engine.emit_log(
            "[COLORIMÉTRIE] Retouche globale de couleur ou de lumière demandée : "
            "pas de correction de dominante."
        )
    effective_prompt = build_effective_prompt(
        clean_prompt,
        has_mask_pixels=has_mask_pixels,
        has_native_mask=has_native_mask,
        color_fidelity=color_fidelity,
    )

    edit_mode = engine._resolve_request_edit_mode(
        merged_settings,
        width=orig_w,
        height=orig_h,
        adaptive_max_side=adaptive_max_side,
        crop_boxes=crop_boxes,
    )
    if (
        edit_mode == "global_then_hr_tiles"
        and resolve_edit_mode(
            merged_settings, width=orig_w, height=orig_h
        ) == "standard"
    ):
        engine.emit_log(
            "[HAUTE RÉSOLUTION AUTO] Zone à traiter supérieure à la limite "
            "du modèle : passe globale puis restauration HR pour éviter "
            "la réduction des détails"
        )
    if edit_mode == "global_then_hr_tiles":
        live_free_mb = plan["live_free_vram_mb"]
        hq = engine._resolve_hq_settings(
            merged_settings,
            model_max_side=max_side,
            free_vram_mb=live_free_mb,
            total_vram_mb=plan.get("total_vram_mb", 0.0),
            direct_cuda=engine.offload_mode == "cuda_direct",
            legacy_spec=getattr(engine, "_active_legacy_spec", None),
            resident_headroom_mb=_resident_headroom(engine),
        )
        requested_tile_side = hq["tile_side"]
        candidate_sides = engine._hq_retry_sides(requested_tile_side)
        engine.emit_log(
            "[VHR DÉMARRAGE] Décision globale basse résolution, "
            f"puis restauration sélective HR en tuiles {requested_tile_side}px "
            f"max ({'auto' if hq['auto'] else 'configurée'}, "
            f"{hq['selection_basis']})."
        )
        if engine.device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            final_img, region_summaries, vhr_stats = (
                engine.run_global_then_hr_edit(
                    full_rgb=full_rgb,
                    mask_full_l=mask_full_l,
                    prompt=effective_prompt,
                    steps=eff_steps,
                    guidance_scale=eff_cfg,
                    seed=eff_seed,
                    reference_count=reference_count,
                    tile_sides=candidate_sides,
                    overlap_px=hq["overlap_px"],
                    global_max_side=min(
                        max_side,
                        int(merged_settings["hr_global_max_side"]),
                    ),
                    diff_threshold=float(
                        merged_settings["hr_diff_threshold"]
                    ),
                    dilation_px=int(merged_settings["hr_dilation_px"]),
                    mask_feather_px=int(
                        merged_settings["hr_feather_px"]
                    ),
                    tile_min_coverage=float(
                        merged_settings["hr_tile_min_coverage"]
                    ),
                    has_mask_pixels=has_mask_pixels,
                    fallback_to_current=hq["fallback_to_current"],
                    auto_mask_selection=bool(
                        merged_settings.get("hr_mask_selection_auto", True)
                    ),
                    user_prompt=prompt,
                    color_fidelity=color_fidelity,
                    auto_tile_side=hq["auto"],
                )
            )
        except InterruptedError:
            engine.last_vhr_global_image = None
            engine.last_hq_stats = {
                "enabled": True,
                "mode": "global_then_hr_tiles",
                "cancelled": True,
            }
            engine.flush_vram("annulation VHR")
            raise
        if final_img.size != (orig_w, orig_h):
            raise RuntimeError(
                f"Sortie VHR inattendue {final_img.size}, attendu {(orig_w, orig_h)}"
            )
        if engine.device == "cuda" and torch.cuda.is_available():
            try:
                engine.last_peak_vram_mb = round(
                    torch.cuda.max_memory_allocated() / (1024 ** 2), 1
                )
            except Exception as exc:
                logger.debug("Pic VRAM VHR non mesurable: %s", exc)
        engine.last_edit_region = " + ".join(region_summaries)
        engine.last_hq_stats = {
            **vhr_stats,
            "requested_tile_side": requested_tile_side,
            "output_size": [orig_w, orig_h],
        }
        engine.last_inference_ms = round(
            (time.perf_counter() - t0) * 1000.0, 1
        )
        engine.emit_log(
            f"[VHR OK] {orig_w}x{orig_h} | "
            f"{vhr_stats.get('active_tiles', 0)} tuile(s) active(s) | "
            f"{engine.last_inference_ms / 1000.0:.1f}s"
        )
        engine.flush_vram("fin inférence VHR")
        if merged_settings.get("auto_unload_idle"):
            engine.unload_model()
        return _finalize_output(engine, final_img, original_alpha, image)

    if edit_mode == "tiles":
        live_free_mb = plan["live_free_vram_mb"]
        hq = engine._resolve_hq_settings(
            merged_settings,
            model_max_side=max_side,
            free_vram_mb=live_free_mb,
            total_vram_mb=plan.get("total_vram_mb", 0.0),
            direct_cuda=engine.offload_mode == "cuda_direct",
            legacy_spec=getattr(engine, "_active_legacy_spec", None),
            resident_headroom_mb=_resident_headroom(engine),
        )
        requested_tile_side = hq["tile_side"]
        first_tile_side = requested_tile_side
        if hq["auto"]:
            first_tile_side = _cheapest_tile_side(
                engine,
                requested_tile_side,
                lambda side: [
                    tile
                    for _, _, active in plan_crop_tiles(
                        mask_full_l,
                        crop_boxes,
                        side,
                        min(hq["overlap_px"], side - 16),
                        has_mask_pixels,
                        grid_builder=engine.build_full_resolution_tile_grid,
                        active_selector=engine.get_active_tiles,
                    )
                    for tile in active
                ],
                eff_steps,
                "HQ",
            )
        candidate_sides = engine._hq_retry_sides(first_tile_side)
        engine.emit_log(
            "[HQ VRAM] "
            f"Taille {'automatique' if hq['auto'] else 'configurée'}="
            f"{requested_tile_side}px | plafond modèle={hq['model_max_side']}px "
            f"| VRAM libre={live_free_mb:.0f} Mo "
            f"| stratégie={hq['selection_basis']}"
        )
        attempts = []
        last_oom = None
        observed_oom_peak_mb = None
        for candidate_side in candidate_sides:
            try:
                if engine.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                final_img, region_summaries, low_stats = engine.run_full_resolution_edit(
                    full_rgb=full_rgb,
                    mask_full_l=mask_full_l,
                    crop_boxes=crop_boxes,
                    is_cropped=is_cropped,
                    prompt=effective_prompt,
                    steps=eff_steps,
                    guidance_scale=eff_cfg,
                    seed=eff_seed,
                    reference_count=1 if candidate_side < first_tile_side else reference_count,
                    tile_side=candidate_side,
                    overlap_px=hq["overlap_px"],
                    has_mask_pixels=has_mask_pixels,
                    feather_px=feather_px,
                    color_fidelity=color_fidelity,
                )
                if final_img.size != (orig_w, orig_h):
                    raise RuntimeError(
                        f"Sortie HQ inattendue {final_img.size}, "
                        f"attendu {(orig_w, orig_h)}"
                    )
                engine.last_edit_region = " + ".join(region_summaries)
                engine.last_peak_vram_mb = low_stats.get("peak_vram_mb")
                engine.last_hq_stats = {
                    **low_stats,
                    "requested_tile_side": requested_tile_side,
                    "attempts": attempts + [candidate_side],
                }
                engine.last_inference_ms = round(
                    (time.perf_counter() - t0) * 1000.0, 1
                )
                engine.emit_log(
                    f"[HQ OK] Sortie native {orig_w}x{orig_h} conservée | "
                    f"{low_stats['active_tiles']} tuile(s) | "
                    f"{engine.last_inference_ms / 1000.0:.1f}s"
                )
                engine.flush_vram("fin inférence HQ")
                if merged_settings.get("auto_unload_idle"):
                    engine.unload_model()
                return _finalize_output(engine, final_img, original_alpha, image)

            except InterruptedError:
                engine.last_hq_stats = {
                    "enabled": True,
                    "cancelled": True,
                    "attempts": attempts + [candidate_side],
                }
                engine.flush_vram("annulation HQ")
                raise
            except Exception as exc:
                if not engine._is_cuda_oom(exc):
                    raise
                manager = getattr(engine, "low_vram_manager", None)
                if manager is not None:
                    manager.downgrade_after_oom(exc)
                last_oom = exc
                attempts.append(candidate_side)
                if engine.device == "cuda" and torch.cuda.is_available():
                    try:
                        peak_now_mb = round(
                            torch.cuda.max_memory_allocated() / (1024 ** 2), 1
                        )
                        observed_oom_peak_mb = max(
                            observed_oom_peak_mb or 0.0, peak_now_mb
                        )
                    except Exception as exc:
                        engine.emit_log(
                            f"[HQ AVERTISSEMENT] Pic OOM non mesurable : {exc}"
                        )
                gc.collect()
                if engine.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                engine.emit_log(
                    f"[HQ OOM] Tuile {candidate_side}px : {exc} | "
                    f"Pic observé : {observed_oom_peak_mb or 'N/A'} Mo"
                )

        if not hq["fallback_to_current"]:
            engine.last_hq_stats = {
                "enabled": True,
                "fallback": False,
                "attempts": attempts,
                "failed": True,
                "peak_vram_mb": observed_oom_peak_mb,
            }
            if last_oom is not None:
                raise last_oom
            raise RuntimeError("Échec HQ sans erreur OOM disponible.")

        engine.emit_log(
            "[HQ FALLBACK] Toutes les tailles ont échoué ; retour explicite "
            f"au mode actuel (demandé={requested_tile_side}px, "
            f"final={MIN_HQ_FALLBACK_SIDE}px, "
            f"pic OOM observé={observed_oom_peak_mb or 'N/A'} Mo)."
        )
        fallback_settings = dict(merged_settings)
        fallback_settings["edit_mode"] = "standard"
        fallback_settings["hq_mode"] = False
        fallback_img = engine.edit_image(
            image=image,
            mask=mask,
            prompt=prompt,
            steps=steps,
            seed=seed,
            reference_count=reference_count,
            settings=fallback_settings,
        )
        engine.last_hq_stats = {
            "enabled": True,
            "fallback": True,
            "requested_tile_side": requested_tile_side,
            "attempts": attempts,
            "output_size": [fallback_img.width, fallback_img.height],
            "peak_vram_mb": observed_oom_peak_mb,
        }
        return fallback_img

    if engine.device == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception as exc:
            logger.debug("Réinitialisation des statistiques CUDA impossible: %s", exc)

    final_img = full_rgb.copy()
    region_summaries = []

    for box_idx, (x0, y0, x1, y1) in enumerate(crop_boxes):
        engine._check_cancelled()
        if is_cropped:
            work_img = final_img.crop((x0, y0, x1, y1))
            work_mask = mask_full_l.crop((x0, y0, x1, y1))
            region_label = f"Crop {x1-x0}x{y1-y0}px @ ({x0},{y0})"
        else:
            work_img = final_img
            work_mask = mask_full_l
            region_label = f"Image complète {orig_w}x{orig_h}px"

        native_w, native_h = work_img.size
        padded_input = max(native_w, native_h) <= adaptive_max_side
        if padded_input:
            target_w, target_h = engine._tile_gpu_dimensions(
                native_w, native_h, adaptive_max_side
            )
            img_in, mask_in = engine._pad_tile_for_gpu(
                work_img, work_mask, target_w, target_h
            )
        else:
            target_w, target_h = engine._fit_target_dimensions(
                native_w, native_h, max_side=adaptive_max_side
            )
            img_in = work_img.resize(
                (target_w, target_h), Image.Resampling.LANCZOS
            )
            mask_in = work_mask.resize(
                (target_w, target_h), Image.Resampling.NEAREST
            )

        # Optimisation adaptative VAE + vision Qwen3-VL selon la taille du crop envoyé à FIBO
        max_dim = max(target_w, target_h)
        if getattr(engine.pipe, "vae", None) is not None:
            try:
                if max_dim <= VAE_TILING_THRESHOLD:
                    if hasattr(engine.pipe.vae, "disable_tiling"):
                        engine.pipe.vae.disable_tiling()
                    if hasattr(engine.pipe.vae, "disable_slicing"):
                        engine.pipe.vae.disable_slicing()
                else:
                    if hasattr(engine.pipe.vae, "enable_tiling"):
                        engine.pipe.vae.enable_tiling()
                    if hasattr(engine.pipe.vae, "enable_slicing"):
                        engine.pipe.vae.enable_slicing()
            except Exception as exc:
                logger.warning("Optimisation VAE ignorée: %s", exc)

        if hasattr(engine.pipe, "text_encoder_image_size"):
            resolver = getattr(engine, "_resolve_text_encoder_image_size", None)
            engine.pipe.text_encoder_image_size = (
                resolver(max_dim, upper_bound=768)
                if callable(resolver)
                else min(768, max(256, max_dim))
            )

        generator = None
        if eff_seed is not None and str(eff_seed).strip() != "":
            try:
                generator = torch.Generator(device="cpu").manual_seed(int(eff_seed) + box_idx)
            except Exception as exc:
                logger.warning("Graine ignorée car invalide: %s", exc)
                generator = None

        engine.emit_log(
            f"[INFÉRENCE {box_idx + 1}/{len(crop_boxes)}] {region_label} -> {target_w}x{target_h}px | "
            f"steps={eff_steps} | cfg={eff_cfg} | références={max(1, min(4, int(reference_count)))} | "
            f"masque={'oui' if has_mask_pixels else 'non'}"
        )
        region_summaries.append(f"{region_label} -> {target_w}x{target_h}px")

        raw_out = engine._call_pipeline_adaptively(
            prompt=effective_prompt,
            img_rgb=img_in,
            mask_l=mask_in,
            steps=eff_steps,
            guidance_scale=eff_cfg,
            width=target_w,
            height=target_h,
            generator=generator,
            reference_count=reference_count,
            prompt_context=(
                f"standard région {box_idx + 1}/{len(crop_boxes)} "
                f"@ ({x0},{y0})"
            ),
        )
        engine._check_cancelled()
        if padded_input:
            if raw_out.size != (target_w, target_h):
                raw_out = raw_out.resize(
                    (target_w, target_h), Image.Resampling.LANCZOS
                )
            raw_out = raw_out.crop((0, 0, native_w, native_h))

        if has_mask_pixels and color_fidelity:
            raw_out = match_patch_color(
                engine, work_img, raw_out, work_mask, region_label
            )

        if has_mask_pixels:
            final_img = engine._paste_back_seamlessly(
                full_rgb=final_img,
                edited_patch_rgb=raw_out,
                crop_box=(x0, y0, x1, y1),
                mask_crop_l=work_mask,
                feather_px=feather_px,
            )
        else:
            final_img = raw_out.resize((orig_w, orig_h), Image.Resampling.LANCZOS)

    engine.last_edit_region = " + ".join(region_summaries)

    if engine.device == "cuda" and torch.cuda.is_available():
        try:
            engine.last_peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        except Exception as exc:
            logger.debug("Lecture du pic VRAM impossible: %s", exc)

    engine.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    peak_info = f" | Pic VRAM : {engine.last_peak_vram_mb} Mo" if engine.last_peak_vram_mb is not None else ""
    engine.emit_log(f"[INFÉRENCE OK] Terminé en {engine.last_inference_ms / 1000.0:.1f}s{peak_info}.")
    engine.flush_vram("fin inférence")
    if merged_settings.get("auto_unload_idle"):
        engine.unload_model()
    return _finalize_output(engine, final_img, original_alpha, image)
