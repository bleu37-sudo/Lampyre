import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "frontend" / "index.html"
SCRIPT = ROOT / "frontend" / "app.js"
SCRIPT_MODULES = [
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
]
STYLES = ROOT / "frontend" / "styles.css"


class FrontendContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = INDEX.read_text(encoding="utf-8")
        cls.script = "\n".join(
            (ROOT / "frontend" / name).read_text(encoding="utf-8")
            for name in SCRIPT_MODULES
        )
        cls.styles = STYLES.read_text(encoding="utf-8")
        cls.source = "\n".join((cls.html, cls.script, cls.styles))

    def test_no_inline_event_handlers(self):
        self.assertIsNone(
            re.search(r"\son(?:click|change|input|keydown|keyup|submit)\s*=", self.html)
        )

    def test_data_actions_have_matching_functions_or_local_handlers(self):
        actions = set(re.findall(r'data-action="([^"]+)"', self.html))
        local = {"openFilePicker", "openMaskPicker"}
        for action in actions - local:
            self.assertRegex(self.script, rf"\bfunction\s+{re.escape(action)}\s*\(")

    def test_document_ids_referenced_by_script_exist(self):
        ids = set(re.findall(r'\bid="([^"]+)"', self.html))
        for element_id in set(
            re.findall(r'getElementById\(["\']([^"\']+)["\']\)', self.script)
        ):
            self.assertIn(element_id, ids)

    def test_api_calls_are_centralized(self):
        self.assertEqual(len(re.findall(r"\bfetch\s*\(", self.script)), 1)
        self.assertIn("response.ok", self.script)
        self.assertIn("X-Lampyre-Session-Token", self.script)

    def test_async_generations_and_bounded_blob_versions_are_present(self):
        for name in ("importGeneration", "restoreGeneration", "versionSelectionGeneration"):
            self.assertIn(name, self.script)
        for token in ("URL.createObjectURL", "URL.revokeObjectURL", "MAX_VERSIONS", "MAX_VERSION_BYTES"):
            self.assertIn(token, self.script)

    def test_decoded_result_image_is_not_used_outside_its_try_block(self):
        # `const outImg` n'existe que dans le `try` qui la déclare : la lire après le
        # `finally` lève « outImg is not defined » et empêche d'enregistrer la version.
        source = (ROOT / "frontend" / "processing.js").read_text(encoding="utf-8")
        spans = []
        for declaration in re.finditer(r"const\s+outImg\s*=", source):
            start = source.rfind("try {", 0, declaration.start())
            self.assertNotEqual(start, -1)
            depth = 0
            for index in range(start, len(source)):
                if source[index] == "{":
                    depth += 1
                elif source[index] == "}":
                    depth -= 1
                    if depth == 0:
                        spans.append((start, index))
                        break
        self.assertEqual(len(spans), 2)
        for reference in re.finditer(r"\boutImg\b", source):
            line = source.count("\n", 0, reference.start()) + 1
            self.assertTrue(
                any(start <= reference.start() <= end for start, end in spans),
                f"outImg utilisé hors de son bloc try (processing.js:{line})",
            )

    def test_invalid_edit_result_is_rejected_after_decode(self):
        self.assertIn("image.onerror = () => reject", self.script)
        self.assertNotIn("outImg.onerror = resolve", self.script)
        self.assertLess(
            self.script.index("await loadImage(resultUrl)"),
            self.script.index("versions.push(newVersion)"),
        )

    def test_preflight_locks_workspace_before_async_upload(self):
        lock = self.script.index('setProcessingState(true, "Estimation de la résolution...")')
        capture = self.script.index("canvasToBlob(imgCanvas)", lock)
        estimate = self.script.index("sendImageApi(", capture)
        self.assertLess(lock, capture)
        self.assertLess(lock, estimate)
        self.assertIn("if (isProcessing === nextActive) return;", self.script)

    def test_render_indicator_is_non_blocking_and_cancellation_is_visible(self):
        self.assertIn("pointer-events: none;", self.styles)
        self.assertIn("pointer-events: auto;", self.styles)
        self.assertIn('id="cancelHQBtn"', self.html)
        self.assertNotIn("next safe engine checkpoint", self.script)
        self.assertNotIn("prochain point sûr", self.script)

    def test_apply_queues_while_models_are_restoring(self):
        self.assertIn("function queueEditUntilEngineAvailable()", self.script)
        self.assertIn("function resumeQueuedEditWhenEngineReady(", self.script)
        self.assertIn("editQueuedForEngine = true;", self.script)
        self.assertIn("if (modelLoading || modelsRestoring) {", self.script)
        queue_flow = self.script[
            self.script.index("function queueEditUntilEngineAvailable()"):
            self.script.index("function resetQueuedEditUi()", self.script.index("function queueEditUntilEngineAvailable()"))
        ]
        self.assertNotIn("setProcessingState(true", queue_flow)
        self.assertIn('!(imageLoaded && (modelReady || modelLoading))', self.script)
        apply_buttons = self.script[
            self.script.index("function updateActionButtons()"):
            self.script.index("document.getElementById(\"fileInput\")", self.script.index("function updateActionButtons()"))
        ]
        apply_disable = apply_buttons[
            apply_buttons.index('document.getElementById("applyBtn").disabled'):
            apply_buttons.index('updateRenderCountControls()', apply_buttons.index('document.getElementById("applyBtn").disabled'))
        ]
        self.assertNotIn("modelsRestoring", apply_disable)
        self.assertIn("data.models_restoring", self.script)

    def test_render_indicator_is_translucent_and_movable(self):
        self.assertIn('id="processingOverlayDragHandle"', self.html)
        self.assertIn("background: rgba(24, 26, 32, 0.74);", self.styles)
        self.assertIn("backdrop-filter: blur(10px);", self.styles)
        self.assertIn("function initialiseProcessingOverlayDrag()", self.script)
        self.assertIn('handle.addEventListener("pointermove"', self.script)
        self.assertIn('handle.addEventListener("keydown"', self.script)
        self.assertIn("window.addEventListener(\"resize\", keepProcessingOverlayInViewport)", self.script)

    def test_empty_mask_and_resize_accessibility_contracts(self):
        self.assertIn("maskHasPixels()", self.script)
        self.assertNotIn("window.confirm", self.script)
        self.assertIn("ResizeObserver", self.script)
        self.assertIn(":focus-visible", self.styles)
        self.assertNotIn("compEl.innerHTML", self.script)

    def test_index_loads_external_assets(self):
        self.assertIn('href="/styles.css"', self.html)
        for module in SCRIPT_MODULES:
            self.assertIn(f'src="/{module}"', self.html)
        self.assertLess(len(SCRIPT.read_text(encoding="utf-8")), 70000)
        self.assertNotIn('id="modelBadge"', self.html)
        self.assertNotIn('getElementById("modelBadge")', self.script)

    def test_hardware_status_is_compact_and_web_service_name_is_conditional(self):
        self.assertIn('id="appVersion"', self.html)
        self.assertIn("data.app_version", self.script)
        self.assertIn('"app_version": updater.current_version()', Path(ROOT / "backend" / "server.py").read_text(encoding="utf-8"))
        self.assertIn('id="hardwareBadge"', self.html)
        self.assertIn('id="gpuBadge"', self.html)
        self.assertIn('id="vramBadge"', self.html)
        self.assertIn('id="computerBadge" hidden', self.html)
        self.assertIn("computerBadge.hidden = !data.web_service;", self.script)
        self.assertIn('`Serveur : ${data.in_docker ? "(docker)" :', self.script)
        self.assertNotIn("`PC : ", self.script)
        self.assertIn(".hardware-badge {", self.styles)

    def test_update_runs_non_blocking_and_does_not_restart_automatically(self):
        install_start = self.script.index("async function installUpdateFromPopup()")
        poll_start = self.script.index("async function pollStatus()", install_start)
        update_flow = self.script[install_start:poll_start]
        self.assertIn('await api("/api/update/install"', update_flow)
        self.assertIn("closeUpdatePopup()", update_flow)
        self.assertNotIn('"/api/update/restart"', update_flow)
        self.assertIn("updateInProgress", self.script)
        self.assertIn("updatePendingRestart", self.script)
        self.assertIn("start_download_and_apply", Path(ROOT / "backend" / "server.py").read_text(encoding="utf-8"))

    def test_prompt_editor_expands_collapses_and_preserves_json_workflows(self):
        self.assertIn('id="promptEditorShell"', self.html)
        self.assertIn('id="collapsePromptBtn"', self.html)
        self.assertIn('<textarea\n          id="promptInput"', self.html)
        self.assertIn('data-action="runPromptEnhancement"', self.html)
        self.assertIn('data-args=\'["detailed"]\'', self.html)
        self.assertIn('data-args=\'["json"]\'', self.html)
        self.assertIn("height: min(66.67vh", self.styles)
        self.assertIn("function expandPromptEditor()", self.script)
        self.assertIn("function collapsePromptEditor()", self.script)
        self.assertIn("function formatPromptJson()", self.script)
        self.assertIn('event.ctrlKey || event.metaKey', self.script)
        self.assertIn('(mode === "json" ||', self.script)
        self.assertIn('mode === "json" && !imageLoaded', self.script)
        self.assertIn('rows="3"', self.html)
        self.assertIn('id="promptEditorResizer"', self.html)
        self.assertIn('role="separator"', self.html)
        self.assertIn("function setPromptInputHeight(nextHeight)", self.script)
        self.assertIn('addEventListener("pointermove"', self.script)
        self.assertIn('addEventListener("keydown"', self.script)
        self.assertIn("--prompt-input-height", self.styles)

    def test_mobile_toolbar_keeps_header_and_prompt_actions_compact(self):
        mobile_start = self.styles.index("@media (max-width: 760px)")
        mobile_end = self.styles.index("@media (max-width: 480px)", mobile_start)
        mobile_styles = self.styles[mobile_start:mobile_end]
        self.assertIn("body { height: 100dvh; }", mobile_styles)
        self.assertIn("header {", mobile_styles)
        self.assertIn("height: 54px;", mobile_styles)
        self.assertIn("flex-wrap: nowrap;", mobile_styles)
        self.assertIn(".telemetry-strip { display: none; }", mobile_styles)
        self.assertIn("overflow-x: auto;", mobile_styles)
        self.assertIn("#promptHelperBtn {", mobile_styles)
        self.assertIn("font-size: 0;", mobile_styles)
        self.assertIn("bottom: 58px;", mobile_styles)
        self.assertIn("calc(7px + env(safe-area-inset-bottom))", mobile_styles)
        self.assertIn("min-height: 0;", self.styles)
        self.assertIn("flex: 0 0 auto;", self.styles)

    def test_applying_enhanced_prompt_keeps_editor_open_and_resets_result(self):
        start = self.script.index("function applyEnhancedPrompt(runAfter = false)")
        end = self.script.index("function cancelPromptEnhancement()", start)
        apply_flow = self.script[start:end]
        self.assertIn("cancelPromptEnhancement()", apply_flow)
        self.assertNotIn('shell.classList.add("expanded")', apply_flow)
        self.assertNotIn("initialisePromptResizer()", apply_flow)

    def test_prompt_window_has_top_apply_history_and_processing_guard(self):
        self.assertIn('id="promptHeaderApplyBtn"', self.html)
        self.assertIn('id="promptPresetSelect"', self.html)
        self.assertIn('id="promptAutoEnhance" checked', self.html)
        self.assertIn("headerApplyButton.disabled", self.script)
        expand_start = self.script.index("function expandPromptEditor()")
        expand_end = self.script.index("function collapsePromptEditor()", expand_start)
        expand_flow = self.script[expand_start:expand_end]
        self.assertIn("if (typeof isProcessing !== \"undefined\" && isProcessing) return;", expand_flow)

    def test_processing_state_collapses_prompt_editor(self):
        start = self.script.index("function setProcessingState(active")
        end = self.script.index("async function sendImageApi(", start)
        processing_flow = self.script[start:end]
        active_start = processing_flow.index("if (nextActive")
        active_flow = processing_flow[active_start:]
        self.assertIn("collapsePromptEditor()", active_flow)
        self.assertIn('if (el.id === "collapsePromptBtn") return;', processing_flow)

    def test_prompt_auto_enhancement_defaults_on_and_precedes_edit(self):
        self.assertIn('id="promptAutoEnhance" checked', self.html)
        start = self.script.index("async function runEdit()")
        end = self.script.index("async function cancelHQEdit()", start)
        edit_flow = self.script[start:end]
        enhancement = edit_flow.index(
            'const autoEnhancePrompt = document.getElementById("promptAutoEnhance").checked;'
        )
        self.assertIn("&& autoEnhancePrompt", edit_flow)
        self.assertIn(
            "prompt_condense: autoEnhancePrompt && s.prompt_condense,",
            edit_flow,
        )
        render = edit_flow.index('sendImageApi("/api/edit"', enhancement)
        self.assertLess(enhancement, render)
        self.assertIn(
            'requestPromptEnhancement(promptText, "detailed", useImage)',
            edit_flow
        )
        self.assertIn("document.getElementById(\"promptInput\").value = enhancedPrompt;", edit_flow)

    def test_prompt_processing_completion_does_not_refocus_editor(self):
        start = self.script.index("async function runPromptEnhancement(mode)")
        end = self.script.index("function applyEnhancedPrompt(runAfter = false)", start)
        enhancement_flow = self.script[start:end]
        finally_start = enhancement_flow.rindex("} finally {")
        finally_flow = enhancement_flow[finally_start:]
        self.assertNotIn('document.getElementById("promptInput").focus()', finally_flow)
        self.assertNotIn("expandPromptEditor()", enhancement_flow)
        self.assertIn("collapsePromptEditor()", enhancement_flow)
        self.assertIn("revealPromptEnhancement()", finally_flow)

    def test_prompt_enhancement_result_reopens_without_focusing(self):
        start = self.script.index("function revealPromptEnhancement()")
        end = self.script.index("function togglePromptEditor()", start)
        reveal_flow = self.script[start:end]
        self.assertIn('shell.classList.add("expanded")', reveal_flow)
        self.assertNotIn(".focus()", reveal_flow)
        self.assertIn("requestAnimationFrame(initialisePromptResizer)", reveal_flow)

    def test_mask_tools_and_binary_save_contract(self):
        self.assertNotIn("fillMaskBtn", self.source)
        self.assertNotIn("dilateMaskBtn", self.source)
        self.assertNotIn("erodeMaskBtn", self.source)
        self.assertLess(self.html.index("</main>"), self.html.index('id="maskToolbar"'))
        self.assertIn('id="saveMaskBtn"', self.html)
        self.assertIn("function saveMask()", self.script)
        self.assertIn("createBinaryMaskCanvas()", self.script)
        self.assertIn("const useAlpha = transparentPixels > 0 && opaquePixels > 0;", self.script)
        self.assertIn("#maskCanvas.lasso-mode { cursor: crosshair; }", self.styles)
        self.assertIn("contentShell.getBoundingClientRect()", self.script)
        self.assertIn("left: 0;\n      bottom: 14px;", self.styles)

    def test_image_canvas_keeps_a_visible_system_cursor(self):
        self.assertIsNone(
            re.search(r"#maskCanvas\s*\{[^}]*cursor:\s*none", self.styles)
        )
        self.assertRegex(
            self.styles,
            r"#maskCanvas\s*\{[^}]*cursor:\s*crosshair"
        )

    def test_tiled_progress_is_drawn_on_zoomable_image_canvas(self):
        self.assertIn('id="progressCanvas"', self.html)
        self.assertIn('id="procTileProgress"', self.html)
        self.assertIn(
            "startTileProgressPolling(payload.progress_id, renderSourceVersionId)",
            self.script
        )
        self.assertIn("data.vhr_global_b64", self.script)
        self.assertIn("vhr_global_size", self.script)
        self.assertIn("history_size", self.script)
        self.assertIn("sizeMeta", self.script)
        self.assertIn("VHR global", self.script)
        self.assertIn('event.kind === "mask_proposals"', self.script)
        self.assertIn('"/api/edit/mask-approval"', self.script)
        self.assertIn("approveVhrMask", self.script)
        self.assertIn('"/api/edit/progress?progress_id="', self.script)
        self.assertIn("progressCtx.drawImage(", self.script)
        self.assertIn("progressCanvas.classList.add(\"active\")", self.script)
        self.assertIn("#progressCanvas", self.styles)
        self.assertIn("pointer-events: none", self.styles)
        self.assertIn('event.kind === "stage"', self.script)
        self.assertIn("VHR 1/4", self.script)
        self.assertIn("tileProgressStageImage", self.script)
        self.assertIn("VHR 4/4", self.script)

    def test_versions_can_be_browsed_while_render_tiles_follow_the_source(self):
        versions_start = self.script.index("async function selectVersion(")
        versions_end = self.script.index("function deleteVersion(", versions_start)
        selection_flow = self.script[versions_start:versions_end]
        self.assertNotIn("if (isProcessing", selection_flow)
        self.assertIn("if (!isProcessing) await pushHistory();", selection_flow)
        self.assertIn("redrawTileProgress();", selection_flow)

        progress_start = self.script.index("function redrawTileProgress()")
        progress_end = self.script.index("async function applyTileProgressEvent(", progress_start)
        redraw_flow = self.script[progress_start:progress_end]
        self.assertIn("tileProgressSourceVersionId", redraw_flow)
        self.assertIn("activeVersionId !== tileProgressSourceVersionId", redraw_flow)
        self.assertIn('progressCanvas.classList.remove("active")', redraw_flow)

    def test_rectangle_mask_selection_tool_is_exposed_and_draws_a_rectangle(self):
        self.assertIn('id="rectangleBtn"', self.html)
        self.assertIn('data-args=\'["rectangle"]\'', self.html)
        self.assertIn('mode === "rectangle"', self.script)
        self.assertIn("updateSelectionRectangle()", self.script)
        self.assertIn("maskCtx.fillRect(left, top, width, height)", self.script)

    def test_resolution_selection_happens_during_large_image_import(self):
        handle_file = self.script.index("async function handleFile(file)")
        workspace_commit = self.script.index("versions = [", handle_file)
        helper = self.script.index("async function prepareImportedImageResolution")
        estimate = self.script.index(
            '"/api/edit/estimate-resolution-metadata"', helper
        )
        decision = self.script.index("await askImageResolution", helper)
        helper_call = self.script.index("prepareImportedImageResolution(", handle_file)
        self.assertLess(helper_call, workspace_commit)
        self.assertLess(estimate, decision)
        self.assertNotIn("canvasToBlob(probeCanvas)", self.script[helper:decision])
        self.assertNotIn("sendImageApi(", self.script[helper:decision])
        for setting_id in (
            "optNativeWorkMp",
            "optResolutionPolicy",
            "optImageLoadTilePolicy",
        ):
            self.assertIn(f'id="{setting_id}"', self.html)
        self.assertIn("documentSourceSize", self.script)
        self.assertIn("documentWorkSize", self.script)
        self.assertIn("documentResolutionPolicy", self.script)
        self.assertIn("image.width * image.height > 1_000_000", self.script)
        self.assertIn('id="resolutionSlider"', self.html)
        self.assertIn("resolutionDimensionsForPixels", self.script)

    def test_low_vram_settings_and_telemetry_are_fully_exposed(self):
        for setting_id in (
            "optLowVramEnabled",
            "optLowVramProfile",
            "optWorkingVram",
            "optVramCoefficient",
            "optPinnedMemory",
            "optPinnedPercent",
            "optQuantization",
            "optPrefetchBlocks",
            "optBlockStreaming",
            "optAsyncPrefetch",
            "optPreserveSensitive",
            "optRecordStream",
        ):
            self.assertIn(f'id="{setting_id}"', self.html)
        for telemetry_id in (
            "telLowVram",
            "telLowVramBudget",
            "telLowVramWeights",
            "telLowVramStreaming",
            "telLowVramPhase",
        ):
            self.assertIn(f'id="{telemetry_id}"', self.html)
        self.assertIn("low_vram_enabled", self.script)
        self.assertIn("working_vram_mb", self.script)

    def test_completion_sound_is_configurable_and_played_after_success(self):
        self.assertIn('id="optCompletionSound"', self.html)
        self.assertIn("completion_sound", self.script)
        self.assertIn('new Audio("/lampyre_fin_traitement.wav")', self.script)
        self.assertIn("playCompletionSound(s.completion_sound)", self.script)
        success = self.script.index("playCompletionSound(s.completion_sound)")
        failure = self.script.index("} catch (err) {", success)
        self.assertLess(success, failure)

    def test_global_then_hr_edit_controls_are_exposed_without_inline_logic(self):
        for setting_id in (
            "optEditMode",
            "optHRAuto",
            "optHRAutoThreshold",
            "optHRGlobalSide",
            "optHRDiffThreshold",
            "optHRDilation",
            "optHRFeather",
            "optHRTileCoverage",
            "optPromptCondense",
        ):
            self.assertIn(f'id="{setting_id}"', self.html)
        for value in ("standard", "tiles", "global_then_hr_tiles"):
            self.assertIn(f'value="{value}"', self.html)
        for setting in (
            "hr_auto_enabled",
            "hr_global_max_side",
            "hr_diff_threshold",
            "hr_dilation_px",
            "hr_feather_px",
            "hr_tile_min_coverage",
            "prompt_condense",
        ):
            self.assertIn(setting, self.script)

    def test_header_mask_mode_button_cycles_and_is_sent_per_edit(self):
        header = self.html[self.html.index("<header>"):self.html.index("</header>")]
        self.assertIn('id="maskModeBtn"', header)
        self.assertIn('data-action="cycleMaskMode"', header)
        self.assertIn(">Masque AUTO<", header)
        self.assertIn('MASK_MODES = ["auto", "semi_auto", "manual"]', self.script)
        for label in ("Masque Semi-Auto", "Masque Manuel"):
            self.assertIn(label, self.script)
        self.assertIn("mask_mode: maskMode", self.script)
        self.assertIn("createEmptyMaskCanvas()", self.script)
        self.assertIn("body:not(.mask-manual) #maskToolbar { display: none; }", self.styles)
        self.assertNotIn("optHRMaskAuto", self.source)

    def test_resolution_modal_uses_a_slider_and_explains_compute_time(self):
        self.assertIn("Choisir la résolution de l’image", self.source)
        self.assertIn('id="resolutionSlider"', self.source)
        self.assertIn("1 Mp", self.source)
        self.assertIn("La résolution affecte le temps de calcul", self.source)
        self.assertIn("sauf si vous ne travaillez que sur une partie de l’image", self.source)
        self.assertNotIn('data-action="chooseResolutionMode"', self.source)

    def test_upscale_button_and_modal_contract(self):
        self.assertIn('id="upscaleBtn"', self.html)
        self.assertIn('data-action="openUpscaleModal"', self.html)
        self.assertIn('id="upscaleModal"', self.html)
        self.assertIn('id="upscaleFactorSlider"', self.html)
        self.assertIn('min="2" max="4" step="2"', self.html)
        self.assertIn('id="upscaleCurrentSize"', self.html)
        self.assertIn('id="upscaleTargetSize"', self.html)
        self.assertIn('id="upscaleFactorLabel"', self.html)
        self.assertIn("kandinsky-image-sr", self.html)
        self.assertIn("function openUpscaleModal(", self.script)
        self.assertIn("function closeUpscaleModal(", self.script)
        self.assertIn("function confirmUpscaleImage(", self.script)
        self.assertIn("function updateUpscaleSelection(", self.script)
        self.assertIn('"/api/upscale"', self.script)

    def test_english_static_translations_cover_visible_controls(self):
        required_translations = (
            "Activer le gestionnaire Low-VRAM modulaire",
            "Profil Low-VRAM",
            "Coefficient de sécurité VRAM",
            "Budget sûr / working",
            "Options Low-VRAM avancées",
            "Mémoire hôte pinnée",
            "Quantification transformer",
            "Streaming des blocs DiT",
            "Préchargement asynchrone",
            "Préserver les couches sensibles",
            "Guidance scale",
        )
        i18n = (ROOT / "frontend" / "i18n.js").read_text(encoding="utf-8")
        for french in required_translations:
            self.assertIn(f'["{french}",', i18n)


if __name__ == "__main__":
    unittest.main()
