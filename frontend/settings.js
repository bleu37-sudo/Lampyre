function applySettingsToForm(s) {
      if (!s) return;
      document.getElementById("optPromptEncoder").value = s.prompt_encoder || "qwen3-vl";
      document.getElementById("optVramProfile").value = s.vram_profile || "auto";
      document.getElementById("optNativeWorkMp").value = s.native_work_mp == null ? 1.0 : s.native_work_mp;
      document.getElementById("optResolutionPolicy").value = s.resolution_policy || "ask";
      document.getElementById("optImageLoadTilePolicy").value = s.image_load_tile_policy || "ask";
      document.getElementById("optMaxSide").value = String(s.max_edit_side == null ? 0 : s.max_edit_side);
      document.getElementById("optEditMode").value =
        s.edit_mode || (s.hq_mode ? "tiles" : "standard");
      document.getElementById("optHQTileSide").value = String(s.hq_tile_side == null ? 0 : s.hq_tile_side);
      document.getElementById("optHQOverlap").value = String(s.hq_overlap_px == null ? 96 : s.hq_overlap_px);
      document.getElementById("optHQFallback").checked = s.hq_fallback_to_current !== false;
      document.getElementById("optHRAuto").checked = Boolean(s.hr_auto_enabled);
      document.getElementById("optPromptCondense").checked = s.prompt_condense !== false;
      document.getElementById("optHRAutoThreshold").value = s.hr_auto_threshold_mp == null ? 16 : s.hr_auto_threshold_mp;
      document.getElementById("optHRGlobalSide").value = s.hr_global_max_side == null ? 1024 : s.hr_global_max_side;
      document.getElementById("optHRDiffThreshold").value = s.hr_diff_threshold == null ? 24 : s.hr_diff_threshold;
      document.getElementById("optHRDilation").value = s.hr_dilation_px == null ? 16 : s.hr_dilation_px;
      document.getElementById("optHRFeather").value = s.hr_feather_px == null ? 20 : s.hr_feather_px;
      document.getElementById("optHRTileCoverage").value = Math.round((s.hr_tile_min_coverage == null ? 0.01 : s.hr_tile_min_coverage) * 1000) / 10;
      document.getElementById("optCropPadding").value = s.crop_padding == null ? 64 : s.crop_padding;
      document.getElementById("optFeather").value = s.feather_px == null ? 12 : s.feather_px;
      document.getElementById("optSteps").value = s.steps == null ? 4 : s.steps;
      document.getElementById("optCfg").value = s.guidance_scale == null ? 1.0 : s.guidance_scale;
      document.getElementById("optSeed").value = s.seed == null ? "" : s.seed;
      document.getElementById("optAutoUnload").checked = Boolean(s.auto_unload_idle);
      document.getElementById("optCompletionSound").checked = s.completion_sound !== false;
      document.getElementById("optLowVramEnabled").checked = Boolean(s.low_vram_enabled);
      document.getElementById("optLowVramProfile").value = s.low_vram_profile || "auto";
      document.getElementById("optWorkingVram").value = s.working_vram_mb == null ? 1536 : s.working_vram_mb;
      document.getElementById("optVramCoefficient").value = s.vram_safety_coefficient == null ? 0.85 : s.vram_safety_coefficient;
      document.getElementById("optPinnedMemory").value = s.pinned_memory || "partial";
      document.getElementById("optPinnedPercent").value = Math.round((s.perc_reserved_mem_max == null ? 0.4 : s.perc_reserved_mem_max) * 100);
      document.getElementById("optQuantization").value = s.transformer_quantization || "none";
      document.getElementById("optSmallVramOptimizations").checked =
        s.small_vram_optimizations !== "off";
      document.getElementById("optTransformerWeightFormat").value =
        s.transformer_weight_format || "auto";
      document.getElementById("optModelVariant").value = s.model_variant || "official";
      document.getElementById("optNf4Cache").checked = s.transformer_nf4_cache !== "off";
      document.getElementById("optTransformerPinning").value =
        s.transformer_pinning || "auto";
      document.getElementById("optTransformerPlacement").value =
        s.transformer_placement || "auto";
      document.getElementById("optPrefetchBlocks").value = s.prefetch_blocks == null ? 1 : s.prefetch_blocks;
      document.getElementById("optBlockStreaming").checked = s.block_streaming !== false;
      document.getElementById("optAsyncPrefetch").checked = s.async_prefetch !== false;
      document.getElementById("optPreserveSensitive").checked = s.preserve_sensitive_layers !== false;
      document.getElementById("optRecordStream").checked = Boolean(s.record_stream);
    }

    function readSettingsFromForm() {
      const seedRaw = document.getElementById("optSeed").value.trim();
      const editMode = document.getElementById("optEditMode").value;
      return {
        prompt_encoder: document.getElementById("optPromptEncoder").value,
        vram_profile: document.getElementById("optVramProfile").value,
        native_work_mp: Number(document.getElementById("optNativeWorkMp").value || 1.0),
        resolution_policy: document.getElementById("optResolutionPolicy").value,
        image_load_tile_policy: document.getElementById("optImageLoadTilePolicy").value,
        max_edit_side: Number(document.getElementById("optMaxSide").value || 0),
        edit_mode: editMode,
        hq_mode: editMode === "tiles",
        hq_tile_side: Number(document.getElementById("optHQTileSide").value || 0),
        hq_overlap_px: Number(document.getElementById("optHQOverlap").value || 96),
        hq_tile_batch_size: 1,
        hq_fallback_to_current: document.getElementById("optHQFallback").checked,
        hr_auto_enabled: document.getElementById("optHRAuto").checked,
        prompt_condense: document.getElementById("optPromptCondense").checked,
        hr_auto_threshold_mp: Number(document.getElementById("optHRAutoThreshold").value || 16),
        hr_global_max_side: Number(document.getElementById("optHRGlobalSide").value || 1024),
        hr_diff_threshold: Number(document.getElementById("optHRDiffThreshold").value || 24),
        hr_dilation_px: Number(document.getElementById("optHRDilation").value || 0),
        hr_feather_px: Number(document.getElementById("optHRFeather").value || 0),
        hr_tile_min_coverage: Number(document.getElementById("optHRTileCoverage").value || 0) / 100,
        crop_padding: Number(document.getElementById("optCropPadding").value || 64),
        feather_px: Number(document.getElementById("optFeather").value || 12),
        steps: Number(document.getElementById("optSteps").value || 4),
        guidance_scale: Number(document.getElementById("optCfg").value || 1.0),
        seed: seedRaw === "" ? null : Number(seedRaw),
        auto_unload_idle: document.getElementById("optAutoUnload").checked,
        completion_sound: document.getElementById("optCompletionSound").checked,
        low_vram_enabled: document.getElementById("optLowVramEnabled").checked,
        low_vram_profile: document.getElementById("optLowVramProfile").value,
        low_vram_profile_override: "auto",
        working_vram_mb: Number(document.getElementById("optWorkingVram").value || 0),
        vram_safety_coefficient: Number(document.getElementById("optVramCoefficient").value || 0.85),
        pinned_memory: document.getElementById("optPinnedMemory").value,
        partial_pinning: document.getElementById("optPinnedMemory").value === "partial",
        smart_pinning: true,
        perc_reserved_mem_max: Number(document.getElementById("optPinnedPercent").value || 40) / 100,
        transformer_quantization: document.getElementById("optQuantization").value,
        quantization_mode: "none",
        small_vram_optimizations: document.getElementById("optSmallVramOptimizations").checked ? "auto" : "off",
        transformer_weight_format: document.getElementById("optTransformerWeightFormat").value,
        model_variant: document.getElementById("optModelVariant").value,
        transformer_nf4_cache: document.getElementById("optNf4Cache").checked ? "auto" : "off",
        transformer_pinning: document.getElementById("optTransformerPinning").value,
        transformer_placement: document.getElementById("optTransformerPlacement").value,
        prefetch_blocks: Number(document.getElementById("optPrefetchBlocks").value || 0),
        block_streaming: document.getElementById("optBlockStreaming").checked,
        async_prefetch: document.getElementById("optAsyncPrefetch").checked,
        preserve_sensitive_layers: document.getElementById("optPreserveSensitive").checked,
        record_stream: document.getElementById("optRecordStream").checked,
      };
    }

    function renderTelemetry(t) {
      if (!t) return;
      const hardwareBadge = document.getElementById("hardwareBadge");
      const vramBadge = document.getElementById("vramBadge");

      if (t.vram_total_mb > 0) {
        const usedApprox = Math.max(0, t.vram_total_mb - t.vram_free_mb);
        const pct = Math.min(100, Math.round((usedApprox / t.vram_total_mb) * 100));
        const memoryUnit = tr("GB", "Go");
        vramBadge.textContent = `VRAM: ${(t.vram_free_mb / 1024).toFixed(1)} / ${(t.vram_total_mb / 1024).toFixed(1)} ${memoryUnit} ${tr("free", "libres")}`;
        hardwareBadge.className = t.vram_free_mb < 1200
          ? "hardware-badge badge warn"
          : "hardware-badge badge ok";
        document.getElementById("vramBarFill").style.width = `${pct}%`;
        document.getElementById("telVramDetail").textContent =
          `${tr("Allocated", "Alloc.")} ${t.vram_allocated_mb} ${tr("MB", "Mo")} | ${tr("Free", "Libre")} ${t.vram_free_mb} ${tr("MB", "Mo")}`;
      } else {
        vramBadge.textContent = "VRAM : CPU / N/A";
        hardwareBadge.className = "hardware-badge badge";
        document.getElementById("vramBarFill").style.width = "0%";
        document.getElementById("telVramDetail").textContent = tr("CPU mode", "Mode CPU");
      }

      document.getElementById("telPipeline").textContent = t.pipeline_class || "--";
      document.getElementById("telDtype").textContent = t.dtype || "--";
      document.getElementById("telOffload").textContent = t.offload_mode || "--";
      document.getElementById("telProfile").textContent = (t.active_profile || "auto").toUpperCase();
      const pcie = t.pcie_link;
      document.getElementById("telPcie").textContent = pcie
        ? `Gen ${pcie.current_gen} x${pcie.current_width} / max Gen ${pcie.max_gen} x${pcie.max_width}`
        : "--";
      document.getElementById("telWeightFormat").textContent =
        `${t.transformer_weight_format_applied || "native"} / ${t.transformer_placement_applied || "stream"}`;
      document.getElementById("telMaxSide").textContent =
        `${t.effective_max_edit_side || 768} px` +
        (t.effective_hq_tile_side
          ? ` / ${tr("Tiles", "Tuiles")} ${t.effective_hq_tile_side}px ${t.hq_tile_mode === "auto" ? "(auto)" : tr("(manual)", "(manuel)")}`
          : "");
      document.getElementById("telRegion").textContent = t.last_edit_region || tr("None", "Aucune");
      const hq = t.last_hq_stats;
      document.getElementById("telHQ").textContent = hq
        ? hq.cancelled
          ? tr("Cancelled", "Annulé")
          : hq.fallback
            ? `Fallback (${(hq.attempts || []).join("→")} px)`
            : `${hq.active_tiles || 0} ${tr("tile(s)", "tuile(s)")} • ${hq.tile_side || "--"} px`
        : tr("Inactive", "Inactif");
      document.getElementById("telTime").textContent =
        t.last_inference_ms != null ? `${(t.last_inference_ms / 1000).toFixed(1)} s` : "--";
      document.getElementById("telPeakVram").textContent =
        t.last_peak_vram_mb != null ? `${t.last_peak_vram_mb} ${tr("MB", "Mo")}` : "--";

      const lowVram = t.low_vram || { enabled: false };
      document.getElementById("telLowVram").textContent = lowVram.enabled
        ? `${lowVram.profile?.index ?? "--"} — ${lowVram.profile?.name || "--"}`
        : tr("No", "Non");
      const budget = lowVram.budget || {};
      document.getElementById("telLowVramBudget").textContent = lowVram.enabled
        ? `${budget.safe_vram_mb ?? "--"} / ${budget.working_vram_mb ?? "--"} Mo`
        : "--";
      const stream = lowVram.block_streaming || {};
      document.getElementById("telLowVramWeights").textContent = lowVram.enabled
        ? `${budget.weight_budget_mb ?? "--"} / ${(stream.pinned_ram_mb ?? 0).toFixed(1)} Mo`
        : "--";
      document.getElementById("telLowVramStreaming").textContent = lowVram.enabled
        ? `${stream.active ? tr("Active", "Actif") : lowVram.strategy} / ${stream.blocks ?? 0} blocs`
        : "--";
      document.getElementById("telLowVramPhase").textContent = lowVram.latest_memory
        ? `${lowVram.latest_memory.phase} • ${lowVram.latest_memory.detail}`
        : (lowVram.current_phase || "--");

      const compEl = document.getElementById("telComponents");
      if (Array.isArray(t.components) && t.components.length > 0) {
        compEl.replaceChildren();
        for (const component of t.components) {
          const row = document.createElement("div");
          row.className = "comp-item";
          const name = document.createElement("span");
          name.textContent = `${component.name} (${component.device})`;
          const size = document.createElement("span");
          size.textContent = `${component.size_mb} ${tr("MB", "Mo")}`;
          row.append(name, size);
          compEl.appendChild(row);
        }
      } else {
        compEl.textContent = t.loaded
          ? tr("Components managed by the pipeline.", "Composants gérés par le pipeline.")
          : tr("Model not loaded.", "Modèle non chargé.");
      }
    }

    async function saveSettings(reloadModel) {
      if (isProcessing) return;
      const s = readSettingsFromForm();
      try {
        const data = await api("/api/settings", {
          method: "POST",
          body: { settings: s, reload_model: reloadModel },
        });
        if (data && !(data instanceof Blob) && data.telemetry) renderTelemetry(data.telemetry);
        if (reloadModel) {
          modelReady = false;
          updateActionButtons();
          const splash = document.getElementById("splashScreen");
          splash.classList.add("compact");
          splash.style.display = "flex";
          document.getElementById("splashSpinner").style.display = "block";
          document.getElementById("splashTitle").textContent = tr("Reloading the model...", "Rechargement du modèle...");
          document.getElementById("splashMsg").textContent = tr("You can keep preparing your edit.", "Vous pouvez continuer à préparer votre retouche.");
        } else {
          showToast(tr("Settings saved.", "Réglages enregistrés."), "ok");
        }
      } catch (e) {
        showToast(tr("Settings error: ", "Erreur réglages : ") + e.message, "err");
      }
    }

    async function flushVramNow() {
      if (isProcessing) return;
      try {
        const data = await api("/api/flush-vram", { method: "POST" });
        if (data.telemetry) renderTelemetry(data.telemetry);
        showToast(tr("VRAM cache cleared.", "Cache VRAM libéré."), "ok");
      } catch (error) {
        showToast(tr("Unable to free VRAM: ", "Impossible de libérer la VRAM : ") + error.message, "err");
      }
    }

    const MASK_MODES = ["auto", "semi_auto", "manual"];
    let maskMode = "auto";

    function updateMaskModeUi() {
      const button = document.getElementById("maskModeBtn");
      const labels = {
        auto: tr("AUTO Mask", "Masque AUTO"),
        semi_auto: tr("Semi-Auto Mask", "Masque Semi-Auto"),
        manual: tr("Manual Mask", "Masque Manuel"),
      };
      const titles = {
        auto: tr(
          "The edited area is detected and chosen automatically. Click for Semi-Auto.",
          "La zone retouchée est détectée et choisie automatiquement. Cliquez pour Semi-Auto."
        ),
        semi_auto: tr(
          "The detected masks are proposed for validation. Click for Manual.",
          "Les masques détectés sont proposés pour validation. Cliquez pour Manuel."
        ),
        manual: tr(
          "Paint the mask yourself with the mask tools. Click for AUTO.",
          "Peignez vous-même le masque avec les outils de masque. Cliquez pour AUTO."
        ),
      };
      button.textContent = labels[maskMode];
      button.title = titles[maskMode];
      button.dataset.maskMode = maskMode;
      button.classList.toggle("active", maskMode === "auto");
      button.setAttribute("aria-pressed", maskMode === "auto" ? "true" : "false");
      document.body.classList.toggle("mask-manual", maskMode === "manual");
    }

    function cycleMaskMode() {
      if (isProcessing) return;
      maskMode = MASK_MODES[(MASK_MODES.indexOf(maskMode) + 1) % MASK_MODES.length];
      if (maskMode !== "manual") {
        drawing = false;
        lassoPoints = [];
        rectangleStart = null;
        rectangleEnd = null;
        brushCursor.style.display = "none";
        document.getElementById("selectionRectangle").style.display = "none";
      }
      updateMaskModeUi();
    }

    function createEmptyMaskCanvas() {
      const tmp = document.createElement("canvas");
      tmp.width = maskCanvas.width;
      tmp.height = maskCanvas.height;
      const tCtx = tmp.getContext("2d");
      tCtx.fillStyle = "#000000";
      tCtx.fillRect(0, 0, tmp.width, tmp.height);
      return tmp;
    }
