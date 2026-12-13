function applySettingsToForm(s) {
      if (!s) return;
      document.getElementById("optPromptEncoder").value = s.prompt_encoder || "qwen3-vl";
      document.getElementById("optVramProfile").value = s.vram_profile || "auto";
      document.getElementById("optMaxSide").value = String(s.max_edit_side == null ? 0 : s.max_edit_side);
      document.getElementById("optFullResolution").checked = Boolean(s.hq_mode);
      document.getElementById("optHQTileSide").value = String(s.hq_tile_side == null ? 0 : s.hq_tile_side);
      document.getElementById("optHQOverlap").value = String(s.hq_overlap_px == null ? 96 : s.hq_overlap_px);
      document.getElementById("optHQFallback").checked = s.hq_fallback_to_current !== false;
      document.getElementById("optCropPadding").value = s.crop_padding == null ? 64 : s.crop_padding;
      document.getElementById("optFeather").value = s.feather_px == null ? 12 : s.feather_px;
      document.getElementById("optSteps").value = s.steps == null ? 4 : s.steps;
      document.getElementById("optCfg").value = s.guidance_scale == null ? 1.0 : s.guidance_scale;
      document.getElementById("optSeed").value = s.seed == null ? "" : s.seed;
      document.getElementById("optAutoUnload").checked = Boolean(s.auto_unload_idle);
    }

    function readSettingsFromForm() {
      const seedRaw = document.getElementById("optSeed").value.trim();
      return {
        prompt_encoder: document.getElementById("optPromptEncoder").value,
        vram_profile: document.getElementById("optVramProfile").value,
        max_edit_side: Number(document.getElementById("optMaxSide").value || 0),
        hq_mode: document.getElementById("optFullResolution").checked,
        hq_tile_side: Number(document.getElementById("optHQTileSide").value || 0),
        hq_overlap_px: Number(document.getElementById("optHQOverlap").value || 96),
        hq_tile_batch_size: 1,
        hq_fallback_to_current: document.getElementById("optHQFallback").checked,
        crop_padding: Number(document.getElementById("optCropPadding").value || 64),
        feather_px: Number(document.getElementById("optFeather").value || 12),
        steps: Number(document.getElementById("optSteps").value || 4),
        guidance_scale: Number(document.getElementById("optCfg").value || 1.0),
        seed: seedRaw === "" ? null : Number(seedRaw),
        auto_unload_idle: document.getElementById("optAutoUnload").checked,
      };
    }

    function renderTelemetry(t) {
      if (!t) return;
      const vramBadge = document.getElementById("vramBadge");
      const modelBadge = document.getElementById("modelBadge");

      if (t.vram_total_mb > 0) {
        const usedApprox = Math.max(0, t.vram_total_mb - t.vram_free_mb);
        const pct = Math.min(100, Math.round((usedApprox / t.vram_total_mb) * 100));
        const memoryUnit = tr("GB", "Go");
        vramBadge.textContent = `VRAM: ${(t.vram_free_mb / 1024).toFixed(1)} / ${(t.vram_total_mb / 1024).toFixed(1)} ${memoryUnit} ${tr("free", "libres")}`;
        vramBadge.className = t.vram_free_mb < 1200 ? "badge warn" : "badge ok";
        document.getElementById("vramBarFill").style.width = `${pct}%`;
        document.getElementById("telVramDetail").textContent =
          `${tr("Allocated", "Alloc.")} ${t.vram_allocated_mb} ${tr("MB", "Mo")} | ${tr("Free", "Libre")} ${t.vram_free_mb} ${tr("MB", "Mo")}`;
      } else {
        vramBadge.textContent = "VRAM : CPU / N/A";
        vramBadge.className = "badge";
        document.getElementById("vramBarFill").style.width = "0%";
        document.getElementById("telVramDetail").textContent = tr("CPU mode", "Mode CPU");
      }

      modelBadge.textContent = t.loaded
        ? `${tr("Model:", "Modèle :")} ${t.model_id || "FIBO 2.0 Edit Turbo"}`
        : tr("Model: Waiting", "Modèle : En attente");

      document.getElementById("telPipeline").textContent = t.pipeline_class || "--";
      document.getElementById("telDtype").textContent = t.dtype || "--";
      document.getElementById("telOffload").textContent = t.offload_mode || "--";
      document.getElementById("telProfile").textContent = (t.active_profile || "auto").toUpperCase();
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


