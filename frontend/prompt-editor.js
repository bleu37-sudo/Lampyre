    let enhancedPromptPreview = "";
    let promptInputSplitHeight = null;
    let promptResizeState = null;
    // Qwen3-VL est chargé avant FIBO : l'assistant est utilisable pendant le chargement.
    let promptReady = false;
    // Prompt déjà amélioré : la retouche ne relance pas une seconde amélioration.
    let enhancedPromptInUse = "";

    function assistantReady() {
      return modelReady || promptReady;
    }

    function syncPromptReady(data) {
      promptReady = Boolean(data.prompt_ready);
    }

    function promptInputMinimumHeight(input) {
      const styles = getComputedStyle(input);
      const lineHeight = Number.parseFloat(styles.lineHeight)
        || Number.parseFloat(styles.fontSize) * 1.55;
      return Math.ceil(
        lineHeight * 3
        + Number.parseFloat(styles.paddingTop || "0")
        + Number.parseFloat(styles.paddingBottom || "0")
        + Number.parseFloat(styles.borderTopWidth || "0")
        + Number.parseFloat(styles.borderBottomWidth || "0")
      );
    }

    function setPromptInputHeight(nextHeight) {
      const input = document.getElementById("promptInput");
      const body = document.querySelector(".prompt-editor-body");
      const resizer = document.getElementById("promptEditorResizer");
      const minimum = promptInputMinimumHeight(input);
      const maximum = Math.max(
        minimum,
        body.clientHeight - 120 - resizer.offsetHeight - 20
      );
      promptInputSplitHeight = Math.round(
        Math.max(minimum, Math.min(maximum, nextHeight))
      );
      document.getElementById("promptEditorShell").style.setProperty(
        "--prompt-input-height",
        `${promptInputSplitHeight}px`
      );
      const range = maximum - minimum;
      resizer.setAttribute("aria-valuemin", "0");
      resizer.setAttribute("aria-valuemax", "100");
      resizer.setAttribute(
        "aria-valuenow",
        String(range ? Math.round(((promptInputSplitHeight - minimum) / range) * 100) : 0)
      );
    }

    function initialisePromptResizer() {
      const input = document.getElementById("promptInput");
      if (!input || !input.offsetParent) return;
      setPromptInputHeight(
        promptInputSplitHeight == null
          ? promptInputMinimumHeight(input)
          : promptInputSplitHeight
      );
    }

    function expandPromptEditor() {
      const shell = document.getElementById("promptEditorShell");
      const input = document.getElementById("promptInput");
      if (!shell || shell.classList.contains("expanded")) return;
      if (typeof isProcessing !== "undefined" && isProcessing) return;
      if (typeof updateBlocksGpuWork === "function" && updateBlocksGpuWork()) return;
      shell.classList.add("expanded");
      input.setAttribute("aria-expanded", "true");
      requestAnimationFrame(() => {
        initialisePromptResizer();
        input.focus();
      });
      updatePromptEditorControls();
    }

    function collapsePromptEditor() {
      const shell = document.getElementById("promptEditorShell");
      const input = document.getElementById("promptInput");
      if (!shell) return;
      if (input && document.activeElement === input) input.blur();
      shell.classList.remove("expanded");
      input.setAttribute("aria-expanded", "false");
      input.scrollTop = 0;
      input.scrollLeft = 0;
      updatePromptEditorControls();
    }

    function revealPromptEnhancement() {
      const shell = document.getElementById("promptEditorShell");
      const input = document.getElementById("promptInput");
      if (!shell || !enhancedPromptPreview) return;
      shell.classList.add("expanded");
      input.setAttribute("aria-expanded", "true");
      requestAnimationFrame(initialisePromptResizer);
      updatePromptEditorControls();
    }

    function togglePromptEditor() {
      const shell = document.getElementById("promptEditorShell");
      if (shell && shell.classList.contains("expanded")) collapsePromptEditor();
      else expandPromptEditor();
    }

    function openPromptAssistPanel() {
      expandPromptEditor();
      const input = document.getElementById("promptInput");
      requestAnimationFrame(() => input.focus());
    }

    function inspectPromptJson() {
      const input = document.getElementById("promptInput");
      const status = document.getElementById("promptJsonStatus");
      const formatButton = document.getElementById("formatJsonBtn");
      const text = input.value.trim();
      const looksLikeJson = text.startsWith("{") || text.startsWith("[");
      input.classList.toggle("json-mode", looksLikeJson);
      input.spellcheck = !looksLikeJson;
      status.className = "prompt-json-status";
      status.textContent = "";
      formatButton.disabled = !looksLikeJson || isProcessing;
      if (!looksLikeJson) return { valid: false, jsonMode: false };
      try {
        JSON.parse(text);
        status.textContent = tr("Valid JSON", "JSON valide");
        status.classList.add("valid");
        return { valid: true, jsonMode: true };
      } catch (_) {
        status.textContent = tr("Invalid JSON", "JSON invalide");
        status.classList.add("invalid");
        return { valid: false, jsonMode: true };
      }
    }

    function formatPromptJson() {
      const input = document.getElementById("promptInput");
      try {
        const value = JSON.parse(input.value);
        input.value = JSON.stringify(value, null, 2);
        inspectPromptJson();
        updatePromptEditorControls();
        input.focus();
      } catch (error) {
        showToast(
          tr(
            `Cannot format invalid JSON: ${error.message}`,
            `Impossible de formater ce JSON invalide : ${error.message}`
          ),
          "err"
        );
      }
    }

    function updatePromptEditorControls() {
      const input = document.getElementById("promptInput");
      if (!input) return;
      const text = input.value;
      const lineCount = text ? text.split(/\r?\n/).length : 1;
      const count = text.length;
      document.getElementById("promptEditorCount").textContent = tr(
        `${count} character${count === 1 ? "" : "s"} · ${lineCount} line${lineCount === 1 ? "" : "s"}`,
        `${count} caractère${count === 1 ? "" : "s"} · ${lineCount} ligne${lineCount === 1 ? "" : "s"}`
      );
      const unavailable = isProcessing || updateBlocksGpuWork() || !assistantReady();
      document.getElementById("promptHelperBtn").disabled = unavailable;
      document.getElementById("enhanceDetailedBtn").disabled = unavailable || !text.trim();
      document.getElementById("enhanceJsonBtn").disabled =
        unavailable || !imageLoaded || !text.trim();
      document.getElementById("extractPromptBtn").disabled =
        unavailable || !imageLoaded;
      document.getElementById("promptUseImageContext").disabled =
        isProcessing || !imageLoaded;
      document.getElementById("promptAutoEnhance").disabled = isProcessing;
      const applyButton = document.getElementById("applyEnhancedPromptBtn");
      const applyAndRunButton = document.getElementById("applyEnhancedPromptAndRunBtn");
      const headerApplyButton = document.getElementById("promptHeaderApplyBtn");
      applyButton.disabled = isProcessing || !enhancedPromptPreview;
      applyAndRunButton.disabled =
        isProcessing || updateBlocksGpuWork() || !enhancedPromptPreview;
      headerApplyButton.disabled = isProcessing || !enhancedPromptPreview;
      inspectPromptJson();
    }

    async function requestPromptEnhancement(prompt, mode, useImage) {
      const payload = { prompt, mode, language };
      if (imageTransport === "multipart") {
        const form = new FormData();
        form.append("prompt", prompt);
        form.append("mode", mode);
        form.append("language", language);
        if (useImage) {
          const crop = buildMaskedCropData(false);
          form.append("image", dataUrlToBlob(crop.url), "prompt-context.png");
        }
        return api("/api/enhance-prompt-multipart", {
          method: "POST",
          body: form,
        });
      }
      if (useImage) payload.image_b64 = buildMaskedCropData(false).url;
      return api("/api/enhance-prompt", {
        method: "POST",
        body: payload,
      });
    }

    async function runPromptEnhancement(mode) {
      if (isProcessing || updateBlocksGpuWork() || !assistantReady()) return;
      if (mode === "json" && !imageLoaded) {
        showToast(
          tr(
            "Load an image before converting a prompt to JSON.",
            "Chargez une image avant de convertir un prompt en JSON."
          ),
          "err"
        );
        return;
      }
      const input = document.getElementById("promptInput");
      const prompt = input.value.trim();
      if (!prompt) {
        showToast(
          tr("Enter a prompt before improving it.", "Saisissez un prompt avant de l'améliorer."),
          "err"
        );
        input.focus();
        return;
      }

      const useImage = Boolean(
        imageLoaded
        && (mode === "json" || document.getElementById("promptUseImageContext").checked)
      );
      collapsePromptEditor();
      serverProcessing = true;
      setProcessingState(
        true,
        mode === "json"
          ? "Structuration du prompt en JSON..."
          : "Analyse et amélioration du prompt..."
      );
      enhancedPromptPreview = "";

      try {
        const data = await requestPromptEnhancement(prompt, mode, useImage);

        if (data.telemetry) renderTelemetry(data.telemetry);
        enhancedPromptPreview = String(data.enhanced_prompt || "");
        const panel = document.getElementById("promptEnhancementPanel");
        document.getElementById("promptEnhancementMode").textContent =
          mode === "json"
            ? tr("Structured JSON", "JSON structuré")
            : tr("Detailed prompt", "Prompt détaillé");
        document.getElementById("promptEnhancementAnalysis").textContent =
          String(data.analysis || tr(
            "Review completed. Check the proposal before applying it.",
            "Analyse terminée. Vérifiez la proposition avant de l'appliquer."
          ));
        document.getElementById("promptEnhancementPreview").textContent =
          enhancedPromptPreview;
        panel.classList.add("has-result");
        showToast(
          tr("Improved prompt ready to review.", "Prompt amélioré prêt à relire."),
          "ok"
        );
      } catch (error) {
        showToast(tr("Prompt assistance error: ", "Erreur d'aide au prompt : ") + error.message, "err");
      } finally {
        serverProcessing = false;
        setProcessingState(false);
        revealPromptEnhancement();
        updatePromptEditorControls();
      }
    }

    function applyEnhancedPrompt(runAfter = false) {
      if (isProcessing || updateBlocksGpuWork() || !enhancedPromptPreview) return;
      const input = document.getElementById("promptInput");
      input.value = enhancedPromptPreview;
      enhancedPromptInUse = enhancedPromptPreview.trim();
      cancelPromptEnhancement();
      if (runAfter) {
        collapsePromptEditor();
        runEdit();
      }
    }

    function cancelPromptEnhancement() {
      enhancedPromptPreview = "";
      document.getElementById("promptEnhancementPanel").classList.remove("has-result");
      document.getElementById("promptEnhancementMode").textContent = "";
      document.getElementById("promptEnhancementAnalysis").textContent = tr(
        "The improved prompt will appear here after analysis.",
        "Le prompt amélioré apparaîtra ici après l'analyse."
      );
      document.getElementById("promptEnhancementPreview").textContent = tr(
        "No generated prompt yet.",
        "Aucun prompt généré pour le moment."
      );
      updatePromptEditorControls();
    }

    document.getElementById("promptInput").addEventListener("focus", expandPromptEditor);
    document.getElementById("promptInput").addEventListener("input", updatePromptEditorControls);
    const promptEditorResizer = document.getElementById("promptEditorResizer");
    promptEditorResizer.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      const input = document.getElementById("promptInput");
      promptResizeState = {
        pointerY: event.clientY,
        inputHeight: input.getBoundingClientRect().height,
      };
      document.getElementById("promptEditorShell").classList.add("resizing");
      promptEditorResizer.classList.add("dragging");
      promptEditorResizer.setPointerCapture(event.pointerId);
      event.preventDefault();
    });
    promptEditorResizer.addEventListener("pointermove", (event) => {
      if (!promptResizeState) return;
      setPromptInputHeight(
        promptResizeState.inputHeight
        + event.clientY
        - promptResizeState.pointerY
      );
    });
    function stopPromptResize(event) {
      if (!promptResizeState) return;
      promptResizeState = null;
      document.getElementById("promptEditorShell").classList.remove("resizing");
      promptEditorResizer.classList.remove("dragging");
      if (event && promptEditorResizer.hasPointerCapture(event.pointerId)) {
        promptEditorResizer.releasePointerCapture(event.pointerId);
      }
    }
    promptEditorResizer.addEventListener("pointerup", stopPromptResize);
    promptEditorResizer.addEventListener("pointercancel", stopPromptResize);
    promptEditorResizer.addEventListener("keydown", (event) => {
      const input = document.getElementById("promptInput");
      const currentHeight = input.getBoundingClientRect().height;
      if (event.key === "ArrowUp" || event.key === "ArrowDown") {
        event.preventDefault();
        setPromptInputHeight(
          currentHeight + (event.key === "ArrowDown" ? 24 : -24)
        );
      } else if (event.key === "Home") {
        event.preventDefault();
        setPromptInputHeight(promptInputMinimumHeight(input));
      }
    });
    window.addEventListener("resize", () => {
      const shell = document.getElementById("promptEditorShell");
      if (shell.classList.contains("expanded")) initialisePromptResizer();
    });
    document.getElementById("promptInput").addEventListener("keydown", (event) => {
      const shell = document.getElementById("promptEditorShell");
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && shell.classList.contains("expanded")) {
        event.preventDefault();
        if (!isProcessing && modelReady && imageLoaded) runEdit();
        return;
      }
      if (event.key === "Tab" && !event.shiftKey && event.currentTarget.classList.contains("json-mode")) {
        event.preventDefault();
        const input = event.currentTarget;
        const start = input.selectionStart;
        const end = input.selectionEnd;
        input.setRangeText("  ", start, end, "end");
        updatePromptEditorControls();
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.key !== "Escape" || activeDialog) return;
      const shell = document.getElementById("promptEditorShell");
      if (shell && shell.classList.contains("expanded")) {
        event.preventDefault();
        collapsePromptEditor();
      }
    });
