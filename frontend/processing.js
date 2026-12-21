    let tileProgressId = "";
    let tileProgressAfter = 0;
    let tileProgressTimer = null;
    let tileProgressPollRunning = false;
    let tileProgressTiles = [];
    let tileProgressImages = new Map();
    let tileProgressCompleted = 0;
    let tileProgressTotal = 0;
    let tileProgressStageImage = null;
    let tileProgressStageBox = null;
    let tileProgressStageLabel = "";
    let tileProgressMode = "";
    let tileProgressGlobalVersionId = "";
    let tileProgressSourceVersionId = "";

    function createTileProgressId() {
      if (globalThis.crypto && typeof globalThis.crypto.randomUUID === "function") {
        return globalThis.crypto.randomUUID();
      }
      const random = globalThis.crypto.getRandomValues(new Uint32Array(2));
      return `${Date.now()}-${random[0]}-${random[1]}`;
    }

    function setTileProgressReadout(completed, total, label = "", explicitPercent = null) {
      const wrapper = document.getElementById("procTileProgress");
      const labelElement = document.getElementById("procTileProgressLabel");
      const track = document.getElementById("procTileProgressTrack");
      const fill = document.getElementById("procTileProgressFill");
      const safeTotal = Math.max(0, Number(total) || 0);
      const safeCompleted = Math.max(0, Math.min(safeTotal, Number(completed) || 0));
      const hasProgress = safeTotal > 0 || explicitPercent !== null;
      wrapper.hidden = !hasProgress;
      if (!hasProgress) return;
      const percent = explicitPercent === null
        ? Math.round((safeCompleted / safeTotal) * 100)
        : Math.max(0, Math.min(100, Math.round(Number(explicitPercent) || 0)));
      labelElement.textContent = label || tr(
        `Tile ${safeCompleted}/${safeTotal} complete — ${percent}%`,
        `Tuile ${safeCompleted}/${safeTotal} terminée — ${percent}%`
      );
      track.setAttribute("aria-valuenow", String(percent));
      track.setAttribute("aria-valuetext", `${safeCompleted}/${safeTotal}`);
      fill.style.width = `${percent}%`;
    }

    function resetTileProgressDrawing() {
      tileProgressTiles = [];
      tileProgressImages = new Map();
      tileProgressCompleted = 0;
      tileProgressTotal = 0;
      tileProgressStageImage = null;
      tileProgressStageBox = null;
      tileProgressStageLabel = "";
      tileProgressMode = "";
      tileProgressGlobalVersionId = "";
      tileProgressSourceVersionId = "";
      document.getElementById("vhrMaskChoices").hidden = true;
      document.getElementById("processingOverlay").classList.remove("mask-choice-active");
      if (progressCtx) {
        progressCtx.clearRect(0, 0, progressCanvas.width, progressCanvas.height);
      }
      progressCanvas.classList.remove("active");
      setTileProgressReadout(0, 0);
    }

    function stopTileProgressPolling() {
      clearInterval(tileProgressTimer);
      tileProgressTimer = null;
      tileProgressId = "";
      tileProgressAfter = 0;
    }

    function clearTileProgress() {
      stopTileProgressPolling();
      resetTileProgressDrawing();
    }

    function getVhrStageLabel(event) {
      const labels = {
        global_start: tr(
          "VHR 1/4 — global low-resolution pass",
          "VHR 1/4 — passe globale basse résolution"
        ),
        global_complete: tr(
          "VHR 1/4 — global low-resolution pass complete",
          "VHR 1/4 — passe globale basse résolution terminée"
        ),
        change_mask: tr(
          "VHR 2/4 — difference mask complete",
          "VHR 2/4 — masque de différences calculé"
        ),
        change_mask_empty: tr(
          "VHR 2/4 — no reliable change detected",
          "VHR 2/4 — aucun changement fiable détecté"
        ),
        composite: tr(
          "VHR 4/4 — progressive HR compositing",
          "VHR 4/4 — fusion HR progressive"
        ),
        complete: tr(
          "VHR 4/4 — HR compositing complete",
          "VHR 4/4 — fusion HR terminée"
        ),
      };
      return labels[event.stage] || String(event.label || "");
    }

    function redrawTileProgress() {
      if (tileProgressSourceVersionId && activeVersionId !== tileProgressSourceVersionId) {
        progressCanvas.classList.remove("active");
        return;
      }
      if (
        (!tileProgressTiles.length && !tileProgressStageImage && !tileProgressStageBox)
        || !imgCanvas.width
        || !imgCanvas.height
      ) return;
      progressCanvas.width = imgCanvas.width;
      progressCanvas.height = imgCanvas.height;
      progressCtx.clearRect(0, 0, progressCanvas.width, progressCanvas.height);
      progressCtx.save();
      if (tileProgressStageImage && tileProgressStageBox) {
        progressCtx.drawImage(
          tileProgressStageImage,
          tileProgressStageBox[0],
          tileProgressStageBox[1],
          tileProgressStageBox[2] - tileProgressStageBox[0],
          tileProgressStageBox[3] - tileProgressStageBox[1]
        );
      }
      if (tileProgressStageBox) {
        const [x0, y0, x1, y1] = tileProgressStageBox;
        progressCtx.lineWidth = Math.max(3, imgCanvas.width / 900);
        progressCtx.strokeStyle = "rgba(34, 211, 238, 0.95)";
        progressCtx.setLineDash([12, 8]);
        progressCtx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        progressCtx.setLineDash([]);
      }
      progressCtx.fillStyle = "rgba(5, 7, 13, 0.42)";
      tileProgressTiles.forEach((tile) => {
        const [x0, y0, x1, y1] = tile.box;
        if (!tileProgressImages.has(tile.index)) {
          progressCtx.fillRect(x0, y0, x1 - x0, y1 - y0);
        }
      });
      tileProgressTiles.forEach((tile) => {
        const patch = tileProgressImages.get(tile.index);
        if (!patch) return;
        progressCtx.drawImage(
          patch,
          tile.box[0],
          tile.box[1],
          tile.box[2] - tile.box[0],
          tile.box[3] - tile.box[1]
        );
      });
      progressCtx.lineWidth = Math.max(2, imgCanvas.width / 1200);
      tileProgressTiles.forEach((tile) => {
        const [x0, y0, x1, y1] = tile.box;
        progressCtx.strokeStyle = tileProgressImages.has(tile.index)
          ? "rgba(52, 211, 153, 0.92)"
          : "rgba(199, 210, 254, 0.8)";
        progressCtx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      });
      progressCtx.restore();
      progressCanvas.classList.add("active");
    }

    async function applyTileProgressEvent(event) {
      if (event.kind === "mask_proposals") {
        const choices = document.getElementById("vhrMaskChoices");
        const grid = document.getElementById("vhrMaskChoiceGrid");
        choices.hidden = false;
        document.getElementById("processingOverlay").classList.add("mask-choice-active");
        grid.innerHTML = (event.proposals || []).map((proposal) => `
          <article class="vhr-mask-choice ${Number(proposal.index) === Number(event.recommended) ? "recommended" : ""}">
            <img src="${proposal.image_b64 || ""}" alt="${escapeHtml(proposal.label || tr("Mask", "Masque"))}" />
            <strong>${escapeHtml(proposal.label || tr("Mask", "Masque"))}${Number(proposal.index) === Number(event.recommended) ? ` • ${tr("recommended", "recommandé")}` : ""}</strong>
            <small>${tr("Coverage", "Couverture")} ${(Number(proposal.coverage || 0) * 100).toFixed(1)}%</small>
            <button class="secondary" type="button" data-action="approveVhrMask" data-args="[${Number(proposal.index)}]">${tr("Use this mask", "Utiliser ce masque")}</button>
          </article>
        `).join("");
        setTileProgressReadout(
          0,
          0,
          tr("VHR 2/4 — choose the mask before HR rendering", "VHR 2/4 — choisissez le masque avant le rendu HR"),
          45
        );
        positionProcessingOverlay(18, 18);
        return;
      }
      if (event.kind === "stage") {
        tileProgressMode = event.mode || tileProgressMode;
        tileProgressStageLabel = getVhrStageLabel(event);
        tileProgressStageBox = Array.isArray(event.box) && event.box.length === 4
          ? event.box.map(Number)
          : tileProgressStageBox;
        if (event.image_b64 && tileProgressStageBox) {
          tileProgressStageImage = await loadImage(event.image_b64);
        }
        if (event.stage === "global_complete" && event.history_image_b64) {
          const globalBlob = dataUrlToBlob(event.history_image_b64);
          const versionId = `vhr-${nextVersionNum}-${Date.now()}`;
          versions.push(createVersionObject({
            id: versionId,
            label: tr("VHR global", "VHR global"),
            prompt: tr(
              "VHR global pass before HR restoration",
              "Passe globale VHR avant restauration HR"
            ),
            width: Array.isArray(event.history_size) ? Number(event.history_size[0]) : null,
            height: Array.isArray(event.history_size) ? Number(event.history_size[1]) : null,
            createdAt: new Date().toLocaleTimeString(
              language === "en" ? "en-US" : "fr-FR",
              { hour: "2-digit", minute: "2-digit" }
            ),
            durationMs: null,
            region: tr("Global pass available before mask approval", "Passe globale disponible avant validation du masque"),
          }, globalBlob));
          tileProgressGlobalVersionId = versionId;
          pruneVersionBudget();
          renderVersionsPanel();
        }
        redrawTileProgress();
        setTileProgressReadout(0, 0, tileProgressStageLabel, event.percent);
        return;
      }
      if (event.kind === "plan") {
        document.getElementById("vhrMaskChoices").hidden = true;
        document.getElementById("processingOverlay").classList.remove("mask-choice-active");
        tileProgressMode = event.mode || tileProgressMode;
        tileProgressTiles = (event.tiles || [])
          .map((tile) => ({
            index: Number(tile.index),
            box: Array.isArray(tile.box) ? tile.box.map(Number) : null,
          }))
          .filter((tile) => Number.isInteger(tile.index) && tile.box && tile.box.length === 4);
        tileProgressImages = new Map();
        tileProgressCompleted = 0;
        tileProgressTotal = Number(event.total) || tileProgressTiles.length;
        redrawTileProgress();
        const vhrPlan = tileProgressMode === "global_then_hr_tiles";
        setTileProgressReadout(
          tileProgressCompleted,
          tileProgressTotal,
          vhrPlan
            ? tr(
              `VHR 3/4 — HR grid: ${tileProgressTotal} tile(s)`,
              `VHR 3/4 — grille HR : ${tileProgressTotal} tuile(s)`
            )
            : "",
          vhrPlan ? 55 : null
        );
        return;
      }
      if (event.kind !== "tile" || !event.image_b64) return;
      const patch = await loadImage(event.image_b64);
      tileProgressImages.set(Number(event.index), patch);
      tileProgressCompleted = Math.max(
        tileProgressCompleted,
        Number(event.completed) || tileProgressImages.size
      );
      redrawTileProgress();
      const vhrTile = event.mode === "global_then_hr_tiles"
        || tileProgressMode === "global_then_hr_tiles";
      const tileRatio = tileProgressTotal
        ? tileProgressCompleted / tileProgressTotal
        : 0;
      setTileProgressReadout(
        tileProgressCompleted,
        tileProgressTotal,
        vhrTile
          ? tr(
            `VHR 3/4 — tile ${tileProgressCompleted}/${tileProgressTotal}`,
            `VHR 3/4 — tuile ${tileProgressCompleted}/${tileProgressTotal}`
          )
          : "",
        vhrTile ? 55 + tileRatio * 40 : null
      );
    }

    async function approveVhrMask(proposalIndex) {
      if (!tileProgressId) return;
      document.querySelectorAll(".vhr-mask-choice button").forEach((button) => {
        button.disabled = true;
      });
      await api("/api/edit/mask-approval", {
        method: "POST",
        body: {
          progress_id: tileProgressId,
          proposal_index: Number(proposalIndex),
        },
      });
      document.getElementById("vhrMaskChoices").hidden = true;
      document.getElementById("processingOverlay").classList.remove("mask-choice-active");
      setTileProgressReadout(0, 0, tr(
        "VHR 2/4 — mask approved, preparing HR tiles",
        "VHR 2/4 — masque validé, préparation des tuiles HR"
      ), 50);
    }

    async function pollTileProgress(progressId) {
      if (tileProgressPollRunning || tileProgressId !== progressId) return;
      tileProgressPollRunning = true;
      try {
        const progressUrl =
          "/api/edit/progress?progress_id=" +
          encodeURIComponent(progressId) +
          `&after=${tileProgressAfter}`;
        const data = await api(progressUrl, { cache: "no-store" });
        if (tileProgressId !== progressId || !data || !data.matching) return;
        for (const event of data.events || []) {
          await applyTileProgressEvent(event);
        }
        tileProgressAfter = Math.max(
          tileProgressAfter,
          Number(data.next_sequence) || tileProgressAfter
        );
      } catch (err) {
        console.warn("Progression des tuiles indisponible:", err);
      } finally {
        tileProgressPollRunning = false;
      }
    }

    function startTileProgressPolling(progressId, sourceVersionId = activeVersionId) {
      clearTileProgress();
      tileProgressId = progressId;
      tileProgressSourceVersionId = sourceVersionId || "";
      tileProgressAfter = 0;
      void pollTileProgress(progressId);
      tileProgressTimer = setInterval(() => {
        void pollTileProgress(progressId);
      }, 350);
    }

    function handleJobQueueUpdate(job) {
      const element = document.getElementById("procQueue");
      if (job && job.status === "queued" && Number(job.position) > 0) {
        const position = Number(job.position);
        element.textContent = position === 1
          ? tr(
            "Waiting: you are next in the GPU queue.",
            "En attente : vous êtes le prochain dans la file GPU."
          )
          : tr(
            `Waiting: position ${position} in the GPU queue.`,
            `En attente : position ${position} dans la file GPU.`
          );
        element.hidden = false;
        return;
      }
      element.hidden = true;
      element.textContent = "";
    }

    function setProcessingState(active, titleText = "Retouche IA en cours...") {
      const nextActive = Boolean(active);
      const overlay = document.getElementById("processingOverlay");
      document.getElementById("procTitle").textContent = translateRuntimeText(titleText);
      if (nextActive && typeof collapsePromptEditor === "function") {
        collapsePromptEditor();
      }
      if (isProcessing === nextActive) return;
      isProcessing = nextActive;
      overlay.classList.toggle("active", isProcessing);

      if (isProcessing) {
        drawing = false;
        brushCursor.style.display = "none";
        document.getElementById("selectionRectangle").style.display = "none";
        rectangleStart = null;
        rectangleEnd = null;
        procStartMs = Date.now();
        document.getElementById("procTimer").textContent = "00:00";
        clearInterval(procTimerInterval);
        procTimerInterval = setInterval(() => {
          const sec = Math.floor((Date.now() - procStartMs) / 1000);
          const mm = String(Math.floor(sec / 60)).padStart(2, "0");
          const ss = String(sec % 60).padStart(2, "0");
          document.getElementById("procTimer").textContent = `${mm}:${ss}`;
        }, 500);
      } else {
        clearInterval(procTimerInterval);
        procTimerInterval = null;
        clearTileProgress();
        handleJobQueueUpdate(null);
      }
      requestAnimationFrame(keepProcessingOverlayInViewport);

      const editControls = document.querySelectorAll(
        ".mask-toolbar button, .mask-toolbar input, #applyBtn, #promptEditorShell button, #promptEditorShell input, #renderCountDecreaseBtn, #renderCountIncreaseBtn"
      );
      editControls.forEach((el) => {
        if (el.id === "collapsePromptBtn") return;
        if (isProcessing) {
          el.dataset.prevDisabled = el.disabled ? "1" : "0";
          el.disabled = true;
        } else {
          if (el.dataset.prevDisabled !== undefined) {
            el.disabled = el.dataset.prevDisabled === "1";
            delete el.dataset.prevDisabled;
          }
        }
      });

      updateActionButtons();
    }

    let processingOverlayDrag = null;

    function positionProcessingOverlay(left, top) {
      const overlay = document.getElementById("processingOverlay");
      const rect = overlay.getBoundingClientRect();
      const margin = 12;
      const nextLeft = Math.max(
        margin,
        Math.min(window.innerWidth - rect.width - margin, left)
      );
      const nextTop = Math.max(
        margin,
        Math.min(window.innerHeight - rect.height - margin, top)
      );
      overlay.style.left = `${nextLeft}px`;
      overlay.style.top = `${nextTop}px`;
      overlay.style.right = "auto";
      overlay.style.bottom = "auto";
    }

    function keepProcessingOverlayInViewport() {
      const overlay = document.getElementById("processingOverlay");
      if (!overlay.classList.contains("active") || !overlay.style.left) return;
      const rect = overlay.getBoundingClientRect();
      positionProcessingOverlay(rect.left, rect.top);
    }

    function initialiseProcessingOverlayDrag() {
      const overlay = document.getElementById("processingOverlay");
      const handle = document.getElementById("processingOverlayDragHandle");

      handle.addEventListener("pointerdown", (event) => {
        if (event.pointerType === "mouse" && event.button !== 0) return;
        event.preventDefault();
        const rect = overlay.getBoundingClientRect();
        processingOverlayDrag = {
          pointerId: event.pointerId,
          offsetX: event.clientX - rect.left,
          offsetY: event.clientY - rect.top,
        };
        positionProcessingOverlay(rect.left, rect.top);
        overlay.classList.add("dragging");
        handle.setPointerCapture(event.pointerId);
      });

      handle.addEventListener("pointermove", (event) => {
        if (!processingOverlayDrag || processingOverlayDrag.pointerId !== event.pointerId) {
          return;
        }
        positionProcessingOverlay(
          event.clientX - processingOverlayDrag.offsetX,
          event.clientY - processingOverlayDrag.offsetY
        );
      });

      function stopDrag(event) {
        if (!processingOverlayDrag || processingOverlayDrag.pointerId !== event.pointerId) {
          return;
        }
        processingOverlayDrag = null;
        overlay.classList.remove("dragging");
        if (handle.hasPointerCapture(event.pointerId)) {
          handle.releasePointerCapture(event.pointerId);
        }
      }

      handle.addEventListener("pointerup", stopDrag);
      handle.addEventListener("pointercancel", stopDrag);
      handle.addEventListener("keydown", (event) => {
        const step = event.shiftKey ? 24 : 8;
        const offsets = {
          ArrowLeft: [-step, 0],
          ArrowRight: [step, 0],
          ArrowUp: [0, -step],
          ArrowDown: [0, step],
        };
        const offset = offsets[event.key];
        if (!offset) return;
        event.preventDefault();
        const rect = overlay.getBoundingClientRect();
        positionProcessingOverlay(rect.left + offset[0], rect.top + offset[1]);
      });
      window.addEventListener("resize", keepProcessingOverlayInViewport);
    }

    async function sendImageApi(path, imageBlob, maskBlob, fields) {
      if (imageTransport === "multipart") {
        const form = new FormData();
        form.append("image", imageBlob, "image.png");
        form.append("mask", maskBlob, "mask.png");
        Object.entries(fields || {}).forEach(([key, value]) => {
          form.append(key, typeof value === "object" && value !== null ? JSON.stringify(value) : String(value == null ? "" : value));
        });
        return api(`${path}-multipart`, { method: "POST", body: form });
      }
      const [imageData, maskData] = await Promise.all([
        blobToDataUrl(imageBlob),
        blobToDataUrl(maskBlob),
      ]);
      return api(path, {
        method: "POST",
        body: { ...fields, image_b64: imageData, mask_b64: maskData },
      });
    }

    function updateRenderCountControls() {
      document.getElementById("renderCountLabel").textContent = String(renderCount);
      const updateLocked = updateBlocksGpuWork();
      document.getElementById("renderCountDecreaseBtn").disabled =
        isProcessing || updateLocked || renderCount <= 1;
      document.getElementById("renderCountIncreaseBtn").disabled =
        isProcessing || updateLocked || renderCount >= 4;
    }

    function updateRenderCount(delta) {
      if (isProcessing) return;
      renderCount = Math.max(1, Math.min(4, renderCount + Number(delta)));
      updateRenderCountControls();
    }

    function createRenderSeeds(count, configuredSeed) {
      const maximumSeed = 2147483647;
      const initialSeed = configuredSeed == null || !Number.isFinite(configuredSeed)
        ? crypto.getRandomValues(new Uint32Array(1))[0]
        : Math.trunc(configuredSeed);
      const normalizedSeed = ((initialSeed % (maximumSeed + 1)) + maximumSeed + 1) % (maximumSeed + 1);
      return Array.from(
        { length: count },
        (_, index) => (normalizedSeed + index) % (maximumSeed + 1)
      );
    }

    function queueEditUntilEngineAvailable() {
      if (editQueuedForEngine) return;
      editQueuedForEngine = true;
      editQueuedAt = Date.now();
      const applyBtn = document.getElementById("applyBtn");
      applyBtn.textContent = tr("Queued...", "En attente...");
      const cancelBtn = document.getElementById("cancelHQBtn");
      cancelBtn.disabled = false;
      cancelBtn.textContent = tr("Cancel wait", "Annuler l'attente");
      cancelBtn.style.display = "inline-flex";
      document.getElementById("processingOverlay").classList.add("active");
      document.getElementById("procTitle").textContent = tr(
        "Edit queued while the engine becomes available...",
        "Retouche mise en attente pendant la mise à disposition du moteur..."
      );
      updateActionButtons();
      showToast(
        tr(
          "Edit queued. It will start automatically when the engine is available.",
          "Retouche mise en attente. Elle démarrera automatiquement dès que le moteur sera disponible."
        ),
        "info"
      );
    }

    function resetQueuedEditUi() {
      document.getElementById("applyBtn").textContent = tr("Apply", "Appliquer");
      const cancelBtn = document.getElementById("cancelHQBtn");
      cancelBtn.disabled = false;
      cancelBtn.textContent = language === "en"
        ? "Stop processing"
        : "Arrêter le traitement";
      cancelBtn.style.display = "none";
      document.getElementById("processingOverlay").classList.remove("active");
    }

    function cancelQueuedEdit(message = "") {
      if (!editQueuedForEngine) return;
      editQueuedForEngine = false;
      editQueuedAt = 0;
      resetQueuedEditUi();
      showToast(
        message || tr(
          "The queued edit was cancelled.",
          "La retouche en attente a été annulée."
        ),
        "info"
      );
      updateActionButtons();
    }

    function resumeQueuedEditWhenEngineReady(statusRequestedAt = 0) {
      if (
        !editQueuedForEngine ||
        modelsRestoring ||
        !modelReady ||
        statusRequestedAt < editQueuedAt
      ) return;
      editQueuedForEngine = false;
      editQueuedAt = 0;
      resetQueuedEditUi();
      runEdit();
    }

    async function runEdit() {
      if (
        (!modelReady && !modelLoading) ||
        !imageLoaded ||
        isProcessing ||
        updateBlocksGpuWork() ||
        resolutionCheckPending
      ) return;
      const enhanceWhileLoading = modelLoading && !modelsRestoring && assistantReady();
      if (modelLoading || modelsRestoring) {
        // Pendant le chargement de FIBO, Qwen3-VL déjà prêt améliore le prompt avant la mise en attente.
        if (!enhanceWhileLoading) {
          queueEditUntilEngineAvailable();
          return;
        }
      }
      resolutionCheckPending = true;
      let promptText = document.getElementById("promptInput").value.trim();
      const s = readSettingsFromForm();
      const autoEnhancePrompt = document.getElementById("promptAutoEnhance").checked;
      const usePaintedMask = maskMode === "manual";
      const hasMask = usePaintedMask && maskHasPixels();

      if (!hasMask && !promptText) {
        resolutionCheckPending = false;
        showToast(usePaintedMask ? tr(
          "No mask is selected and the prompt is empty. Draw an area or describe an edit for the whole image.",
          "Aucun masque sélectionné et prompt vide : dessinez une zone ou décrivez la retouche de l'image entière."
        ) : tr(
          "The prompt is empty: describe the edit, the mask will be found from the changes.",
          "Prompt vide : décrivez la retouche, le masque sera déduit des modifications."
        ), "err");
        return;
      }
      if (
        promptText
        && promptText !== enhancedPromptInUse
        && autoEnhancePrompt
      ) {
        collapsePromptEditor();
        serverProcessing = true;
        setProcessingState(
          true,
          tr("Automatically enhancing the prompt...", "Amélioration automatique du prompt...")
        );
        try {
          const useImage = Boolean(
            imageLoaded && document.getElementById("promptUseImageContext").checked
          );
          const data = await requestPromptEnhancement(promptText, "detailed", useImage);
          const enhancedPrompt = String(data.enhanced_prompt || "").trim();
          if (!enhancedPrompt) {
            throw new Error(tr(
              "The prompt enhancement returned an empty result.",
              "L'amélioration du prompt a renvoyé un résultat vide."
            ));
          }
          promptText = enhancedPrompt;
          enhancedPromptInUse = enhancedPrompt;
          document.getElementById("promptInput").value = enhancedPrompt;
          updatePromptEditorControls();
          if (data.telemetry) renderTelemetry(data.telemetry);
        } catch (enhancementError) {
          resolutionCheckPending = false;
          serverProcessing = false;
          setProcessingState(false);
          showToast(
            tr("Prompt enhancement error: ", "Erreur d'amélioration du prompt : ")
              + enhancementError.message,
            "err"
          );
          return;
        }
      }
      if (enhanceWhileLoading) {
        resolutionCheckPending = false;
        serverProcessing = false;
        setProcessingState(false);
        // FIBO a pu finir de se charger pendant l'amélioration : relance directe le cas échéant.
        if (modelLoading || modelsRestoring) queueEditUntilEngineAvailable();
        else runEdit();
        return;
      }

      setProcessingState(true, "Estimation de la résolution...");
      let imageBlob;
      let maskBlob;
      const renderSourceVersionId = activeVersionId;

      try {
        [imageBlob, maskBlob] = await Promise.all([
          canvasToBlob(imgCanvas),
          canvasToBlob(usePaintedMask ? createBinaryMaskCanvas() : createEmptyMaskCanvas()),
        ]);
      } catch (estimateError) {
        resolutionCheckPending = false;
        setProcessingState(false);
        showToast(tr("Estimate error: ", "Erreur d'estimation : ") + estimateError.message, "err");
        return;
      }
      resolutionCheckPending = false;

      if (compareActive) toggleCompare(false);
      rememberPrompt(promptText);

      const applyBtn = document.getElementById("applyBtn");
      applyBtn.textContent = tr("Processing...", "Traitement...");
      editCancellationRequested = false;
      let completedRenders = 0;
      document.getElementById("procLog").textContent = tr("Preparing the crop and starting GPU inference...", "Préparation du crop et lancement de l'inférence GPU...");
      document.getElementById("cancelHQBtn").style.display = "inline-flex";
      setProcessingState(true, tr("AI edit in progress (FIBO 2.0)...", "Retouche IA en cours (FIBO 2.0)..."));

      try {
        const seeds = createRenderSeeds(renderCount, s.seed);
        for (let index = 0; index < seeds.length; index += 1) {
          if (editCancellationRequested) break;

          const renderSeed = seeds[index];
          const progressText = renderCount > 1
            ? tr(
              `Processing render ${index + 1}/${renderCount}...`,
              `Rendu ${index + 1}/${renderCount} en cours...`
            )
            : tr("Processing...", "Traitement...");
          applyBtn.textContent = progressText;
          setProcessingState(true, progressText);

          const payload = {
            prompt: promptText,
            steps: s.steps,
            seed: renderSeed,
            reference_count: 1,
            settings: {
              ...s,
              seed: renderSeed,
              mask_mode: maskMode,
              prompt_condense: autoEnhancePrompt && s.prompt_condense,
            },
            resolution_policy: "native",
            progress_id: createTileProgressId(),
          };

          startTileProgressPolling(payload.progress_id, renderSourceVersionId);
          const data = await sendImageApi("/api/edit", imageBlob, maskBlob, payload);

          if (data && !(data instanceof Blob) && data.telemetry) renderTelemetry(data.telemetry);
          if (compareActive) toggleCompare(false);

          const resultBlob = data instanceof Blob
            ? data
            : data.result_b64
              ? dataUrlToBlob(data.result_b64)
              : data.result instanceof Blob
                ? data.result
                : null;
          if (!resultBlob || !resultBlob.type.startsWith("image/")) {
            throw new Error(tr("The server did not return a valid PNG image.", "Le serveur n'a pas renvoyé une image PNG valide."));
          }
          if (
            data
            && !(data instanceof Blob)
            && data.vhr_global_b64
            && !tileProgressGlobalVersionId
          ) {
            const globalBlob = dataUrlToBlob(data.vhr_global_b64);
            versions.push(createVersionObject({
              id: `vhr-${nextVersionNum}-${renderSeed}`,
              label: tr("VHR global", "VHR global"),
              prompt: tr(
                "VHR global pass before HR restoration",
                "Passe globale VHR avant restauration HR"
              ),
              width: Array.isArray(data.vhr_global_size) ? Number(data.vhr_global_size[0]) : null,
              height: Array.isArray(data.vhr_global_size) ? Number(data.vhr_global_size[1]) : null,
              createdAt: new Date().toLocaleTimeString(
                language === "en" ? "en-US" : "fr-FR",
                { hour: "2-digit", minute: "2-digit" }
              ),
              durationMs: null,
              region: tr(
                "Global low-resolution decision upscaled to the native size",
                "Décision globale basse résolution agrandie à la taille native"
              ),
            }, globalBlob));
          }
          const resultUrl = URL.createObjectURL(resultBlob);
          let outWidth = 0;
          let outHeight = 0;
          try {
            const outImg = await loadImage(resultUrl);
            outWidth = outImg.width;
            outHeight = outImg.height;
            clearTileProgress();
            imgCtx.clearRect(0, 0, imgCanvas.width, imgCanvas.height);
            imgCtx.drawImage(outImg, 0, 0, imgCanvas.width, imgCanvas.height);
            maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
          } finally {
            URL.revokeObjectURL(resultUrl);
          }
          if (data && !(data instanceof Blob) && data.models_restoring) {
            modelsRestoring = true;
          }

          const newId = `v${nextVersionNum}`;
          const newLabel = `Version ${nextVersionNum}`;
          nextVersionNum += 1;

          const newVersion = createVersionObject({
            id: newId,
            label: newLabel,
            prompt: promptText || tr("AI erase / fill", "Effacement / remplissage IA"),
            width: outWidth,
            height: outHeight,
            createdAt: new Date().toLocaleTimeString(language === "en" ? "en-US" : "fr-FR", { hour: "2-digit", minute: "2-digit" }),
            durationMs: data.telemetry ? data.telemetry.last_inference_ms : null,
            region: data.telemetry ? data.telemetry.last_edit_region : null,
          }, resultBlob);
          versions.push(newVersion);
          activeVersionId = newId;
          completedRenders += 1;
          pruneVersionBudget();
          await pushHistory();
          renderVersionsPanel();
        }

        if (completedRenders > 0 && !editCancellationRequested) {
          const message = completedRenders === 1
            ? tr("1 render created with seed ", "1 rendu créé avec la graine ") + seeds[0]
            : tr(
              `${completedRenders} renders created with different seeds.`,
              `${completedRenders} rendus créés avec des graines différentes.`
            );
          showToast(message, "ok");
          playCompletionSound(s.completion_sound);
        } else if (editCancellationRequested) {
          showToast(tr(
            `Render batch stopped after ${completedRenders} result(s).`,
            `Série de rendus arrêtée après ${completedRenders} résultat(s).`
          ), "info");
        }
      } catch (err) {
        if (editCancellationRequested) {
          showToast(tr(
            `Render batch stopped after ${completedRenders} result(s).`,
            `Série de rendus arrêtée après ${completedRenders} résultat(s).`
          ), "info");
        } else {
          showToast(tr("Error: ", "Erreur : ") + err.message, "err");
        }
      } finally {
        clearTileProgress();
        applyBtn.textContent = tr("Apply", "Appliquer");
        const cancelBtn = document.getElementById("cancelHQBtn");
        cancelBtn.disabled = false;
        cancelBtn.textContent = language === "en" ? "Stop processing" : "Arrêter le traitement";
        cancelBtn.style.display = "none";
        serverProcessing = false;
        editCancellationRequested = false;
        setProcessingState(false);
        updateActionButtons();
      }
    }

    async function cancelHQEdit() {
      if (editQueuedForEngine) {
        cancelQueuedEdit();
        return;
      }
      const btn = document.getElementById("cancelHQBtn");
      btn.disabled = true;
      btn.textContent = tr("Cancellation requested...", "Annulation demandée...");
      editCancellationRequested = true;
      try {
        await api("/api/edit/cancel", { method: "POST" });
        document.getElementById("procLog").textContent += tr(
         "\nStopping the render immediately...",
         "\nArrêt immédiat du rendu demandé..."
        );
      } catch (err) {
        editCancellationRequested = false;
        showToast(tr("Error: ", "Erreur : ") + err.message, "err");
        btn.disabled = false;
        btn.textContent = language === "en" ? "Stop processing" : "Arrêter le traitement";
      }
    }

    async function sendSingleImageApi(path, imageBlob, fields) {
      if (imageTransport === "multipart") {
        const form = new FormData();
        form.append("image", imageBlob, "image.png");
        Object.entries(fields || {}).forEach(([key, value]) => {
          form.append(key, typeof value === "object" && value !== null ? JSON.stringify(value) : String(value == null ? "" : value));
        });
        return api(`${path}-multipart`, { method: "POST", body: form });
      }
      const imageData = await blobToDataUrl(imageBlob);
      return api(path, {
        method: "POST",
        body: { ...fields, image_b64: imageData },
      });
    }

    function updateUpscaleSelection() {
      const slider = document.getElementById("upscaleFactorSlider");
      const rawFactor = Number(slider.value);
      const factor = rawFactor >= 3 ? 4 : 2;
      slider.value = String(factor);
      const currentW = imgCanvas.width || 0;
      const currentH = imgCanvas.height || 0;
      const targetW = currentW * factor;
      const targetH = currentH * factor;
      document.getElementById("upscaleFactorLabel").textContent = `×${factor}`;
      document.getElementById("upscaleCurrentSize").textContent =
        `${currentW} × ${currentH} px (${formatMegapixels(currentW * currentH)})`;
      document.getElementById("upscaleTargetSize").textContent =
        `${targetW} × ${targetH} px (${formatMegapixels(targetW * targetH)})`;
    }

    function openUpscaleModal() {
      if (!imageLoaded || isProcessing || updateBlocksGpuWork()) return;
      const slider = document.getElementById("upscaleFactorSlider");
      slider.value = "2";
      updateUpscaleSelection();
      const modal = document.getElementById("upscaleModal");
      modal.classList.add("open");
      openDialog(modal);
    }

    function closeUpscaleModal() {
      closeDialog(document.getElementById("upscaleModal"));
    }

    function confirmUpscaleImage() {
      if (!imageLoaded || isProcessing || updateBlocksGpuWork()) return;
      const slider = document.getElementById("upscaleFactorSlider");
      const factor = Number(slider.value) >= 3 ? 4 : 2;
      closeUpscaleModal();
      runUpscale(factor);
    }

    async function runUpscale(scaleFactor) {
      if (!imageLoaded || isProcessing || updateBlocksGpuWork()) return;
      const factor = Number(scaleFactor) === 4 ? 4 : 2;
      const s = readSettingsFromForm();
      if (compareActive) toggleCompare(false);

      editCancellationRequested = false;
      document.getElementById("procLog").textContent = tr(
        `Preparing ×${factor} upscale with Kandinsky ImageSR...`,
        `Préparation de l'agrandissement ×${factor} avec Kandinsky ImageSR...`
      );
      document.getElementById("cancelHQBtn").style.display = "inline-flex";
      setProcessingState(
        true,
        tr(
          `Upscaling ×${factor} (Kandinsky ImageSR)...`,
          `Agrandissement ×${factor} (Kandinsky ImageSR)...`
        )
      );

      try {
        const imageBlob = await canvasToBlob(imgCanvas);
        const data = await sendSingleImageApi("/api/upscale", imageBlob, {
          scale_factor: factor,
          settings: s,
        });

        if (data && !(data instanceof Blob) && data.telemetry) {
          renderTelemetry(data.telemetry);
        }
        if (compareActive) toggleCompare(false);

        const resultBlob = data instanceof Blob
          ? data
          : data.result_b64
            ? dataUrlToBlob(data.result_b64)
            : null;
        if (!resultBlob || !resultBlob.type.startsWith("image/")) {
          throw new Error(tr("The server did not return a valid PNG image.", "Le serveur n'a pas renvoyé une image PNG valide."));
        }

        const resultUrl = URL.createObjectURL(resultBlob);
        let outWidth = 0;
        let outHeight = 0;
        try {
          const outImg = await loadImage(resultUrl);
          outWidth = outImg.width;
          outHeight = outImg.height;
          imgCanvas.width = outWidth;
          imgCanvas.height = outHeight;
          maskCanvas.width = outWidth;
          maskCanvas.height = outHeight;
          imgCtx.clearRect(0, 0, outWidth, outHeight);
          imgCtx.drawImage(outImg, 0, 0, outWidth, outHeight);
          maskCtx.clearRect(0, 0, outWidth, outHeight);
          configureBrushSizeForImage(outWidth, outHeight);
          applyZoom();
        } finally {
          URL.revokeObjectURL(resultUrl);
        }

        const newId = `v${nextVersionNum}`;
        const newLabel = `Version ${nextVersionNum}`;
        nextVersionNum += 1;

        const newVersion = createVersionObject({
          id: newId,
          label: newLabel,
          prompt: tr(
            `Upscale ×${factor} (${outWidth}×${outHeight} px)`,
            `Agrandissement ×${factor} (${outWidth}×${outHeight} px)`
          ),
          width: outWidth,
          height: outHeight,
          createdAt: new Date().toLocaleTimeString(language === "en" ? "en-US" : "fr-FR", { hour: "2-digit", minute: "2-digit" }),
          durationMs: data.telemetry ? data.telemetry.last_inference_ms : null,
          region: data.telemetry ? data.telemetry.last_edit_region : null,
        }, resultBlob);
        versions.push(newVersion);
        activeVersionId = newId;
        pruneVersionBudget();
        await pushHistory();
        renderVersionsPanel();

        if (data && !(data instanceof Blob) && data.models_restoring) {
          modelsRestoring = true;
        }
        showToast(
          tr(
            `Image upscaled ×${factor} (${outWidth} × ${outHeight} px).`,
            `Image agrandie ×${factor} (${outWidth} × ${outHeight} px).`
          ),
          "ok"
        );
        playCompletionSound(s.completion_sound);
      } catch (err) {
        if (editCancellationRequested) {
          showToast(tr("Upscale cancelled.", "Agrandissement annulé."), "info");
        } else {
          showToast(tr("Error: ", "Erreur : ") + err.message, "err");
        }
      } finally {
        const cancelBtn = document.getElementById("cancelHQBtn");
        cancelBtn.disabled = false;
        cancelBtn.textContent = language === "en" ? "Stop processing" : "Arrêter le traitement";
        cancelBtn.style.display = "none";
        serverProcessing = false;
        editCancellationRequested = false;
        setProcessingState(false);
      }
    }
