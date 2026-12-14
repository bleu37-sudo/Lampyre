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
      }
      requestAnimationFrame(keepProcessingOverlayInViewport);

      const editControls = document.querySelectorAll(
        ".mask-toolbar button, .mask-toolbar input, #applyBtn, #promptEditorShell button, #promptEditorShell input, #renderCountDecreaseBtn, #renderCountIncreaseBtn"
      );
      editControls.forEach((el) => {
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

    async function runEdit() {
      if (
        !modelReady ||
        !imageLoaded ||
        isProcessing ||
        updateBlocksGpuWork() ||
        resolutionCheckPending
      ) return;
      resolutionCheckPending = true;
      const promptText = document.getElementById("promptInput").value.trim();
      const s = readSettingsFromForm();
      const hasMask = maskHasPixels();

      if (!hasMask && !promptText) {
        resolutionCheckPending = false;
        showToast(tr(
          "No mask is selected and the prompt is empty. Draw an area or describe an edit for the whole image.",
          "Aucun masque sélectionné et prompt vide : dessinez une zone ou décrivez la retouche de l'image entière."
        ), "err");
        return;
      }
      if (!hasMask && !window.confirm(
        tr(
          "No mask is drawn. With this prompt, Lampyre will process the whole image. Continue?",
          "Aucun masque n'est dessiné. Avec ce prompt, Lampyre traitera l'image entière. Continuer ?"
        )
      )) {
        resolutionCheckPending = false;
        return;
      }

      setProcessingState(true, "Estimation de la résolution...");
      let imageBlob;
      let maskBlob;

      try {
        [imageBlob, maskBlob] = await Promise.all([
          canvasToBlob(imgCanvas),
          canvasToBlob(createBinaryMaskCanvas()),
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
            settings: { ...s, seed: renderSeed },
            resolution_policy: "native",
          };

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
          const resultUrl = URL.createObjectURL(resultBlob);
          try {
            const outImg = await loadImage(resultUrl);
            imgCtx.clearRect(0, 0, imgCanvas.width, imgCanvas.height);
            imgCtx.drawImage(outImg, 0, 0, imgCanvas.width, imgCanvas.height);
            maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
          } finally {
            URL.revokeObjectURL(resultUrl);
          }

          const newId = `v${nextVersionNum}`;
          const newLabel = `Version ${nextVersionNum}`;
          nextVersionNum += 1;

          const newVersion = createVersionObject({
            id: newId,
            label: newLabel,
            prompt: promptText || tr("AI erase / fill", "Effacement / remplissage IA"),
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
        applyBtn.textContent = tr("Apply", "Appliquer");
        const cancelBtn = document.getElementById("cancelHQBtn");
        cancelBtn.disabled = false;
        cancelBtn.textContent = language === "en" ? "Request cancellation" : "Demander l'annulation";
        cancelBtn.style.display = "none";
        serverProcessing = false;
        editCancellationRequested = false;
        setProcessingState(false);
      }
    }

    async function cancelHQEdit() {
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
        btn.textContent = language === "en" ? "Request cancellation" : "Demander l'annulation";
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
          createdAt: new Date().toLocaleTimeString(language === "en" ? "en-US" : "fr-FR", { hour: "2-digit", minute: "2-digit" }),
          durationMs: data.telemetry ? data.telemetry.last_inference_ms : null,
          region: data.telemetry ? data.telemetry.last_edit_region : null,
        }, resultBlob);
        versions.push(newVersion);
        activeVersionId = newId;
        pruneVersionBudget();
        await pushHistory();
        renderVersionsPanel();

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
        cancelBtn.textContent = language === "en" ? "Request cancellation" : "Demander l'annulation";
        cancelBtn.style.display = "none";
        serverProcessing = false;
        editCancellationRequested = false;
        setProcessingState(false);
      }
    }
