    function setProcessingState(active, titleText = "Retouche IA en cours...") {
      const nextActive = Boolean(active);
      const overlay = document.getElementById("processingOverlay");
      document.getElementById("procTitle").textContent = translateRuntimeText(titleText);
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

      const editControls = document.querySelectorAll(
        ".mask-toolbar button, .mask-toolbar input, #applyBtn, #promptHelperBtn"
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

    function cycleReferenceCount() {
      referenceCount = referenceCount >= 4 ? 1 : referenceCount + 1;
      document.getElementById("referenceCountBtn").textContent = tr(
        `References x${referenceCount}`,
        `Références x${referenceCount}`
      );
    }

    async function runEdit() {
      if (!modelReady || !imageLoaded || isProcessing || resolutionCheckPending) return;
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
      document.getElementById("procLog").textContent = tr("Preparing the crop and starting GPU inference...", "Préparation du crop et lancement de l'inférence GPU...");
      document.getElementById("cancelHQBtn").style.display = "inline-flex";
      setProcessingState(true, tr("AI edit in progress (FIBO 2.0)...", "Retouche IA en cours (FIBO 2.0)..."));

      try {
        const payload = {
          prompt: promptText,
          steps: s.steps,
          seed: s.seed,
          reference_count: referenceCount,
          settings: s,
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
        pruneVersionBudget();
        await pushHistory();

        renderVersionsPanel();
        const durTxt = newVersion.durationMs ? tr(
          ` in ${(newVersion.durationMs / 1000).toFixed(1)} s`,
          ` en ${(newVersion.durationMs / 1000).toFixed(1)} s`
        ) : "";
        showToast(tr(`${newLabel} created${durTxt}!`, `${newLabel} créée${durTxt} !`), "ok");
        playCompletionSound(s.completion_sound);
      } catch (err) {
        if (editCancellationRequested) {
          showToast(tr("Render stopped.", "Rendu arrêté."), "info");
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
