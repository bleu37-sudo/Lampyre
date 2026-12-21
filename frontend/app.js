    const imgCanvas = document.getElementById("imageCanvas");
    const progressCanvas = document.getElementById("progressCanvas");
    const maskCanvas = document.getElementById("maskCanvas");
    const imgCtx = imgCanvas.getContext("2d");
    const progressCtx = progressCanvas.getContext("2d");
    const maskCtx = maskCanvas.getContext("2d");

    const brushSizeInput = document.getElementById("brushSize");
    const brushSizeLabel = document.getElementById("brushSizeLabel");
    const maskHueInput = document.getElementById("maskHue");
    const brushCursor = document.getElementById("brushCursor");

    let mode = "brush";
    let drawing = false;
    let modelReady = false;
    let modelLoading = true;
    let modelsRestoring = false;
    let editQueuedForEngine = false;
    let editQueuedAt = 0;
    let imageLoaded = false;
    let isProcessing = false;
    let serverProcessing = false;
    let updateInProgress = false;
    let updatePendingRestart = false;
    let compareActive = false;
    let compareDragging = false;
    let settingsSyncedOnce = false;
    let currentFileBaseName = "Lampyre";
    let zoomScale = 0; // 0 = ajusté à l'écran
    let lassoPoints = [];
    let rectangleStart = null;
    let rectangleEnd = null;
    let fitScale = 1;
    let importGeneration = 0;
    let restoreGeneration = 0;
    let versionSelectionGeneration = 0;
    let panning = false;
    let renderCount = 1;
    let panStartX = 0;
    let panStartY = 0;
    let panStartScrollLeft = 0;
    let panStartScrollTop = 0;

    // Les versions utilisent des Blob + URL.createObjectURL afin d'éviter la copie base64.
    let versions = [];
    let activeVersionId = null;
    let nextVersionNum = 1;
    const MAX_VERSIONS = 20;
    const MAX_VERSION_BYTES = 256 * 1024 * 1024;
    const MAX_HISTORY_BYTES = 192 * 1024 * 1024;

    // Pile Annuler / Rétablir pour les tracés de masque et retouches
    const historyStack = [];
    const redoStack = [];
    const MAX_HISTORY = 20;

    let procTimerInterval = null;
    let procStartMs = 0;
    let updatePopupShown = false;
    let resolutionDecisionResolve = null;
    let resolutionCheckPending = false;
    let editCancellationRequested = false;
    let sessionToken = "";
    let sessionTokenHeader = "X-Lampyre-Session-Token";
    let imageTransport = "json";
    let language = "fr";
    let activeDialog = null;
    let focusBeforeDialog = null;
    let historyCaptureSequence = 0;
    let documentResolutionPolicy = "native";
    let documentSourceSize = null;
    let documentWorkSize = null;

    function showToast(msg, type = "info") {
      const container = document.getElementById("toastContainer");
      const el = document.createElement("div");
      el.className = "toast" + (type === "ok" ? " ok" : type === "err" ? " err" : "");
      el.textContent = msg;
      container.appendChild(el);
      setTimeout(() => {
        el.style.opacity = "0";
        el.style.transition = "opacity 0.25s ease";
        setTimeout(() => el.remove(), 260);
      }, 3200);
    }

    function escapeHtml(str) {
      return String(str || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function openDialog(dialog) {
      if (!dialog) return;
      if (activeDialog && activeDialog !== dialog) closeDialog(activeDialog, false);
      focusBeforeDialog = document.activeElement;
      activeDialog = dialog;
      dialog.setAttribute("aria-hidden", "false");
      requestAnimationFrame(() => {
        const focusable = dialog.querySelector(
          'button:not(:disabled), input:not(:disabled), textarea:not(:disabled), select:not(:disabled), [href], [tabindex]:not([tabindex="-1"])'
        );
        if (focusable) focusable.focus();
      });
    }

    function closeDialog(dialog, restoreFocus = true) {
      if (!dialog) return;
      dialog.classList.remove("open");
      dialog.setAttribute("aria-hidden", "true");
      if (activeDialog === dialog) activeDialog = null;
      if (restoreFocus && focusBeforeDialog && typeof focusBeforeDialog.focus === "function") {
        focusBeforeDialog.focus();
      }
      focusBeforeDialog = null;
    }

    document.addEventListener("keydown", (event) => {
      if (!activeDialog || event.key !== "Escape") return;
      event.preventDefault();
      if (activeDialog.id === "promptHelperModal") closePromptHelper();
      else if (activeDialog.id === "resolutionModal") chooseImageResolution(false);
      else if (activeDialog.id === "upscaleModal") closeUpscaleModal();
      else closeDialog(activeDialog);
    });

    document.addEventListener("keydown", (event) => {
      if (!activeDialog || event.key !== "Tab") return;
      const focusable = Array.from(activeDialog.querySelectorAll(
        'button:not(:disabled), input:not(:disabled), textarea:not(:disabled), select:not(:disabled), [href], [tabindex]:not([tabindex="-1"])'
      )).filter((element) => element.offsetParent !== null);
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    });

    brushSizeInput.addEventListener("input", () => {
      brushSizeLabel.textContent = `${brushSizeInput.value} px`;
      updateBrushCursorSize();
    });

    maskHueInput.addEventListener("input", () => {
      maskCanvas.style.filter = `hue-rotate(${maskHueInput.value}deg)`;
    });

    document.getElementById("promptInput").addEventListener("keydown", (e) => {
      const expanded = document.getElementById("promptEditorShell").classList.contains("expanded");
      if (
        e.key === "Enter"
        && !e.shiftKey
        && !e.ctrlKey
        && !e.metaKey
        && !expanded
      ) {
        e.preventDefault();
        if (!isProcessing && (modelReady || modelLoading) && imageLoaded) runEdit();
      }
    });

    function toggleSettingsDrawer() {
      const drawer = document.getElementById("settingsDrawer");
      const btn = document.getElementById("settingsToggleBtn");
      const open = drawer.classList.toggle("open");
      btn.classList.toggle("active", open);
    }

    function toggleVersionsPanel(forceOpen = null) {
      const panel = document.getElementById("versionsPanel");
      const btn = document.getElementById("versionsToggleBtn");
      const open = forceOpen !== null ? Boolean(forceOpen) : !panel.classList.contains("open");
      panel.classList.toggle("open", open);
      btn.classList.toggle("active", open);
    }

    function setMode(newMode) {
      if (isProcessing) return;
      mode = newMode;
      document.getElementById("brushBtn").classList.toggle("active", mode === "brush");
      document.getElementById("eraserBtn").classList.toggle("active", mode === "eraser");
      document.getElementById("lassoBtn").classList.toggle("active", mode === "lasso");
      document.getElementById("rectangleBtn").classList.toggle("active", mode === "rectangle");
      brushCursor.classList.toggle("eraser", mode === "eraser");
      maskCanvas.classList.toggle("lasso-mode", mode === "lasso");
      maskCanvas.classList.toggle("rectangle-mode", mode === "rectangle");
      brushCursor.style.display = "none";
      lassoPoints = [];
      rectangleStart = null;
      rectangleEnd = null;
      document.getElementById("selectionRectangle").style.display = "none";
    }

    function getFitScale() {
      const ws = document.getElementById("workspace");
      const rect = ws.getBoundingClientRect();
      if (!rect.width || !rect.height || !imgCanvas.width || !imgCanvas.height) return 1;
      const gutter = 24;
      return Math.max(
        0.02,
        Math.min(
          1,
          Math.max(1, rect.width - gutter) / imgCanvas.width,
          Math.max(1, rect.height - gutter) / imgCanvas.height
        )
      );
    }

    function applyZoom() {
      const ws = document.getElementById("workspace");
      const label = document.getElementById("zoomLabel");
      if (!imageLoaded || zoomScale <= 0) {
        ws.classList.remove("zoomed");
        fitScale = getFitScale();
        imgCanvas.style.width = imageLoaded ? `${Math.round(imgCanvas.width * fitScale)}px` : "";
        imgCanvas.style.height = imageLoaded ? `${Math.round(imgCanvas.height * fitScale)}px` : "";
        label.textContent = tr("Fit", "Ajusté");
      } else {
        ws.classList.add("zoomed");
        imgCanvas.style.width = `${Math.round(imgCanvas.width * zoomScale)}px`;
        imgCanvas.style.height = `${Math.round(imgCanvas.height * zoomScale)}px`;
        label.textContent = `${Math.round(zoomScale * 100)}%`;
      }
      updateBrushCursorSize();
    }

    function adjustZoom(delta, anchor = null) {
      if (!imageLoaded) return;
      fitScale = getFitScale();
      const previousRect = anchor ? imgCanvas.getBoundingClientRect() : null;
      const anchorX = previousRect
        ? (anchor.clientX - previousRect.left) / previousRect.width
        : 0;
      const anchorY = previousRect
        ? (anchor.clientY - previousRect.top) / previousRect.height
        : 0;
      if (zoomScale <= 0) {
        const rect = previousRect || imgCanvas.getBoundingClientRect();
        zoomScale = rect.width / Math.max(1, imgCanvas.width);
      }
      const requestedScale = Math.round((zoomScale + delta) * 20) / 20;
      if (delta < 0 && requestedScale <= fitScale) {
        resetZoom();
        return;
      }
      zoomScale = Math.max(0.2, Math.min(4.0, requestedScale));
      applyZoom();
      if (anchor) {
        const ws = document.getElementById("workspace");
        const nextRect = imgCanvas.getBoundingClientRect();
        ws.scrollLeft += nextRect.left + nextRect.width * anchorX - anchor.clientX;
        ws.scrollTop += nextRect.top + nextRect.height * anchorY - anchor.clientY;
      }
    }

    function resetZoom() {
      if (!imageLoaded) return;
      zoomScale = 0;
      applyZoom();
    }

    const workspace = document.getElementById("workspace");
    if ("ResizeObserver" in window) {
      const workspaceResizeObserver = new ResizeObserver(() => {
        if (imageLoaded && zoomScale <= 0) applyZoom();
      });
      workspaceResizeObserver.observe(workspace);
    } else {
      window.addEventListener("resize", () => {
        if (imageLoaded && zoomScale <= 0) applyZoom();
      });
    }

    workspace.addEventListener(
      "wheel",
      (e) => {
        if (!imageLoaded) return;
        e.preventDefault();
        adjustZoom(e.deltaY < 0 ? 0.15 : -0.15, e);
      },
      { passive: false }
    );

    workspace.addEventListener("mousedown", (e) => {
      if (
        e.button !== 1 ||
        !imageLoaded ||
        zoomScale <= 0 ||
        !document.getElementById("canvasStage").contains(e.target)
      ) {
        return;
      }

      e.preventDefault();
      panning = true;
      panStartX = e.clientX;
      panStartY = e.clientY;
      panStartScrollLeft = workspace.scrollLeft;
      panStartScrollTop = workspace.scrollTop;
      workspace.classList.add("panning");
      brushCursor.style.display = "none";
    });

    workspace.addEventListener("auxclick", (e) => {
      if (e.button === 1) e.preventDefault();
    });

    function updateBrushCursorSize() {
      if (!imageLoaded) return;
      const rect = maskCanvas.getBoundingClientRect();
      if (!rect.width || !maskCanvas.width) return;
      const scale = rect.width / maskCanvas.width;
      const px = Math.max(6, Number(brushSizeInput.value) * scale);
      brushCursor.style.width = `${px}px`;
      brushCursor.style.height = `${px}px`;
    }

    function configureBrushSizeForImage(width, height) {
      const maxBrushSize = Math.max(1, Math.floor(Math.max(width, height) / 4));
      const minBrushSize = Math.min(6, maxBrushSize);
      brushSizeInput.min = String(minBrushSize);
      brushSizeInput.max = String(maxBrushSize);
      brushSizeInput.value = String(
        Math.min(maxBrushSize, Math.max(minBrushSize, Number(brushSizeInput.value)))
      );
      brushSizeLabel.textContent = `${brushSizeInput.value} px`;
    }

    document.addEventListener("keydown", (e) => {
      if (isProcessing) return;
      const tag = (e.target && e.target.tagName) || "";
      const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !e.shiftKey) {
        if (!typing) {
          e.preventDefault();
          undo();
        }
      } else if (
        (e.ctrlKey || e.metaKey) &&
        (e.key.toLowerCase() === "y" || (e.shiftKey && e.key.toLowerCase() === "z"))
      ) {
        if (!typing) {
          e.preventDefault();
          redo();
        }
      } else if (!typing && imageLoaded) {
        if (e.key.toLowerCase() === "b") setMode("brush");
        else if (e.key.toLowerCase() === "e") setMode("eraser");
        else if (e.key.toLowerCase() === "l") setMode("lasso");
        else if (e.key.toLowerCase() === "r") setMode("rectangle");
        else if (e.key === "[") {
          brushSizeInput.value = String(
            Math.max(Number(brushSizeInput.min), Number(brushSizeInput.value) - 8)
          );
          brushSizeLabel.textContent = `${brushSizeInput.value} px`;
          updateBrushCursorSize();
        } else if (e.key === "]") {
          brushSizeInput.value = String(
            Math.min(Number(brushSizeInput.max), Number(brushSizeInput.value) + 8)
          );
          brushSizeLabel.textContent = `${brushSizeInput.value} px`;
          updateBrushCursorSize();
        }
      }
    });

    function updateBlocksGpuWork() {
      return updateInProgress || updatePendingRestart;
    }

    function renderUpdateStatus(update) {
      if (!update) return;
      const wasDownloading = updateInProgress;
      updateInProgress = !!update.downloading;
      updatePendingRestart = !!update.pending_restart;

      document.getElementById("updateCurrentVersion").textContent = update.current_version || "--";
      document.getElementById("updateLatestVersion").textContent = update.latest_version || "--";

      const message = document.getElementById("updateMessage");
      const checkBtn = document.getElementById("checkUpdateBtn");
      const installBtn = document.getElementById("installUpdateBtn");
      const restartBtn = document.getElementById("restartUpdateBtn");

      checkBtn.disabled = !!update.downloading;
      installBtn.disabled = !update.update_available || !!update.downloading || !!update.pending_restart;
      restartBtn.disabled = !update.pending_restart;
      updateActionButtons();
      updatePromptEditorControls();

      if (update.error) {
        message.textContent = tr("Error: ", "Erreur : ") + translateRuntimeText(update.error);
      } else if (update.downloading) {
        message.textContent = tr("Downloading and installing the update...", "Téléchargement et installation de la mise à jour...");
      } else if (update.pending_restart) {
        message.textContent = tr("Update ready. Restart Lampyre.", "Mise à jour prête. Redémarrez Lampyre.");
        installBtn.disabled = true;
      } else if (update.update_available) {
        message.textContent = tr("A new version is available.", "Une nouvelle version est disponible.");
      } else if (update.latest_version) {
        message.textContent = tr("Lampyre is up to date.", "Lampyre est à jour.");
      } else {
        message.textContent = tr("Checking automatically at startup.", "Vérification automatique au démarrage.");
      }

      if (wasDownloading && !update.downloading) {
        if (update.pending_restart) {
          showToast(
            tr(
              "Update installed. You can restart Lampyre now.",
              "Mise à jour installée. Vous pouvez maintenant redémarrer Lampyre."
            ),
            "ok"
          );
        } else if (update.error) {
          showToast(tr("Update failed: ", "Échec de la mise à jour : ") + update.error, "err");
        }
      }
    }

    async function checkForUpdate() {
      const btn = document.getElementById("checkUpdateBtn");
      btn.disabled = true;
      try {
        const data = await api("/api/update/check", { cache: "no-store" });
        renderUpdateStatus(data);
        if (!data.error && data.update_available) {
          showToast(tr("New version available: ", "Nouvelle version disponible : ") + data.latest_version, "ok");
        } else if (!data.error) {
          showToast(tr("No update is available.", "Aucune mise à jour disponible."), "ok");
        }
      } catch (e) {
        showToast(tr("Unable to check for updates: ", "Impossible de vérifier les mises à jour : ") + e.message, "err");
      } finally {
        btn.disabled = updateInProgress;
      }
    }

    async function installUpdate() {
      if (isProcessing) {
        showToast(tr("Wait for processing to finish before updating.", "Attendez la fin du traitement avant la mise à jour."), "err");
        return;
      }
      const installBtn = document.getElementById("installUpdateBtn");
      installBtn.disabled = true;
      try {
        const data = await api("/api/update/install", { method: "POST" });
        if (data.started) updateInProgress = true;
        updateActionButtons();
        showToast(
          translateRuntimeText(data.message) ||
          tr("Update is running in the background.", "Mise à jour en cours en arrière-plan."),
          "ok"
        );
      } catch (e) {
        showToast(tr("Update failed: ", "Échec de la mise à jour : ") + e.message, "err");
        await checkForUpdate();
      }
    }

    async function restartAfterUpdate() {
      try {
        await api("/api/update/restart", { method: "POST" });
        showToast(tr("Restarting...", "Redémarrage en cours..."), "ok");
      } catch (error) {
        showToast(tr("Unable to restart automatically: ", "Impossible de redémarrer automatiquement : ") + error.message, "err");
      }
    }

    function openUpdatePopup(update) {
      if (
        !update ||
        !update.update_available ||
        update.downloading ||
        update.pending_restart ||
        updatePopupShown
      ) return;
      updatePopupShown = true;
      document.getElementById("popupUpdateCurrent").textContent = update.current_version || "--";
      document.getElementById("popupUpdateLatest").textContent = update.latest_version || "--";
      document.getElementById("popupUpdateStatus").textContent =
        tr("This update is optional: you can continue with this version.", "Cette mise à jour est facultative : vous pouvez continuer avec cette version.");
      document.getElementById("popupUpdateNowBtn").disabled = false;
      document.getElementById("popupUpdateLaterBtn").disabled = false;
      const modal = document.getElementById("updateModal");
      modal.classList.add("open");
      openDialog(modal);
    }

    function closeUpdatePopup() {
      closeDialog(document.getElementById("updateModal"));
    }

    async function installUpdateFromPopup() {
      if (isProcessing) {
        document.getElementById("popupUpdateStatus").textContent =
          tr("Wait for GPU processing to finish before updating.", "Attendez la fin du traitement GPU avant de mettre à jour.");
        showToast(tr("Wait for processing to finish before updating.", "Attendez la fin du traitement avant la mise à jour."), "err");
        return;
      }

      const nowBtn = document.getElementById("popupUpdateNowBtn");
      const laterBtn = document.getElementById("popupUpdateLaterBtn");
      const status = document.getElementById("popupUpdateStatus");
      nowBtn.disabled = true;
      laterBtn.disabled = true;
      status.textContent = tr("Downloading and installing the update...", "Téléchargement et installation de la mise à jour...");

      try {
        const installData = await api("/api/update/install", { method: "POST" });
        if (installData.started) updateInProgress = true;
        closeUpdatePopup();
        updateActionButtons();
        showToast(
          tr(
            "The update is running in the background. The interface remains available.",
            "La mise à jour s’exécute en arrière-plan. L’interface reste disponible."
          ),
          "ok"
        );
      } catch (e) {
        status.textContent = tr("Failed: ", "Échec : ") + e.message;
        nowBtn.disabled = false;
        laterBtn.disabled = false;
        showToast(tr("Update failed: ", "Échec de la mise à jour : ") + e.message, "err");
        await checkForUpdate();
      }
    }

    async function pollStatus() {
      const statusRequestedAt = Date.now();
      try {
        const data = await api("/api/status?t=" + Date.now(), { cache: "no-store" });
        configureSessionFromStatus(data);
        applySessionRole(data);

        const appVersion = document.getElementById("appVersion");
        const version = String(data.app_version || "").trim().replace(/^v/i, "");
        appVersion.textContent = version ? `v${version}` : "v--";

        if (data.update) renderUpdateStatus(data.update);
        if (data.update) openUpdatePopup(data.update);

        const queue = data.queue || {};
        const othersWaiting = Number(queue.queued) || 0;
        const gpuBusyText = data.gpu_busy && !data.processing
          ? tr(
            ` · busy (${othersWaiting} waiting)`,
            ` · occupé (${othersWaiting} en attente)`
          )
          : "";
        document.getElementById("gpuBadge").textContent =
          (data.cuda_available ? `GPU : ${data.gpu}` : `Mode : ${data.gpu}`) + gpuBusyText;
        const computerBadge = document.getElementById("computerBadge");
        computerBadge.hidden = !data.web_service;
        computerBadge.textContent = data.web_service
          ? `Serveur : ${data.in_docker ? "(docker)" : (data.computer_name || tr("Unknown", "Inconnu"))}`
          : "";
        document.getElementById("splashMsg").textContent = translateRuntimeText(data.message);

        try {
          if (!settingsSyncedOnce && data.settings) {
            applySettingsToForm(data.settings);
            settingsSyncedOnce = true;
          }
        } catch (_) {}

        try {
          if (data.telemetry) renderTelemetry(data.telemetry);
        } catch (_) {}

        try {
          if (data.hf_model_url) document.getElementById("linkModel").href = data.hf_model_url;
          if (data.hf_tokens_url) document.getElementById("linkTokens").href = data.hf_tokens_url;
        } catch (_) {}

        if (Array.isArray(data.logs)) {
          const logBox = document.getElementById("splashLogs");
          logBox.textContent = data.logs.map(translateRuntimeText).join("\n");
          logBox.scrollTop = logBox.scrollHeight;

          if (isProcessing || data.processing) {
            const procLog = document.getElementById("procLog");
            procLog.textContent = data.logs.slice(-6).map(translateRuntimeText).join("\n");
            procLog.scrollTop = procLog.scrollHeight;
          }
        }

        // Synchronise le verrouillage si cette session a déjà un traitement
        // (par exemple après un rechargement de la page).
        if (data.processing && !isProcessing) {
          serverProcessing = true;
          setProcessingState(true, tr("GPU processing in progress...", "Traitement GPU en cours..."));
          document.getElementById("cancelHQBtn").style.display = "inline-flex";
        } else if (!data.processing && serverProcessing && isProcessing) {
          serverProcessing = false;
          setProcessingState(false);
          document.getElementById("cancelHQBtn").style.display = "none";
        }
        if (serverProcessing) handleJobQueueUpdate(data.active_job);

        syncPromptReady(data);
        modelsRestoring = Boolean(data.models_restoring);
        if (data.state === "ready") {
          modelReady = true;
          modelLoading = false;
          const splash = document.getElementById("splashScreen");
          if (splash) {
            splash.classList.remove("compact");
            splash.style.display = "none";
          }
          updateActionButtons();
          if (!modelsRestoring && !data.processing) {
            resumeQueuedEditWhenEngineReady(statusRequestedAt);
          }
        } else if (data.state === "needs_auth") {
          modelReady = false;
          modelLoading = false;
          if (editQueuedForEngine) cancelQueuedEdit(
            tr(
              "The queued edit was cancelled because authentication is required.",
              "La retouche en attente a été annulée car une authentification est requise."
            )
          );
          const splash = document.getElementById("splashScreen");
          splash.classList.remove("compact");
          splash.style.display = "flex";
          document.getElementById("splashSpinner").style.display = "none";
          if (data.is_admin) {
            document.getElementById("splashTitle").textContent = tr("Hugging Face browser sign-in required", "Connexion navigateur Hugging Face requise");
            document.getElementById("authCard").style.display = "block";
          } else {
            document.getElementById("splashTitle").textContent = tr(
              "The model is not available yet. The administrator must finish the Hugging Face setup.",
              "Le modèle n'est pas encore disponible. L'administrateur doit terminer la configuration Hugging Face."
            );
            document.getElementById("authCard").style.display = "none";
          }
        } else if (data.state === "error") {
          modelReady = false;
          modelLoading = false;
          if (editQueuedForEngine) cancelQueuedEdit(
            tr(
              "The queued edit was cancelled because the engine could not be restored.",
              "La retouche en attente a été annulée car le moteur n'a pas pu être restauré."
            )
          );
          const splash = document.getElementById("splashScreen");
          splash.classList.remove("compact");
          splash.style.display = "flex";
          document.getElementById("splashSpinner").style.display = "none";
          document.getElementById("splashTitle").textContent = tr("Initialization error", "Erreur lors de l'initialisation");
          document.getElementById("authCard").style.display = "none";
        } else {
          modelReady = false;
          modelLoading = true;
          const splash = document.getElementById("splashScreen");
          splash.classList.add("compact");
          splash.style.display = "flex";
          document.getElementById("splashSpinner").style.display = "block";
          document.getElementById("splashTitle").textContent = tr("Preparing Lampyre...", "Préparation de Lampyre...");
          document.getElementById("authCard").style.display = "none";
          if (!isProcessing) updateActionButtons();
        }
      } catch (err) {
        const logBox = document.getElementById("splashLogs");
        logBox.textContent = tr("[Waiting for server response] ", "[Attente réponse serveur] ") + err.message;
      }

      setTimeout(pollStatus, 1000);
    }

    function applySessionRole(data) {
      document.body.classList.toggle("is-admin", Boolean(data.is_admin));
      document.getElementById("adminLoginBox").hidden = !data.admin_login_available;
    }

    async function submitAdminCode() {
      const input = document.getElementById("adminCodeInput");
      const errEl = document.getElementById("adminLoginErr");
      const btn = document.getElementById("adminLoginBtn");
      const code = input.value.trim();
      errEl.textContent = "";
      if (!code) {
        errEl.textContent = tr("Enter the administrator code.", "Saisissez le code administrateur.");
        return;
      }
      btn.disabled = true;
      try {
        await api("/api/admin/login", { method: "POST", body: { code } });
        input.value = "";
        settingsSyncedOnce = false;
        showToast(tr("Administrator access granted.", "Accès administrateur accordé."), "ok");
      } catch (error) {
        errEl.textContent = tr("Error: ", "Erreur : ") + error.message;
      } finally {
        btn.disabled = false;
      }
    }

    async function openHfInBrowser() {
      window.open("https://huggingface.co/login", "_blank", "noopener");
      window.open("https://huggingface.co/briaai/Fibo-2.0-edit-turbo", "_blank", "noopener");
      try {
        await api("/api/open-hf-browser", { method: "POST" });
      } catch (error) {
        showToast(tr("Unable to open locally: ", "Ouverture locale impossible : ") + error.message, "err");
      }
    }

    async function submitAuth() {
      const tokenVal = document.getElementById("hfTokenInput").value.trim();
      const errEl = document.getElementById("authErr");
      errEl.textContent = "";
      if (!tokenVal) {
        errEl.textContent = tr("Please paste your Hugging Face token.", "Veuillez coller votre jeton Hugging Face.");
        return;
      }

      const btn = document.getElementById("saveTokenBtn");
      btn.disabled = true;

      try {
        await api("/api/auth", {
          method: "POST",
          body: { hf_token: tokenVal },
        });
        document.getElementById("authCard").style.display = "none";
        document.getElementById("splashSpinner").style.display = "block";
        document.getElementById("splashTitle").textContent = tr("Downloading the model...", "Téléchargement du modèle en cours...");
      } catch (e) {
        errEl.textContent = tr("Error: ", "Erreur : ") + e.message;
      } finally {
        btn.disabled = false;
      }
    }

    function updateActionButtons() {
      const gpuWorkLocked = isProcessing || modelsRestoring || updateBlocksGpuWork();
      document.getElementById("applyBtn").disabled =
        isProcessing || editQueuedForEngine || updateBlocksGpuWork()
        || !(imageLoaded && (modelReady || modelLoading));
      updateRenderCountControls();
      document.getElementById("promptHelperBtn").disabled = gpuWorkLocked || !assistantReady();
      document.getElementById("clearMaskBtn").disabled = isProcessing || !imageLoaded;
      document.getElementById("importMaskBtn").disabled = isProcessing || !imageLoaded;
      document.getElementById("saveMaskBtn").disabled = isProcessing || !imageLoaded;
      document.getElementById("invertMaskBtn").disabled = isProcessing || !imageLoaded;
      document.getElementById("maskModeBtn").disabled = isProcessing;
      document.getElementById("saveBtn").disabled = isProcessing || !imageLoaded;
      document.getElementById("closeImageBtn").disabled = isProcessing || !imageLoaded;
      document.getElementById("upscaleBtn").disabled = gpuWorkLocked || !imageLoaded;
      document.getElementById("versionsToggleBtn").disabled = !imageLoaded;
      document.getElementById("compareToggleBtn").disabled = !(imageLoaded && versions.length >= 2);
      updateHistoryButtons();
      updatePromptEditorControls();
    }

    document.getElementById("fileInput").addEventListener("change", (e) => {
      if (isProcessing) return;
      if (e.target.files && e.target.files[0]) handleFile(e.target.files[0]);
      e.target.value = "";
    });

    async function pasteImageFromClipboard() {
      if (isProcessing) return;
      if (!navigator.clipboard || typeof navigator.clipboard.read !== "function") {
        showToast(tr("Paste an image with Ctrl+V (or Cmd+V) to import it.", "Collez une image avec Ctrl+V (ou Cmd+V) pour l'importer."), "info");
        return;
      }

      try {
        const items = await navigator.clipboard.read();
        for (const item of items) {
          const imageType = item.types.find((type) => type.startsWith("image/"));
          if (!imageType) continue;
          const blob = await item.getType(imageType);
          const extension = imageType.split("/")[1].replace("jpeg", "jpg");
          handleFile(new File([blob], `${tr("pasted-image", "image-collee")}.${extension}`, { type: imageType }));
          return;
        }
        showToast(tr("No image found on the clipboard.", "Aucune image trouvée dans le presse-papiers."), "err");
      } catch (error) {
        showToast(tr(
          `Unable to read the clipboard: ${error.message}. Paste an image with Ctrl+V (or Cmd+V).`,
          `Impossible de lire le presse-papiers : ${error.message}. Collez une image avec Ctrl+V (ou Cmd+V).`
        ), "err");
      }
    }

    document.addEventListener("paste", (e) => {
      if (isProcessing || !e.clipboardData) return;
      const imageItem = Array.from(e.clipboardData.items).find((item) => item.type.startsWith("image/"));
      if (!imageItem) return;
      const imageFile = imageItem.getAsFile();
      if (!imageFile) return;
      e.preventDefault();
      handleFile(imageFile);
    });

    function closeImage() {
      if (isProcessing || !imageLoaded) return;
      importGeneration += 1;
      versionSelectionGeneration += 1;
      restoreGeneration += 1;
      imageLoaded = false;
      drawing = false;
      compareActive = false;
      zoomScale = 0;
      versions.forEach(revokeVersionAsset);
      historyStack.concat(redoStack).forEach(releaseSnapshot);
      versions = [];
      activeVersionId = null;
      nextVersionNum = 1;
      historyStack.length = 0;
      redoStack.length = 0;
      currentFileBaseName = "Lampyre";
      documentResolutionPolicy = "native";
      documentSourceSize = null;
      documentWorkSize = null;
      imgCanvas.width = maskCanvas.width = 0;
      imgCanvas.height = maskCanvas.height = 0;
      clearTileProgress();
      document.getElementById("compareOverlay").style.display = "none";
      document.getElementById("compareBar").style.display = "none";
      document.getElementById("compareToggleBtn").classList.remove("active");
      maskCanvas.classList.remove("compare-mode");
      maskCanvas.classList.toggle("lasso-mode", mode === "lasso");
      maskCanvas.classList.toggle("rectangle-mode", mode === "rectangle");
      document.getElementById("selectionRectangle").style.display = "none";
      document.getElementById("promptInput").value = "";
      collapsePromptEditor();
      document.getElementById("workspace").style.display = "none";
      document.getElementById("zoomBar").style.display = "none";
      dropBox.style.display = "block";
      brushCursor.style.display = "none";
      toggleVersionsPanel(false);
      renderVersionsPanel();
      updateActionButtons();
    }

    const mainArea = document.getElementById("mainArea");
    const contentShell = document.querySelector(".content-shell");
    const dropBox = document.getElementById("dropBox");
    const maskToolbar = document.getElementById("maskToolbar");
    const maskToolbarDragHandle = document.getElementById("maskToolbarDragHandle");
    let maskToolbarDrag = null;

    function moveMaskToolbar(clientX, clientY) {
      if (!maskToolbarDrag) return;
      const areaRect = contentShell.getBoundingClientRect();
      const toolbarRect = maskToolbar.getBoundingClientRect();
      const left = Math.max(
        0,
        Math.min(
          areaRect.width - toolbarRect.width,
          clientX - areaRect.left - maskToolbarDrag.offsetX
        )
      );
      const top = Math.max(
        0,
        Math.min(
          areaRect.height - toolbarRect.height,
          clientY - areaRect.top - maskToolbarDrag.offsetY
        )
      );
      maskToolbar.style.left = `${left}px`;
      maskToolbar.style.top = `${top}px`;
      maskToolbar.style.bottom = "auto";
    }

    maskToolbarDragHandle.addEventListener("pointerdown", (event) => {
      if (isProcessing || (event.pointerType === "mouse" && event.button !== 0)) return;
      event.preventDefault();
      const areaRect = contentShell.getBoundingClientRect();
      const toolbarRect = maskToolbar.getBoundingClientRect();
      maskToolbarDrag = {
        pointerId: event.pointerId,
        offsetX: event.clientX - toolbarRect.left,
        offsetY: event.clientY - toolbarRect.top,
      };
      maskToolbar.style.left = `${toolbarRect.left - areaRect.left}px`;
      maskToolbar.style.top = `${toolbarRect.top - areaRect.top}px`;
      maskToolbar.style.bottom = "auto";
      maskToolbar.classList.add("dragging");
      maskToolbarDragHandle.setPointerCapture(event.pointerId);
    });

    function keepMaskToolbarInBounds() {
      if (!maskToolbar.style.left || !maskToolbar.style.top) return;
      const areaRect = contentShell.getBoundingClientRect();
      const toolbarRect = maskToolbar.getBoundingClientRect();
      const left = Math.max(
        0,
        Math.min(areaRect.width - toolbarRect.width, toolbarRect.left - areaRect.left)
      );
      const top = Math.max(
        0,
        Math.min(areaRect.height - toolbarRect.height, toolbarRect.top - areaRect.top)
      );
      maskToolbar.style.left = `${left}px`;
      maskToolbar.style.top = `${top}px`;
    }

    maskToolbarDragHandle.addEventListener("pointermove", (event) => {
      if (!maskToolbarDrag || maskToolbarDrag.pointerId !== event.pointerId) return;
      moveMaskToolbar(event.clientX, event.clientY);
    });

    function stopMaskToolbarDrag(event) {
      if (!maskToolbarDrag || maskToolbarDrag.pointerId !== event.pointerId) return;
      maskToolbarDrag = null;
      maskToolbar.classList.remove("dragging");
      if (maskToolbarDragHandle.hasPointerCapture(event.pointerId)) {
        maskToolbarDragHandle.releasePointerCapture(event.pointerId);
      }
    }

    maskToolbarDragHandle.addEventListener("pointerup", stopMaskToolbarDrag);
    maskToolbarDragHandle.addEventListener("pointercancel", stopMaskToolbarDrag);
    window.addEventListener("resize", keepMaskToolbarInBounds);
    maskToolbarDragHandle.addEventListener("keydown", (event) => {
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
      const rect = maskToolbar.getBoundingClientRect();
      maskToolbarDrag = { pointerId: -1, offsetX: 0, offsetY: 0 };
      moveMaskToolbar(rect.left + offset[0], rect.top + offset[1]);
      maskToolbarDrag = null;
    });

    mainArea.addEventListener("dragover", (e) => {
      if (isProcessing) return;
      e.preventDefault();
      dropBox.classList.add("dragover");
    });
    mainArea.addEventListener("dragleave", () => dropBox.classList.remove("dragover"));
    mainArea.addEventListener("drop", (e) => {
      e.preventDefault();
      dropBox.classList.remove("dragover");
      if (isProcessing) return;
      if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
    });

    async function handleFile(file) {
      if (isProcessing) return;
      const generation = ++importGeneration;
      versionSelectionGeneration += 1;
      restoreGeneration += 1;
      const base = (file.name || "Lampyre").replace(/\.[^.]+$/, "").replace(/[^a-zA-Z0-9_-]+/g, "_");
      const candidateBaseName = base || "Lampyre";
      if (!file.type.startsWith("image/")) {
        showToast(tr("The selected file is not an image.", "Le fichier sélectionné n'est pas une image."), "err");
        return;
      }
      const sourceUrl = URL.createObjectURL(file);
      try {
        const img = await loadImage(sourceUrl);
        if (generation !== importGeneration) return;
          const resolution = await prepareImportedImageResolution(
            img, readSettingsFromForm()
          );
          if (!resolution) return;
          const [workWidth, workHeight] = resolution.workSize;
          documentResolutionPolicy = resolution.policy;
          documentSourceSize = resolution.sourceSize;
          documentWorkSize = resolution.workSize;
          versions.forEach(revokeVersionAsset);
          historyStack.concat(redoStack).forEach(releaseSnapshot);
          historyStack.length = 0;
          redoStack.length = 0;
          currentFileBaseName = candidateBaseName;
          configureBrushSizeForImage(workWidth, workHeight);
          imgCanvas.width = maskCanvas.width = workWidth;
          imgCanvas.height = maskCanvas.height = workHeight;
          imgCtx.clearRect(0, 0, workWidth, workHeight);
          imgCtx.drawImage(img, 0, 0, workWidth, workHeight);
          maskCtx.clearRect(0, 0, workWidth, workHeight);

          const originalBlob = await canvasToBlob(imgCanvas);
          if (generation !== importGeneration) return;
          versions = [
            createVersionObject({
              id: "v0",
              label: tr("Original", "Originale"),
              prompt: tr("Original image", "Image originale"),
              width: imgCanvas.width,
              height: imgCanvas.height,
              createdAt: new Date().toLocaleTimeString(language === "en" ? "en-US" : "fr-FR", { hour: "2-digit", minute: "2-digit" }),
              durationMs: null,
              region: null,
            }, originalBlob),
          ];
          activeVersionId = "v0";
          nextVersionNum = 1;

          compareActive = false;
          document.getElementById("compareOverlay").style.display = "none";
          document.getElementById("compareBar").style.display = "none";
          document.getElementById("compareToggleBtn").classList.remove("active");
          maskCanvas.classList.remove("compare-mode");

          imageLoaded = true;
          zoomScale = 0;
          applyZoom();
          await pushHistory();

          dropBox.style.display = "none";
          document.getElementById("workspace").style.display = "flex";
          document.getElementById("zoomBar").style.display = "flex";
          renderVersionsPanel();
          toggleVersionsPanel(true);
          updateActionButtons();
          showToast(tr(
            `Photo loaded (${workWidth}×${workHeight} px)`,
            `Photo chargée (${workWidth}×${workHeight} px)`
          ), "ok");
      } catch (error) {
        if (generation === importGeneration) showToast(error.message, "err");
      } finally {
        URL.revokeObjectURL(sourceUrl);
      }
    }

    function getCanvasCoords(e) {
      const rect = maskCanvas.getBoundingClientRect();
      return {
        x: ((e.clientX - rect.left) / rect.width) * maskCanvas.width,
        y: ((e.clientY - rect.top) / rect.height) * maskCanvas.height,
      };
    }

    function updateSelectionRectangle() {
      if (!rectangleStart || !rectangleEnd) return;
      const selection = document.getElementById("selectionRectangle");
      const left = Math.min(rectangleStart.x, rectangleEnd.x);
      const top = Math.min(rectangleStart.y, rectangleEnd.y);
      const width = Math.abs(rectangleEnd.x - rectangleStart.x);
      const height = Math.abs(rectangleEnd.y - rectangleStart.y);
      selection.style.left = `${(left / maskCanvas.width) * 100}%`;
      selection.style.top = `${(top / maskCanvas.height) * 100}%`;
      selection.style.width = `${(width / maskCanvas.width) * 100}%`;
      selection.style.height = `${(height / maskCanvas.height) * 100}%`;
      selection.style.display = "block";
    }

    maskCanvas.addEventListener("mouseenter", (e) => {
      if (!imageLoaded || compareActive || isProcessing || mode === "lasso" || mode === "rectangle") return;
      updateBrushCursorSize();
      brushCursor.style.display = "block";
      brushCursor.style.left = `${e.clientX}px`;
      brushCursor.style.top = `${e.clientY}px`;
    });

    maskCanvas.addEventListener("mouseleave", () => {
      brushCursor.style.display = "none";
    });

    maskCanvas.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || !imageLoaded || compareActive || isProcessing) return;
      e.preventDefault();
      drawing = true;
      const pt = getCanvasCoords(e);
      if (mode === "lasso") {
        lassoPoints = [pt];
        brushCursor.style.display = "none";
        return;
      }
      if (mode === "rectangle") {
        rectangleStart = pt;
        rectangleEnd = pt;
        brushCursor.style.display = "none";
        updateSelectionRectangle();
        return;
      }
      maskCtx.save();
      maskCtx.globalCompositeOperation = mode === "eraser" ? "destination-out" : "source-over";
      maskCtx.lineWidth = Number(brushSizeInput.value);
      maskCtx.lineCap = "round";
      maskCtx.lineJoin = "round";
      maskCtx.strokeStyle = "#ff3b30";
      maskCtx.beginPath();
      maskCtx.moveTo(pt.x, pt.y);
      maskCtx.lineTo(pt.x + 0.01, pt.y + 0.01);
      maskCtx.stroke();
      maskCtx.restore();
    });

    maskCanvas.addEventListener("mousemove", (e) => {
      if (
        imageLoaded &&
        !compareActive &&
        !isProcessing &&
        !panning &&
        mode !== "lasso" &&
        mode !== "rectangle"
      ) {
        brushCursor.style.display = "block";
        brushCursor.style.left = `${e.clientX}px`;
        brushCursor.style.top = `${e.clientY}px`;
      }
      if (!drawing || isProcessing) return;
      const pt = getCanvasCoords(e);
      if (mode === "lasso") {
        lassoPoints.push(pt);
        return;
      }
      if (mode === "rectangle") {
        rectangleEnd = pt;
        updateSelectionRectangle();
        return;
      }
      maskCtx.save();
      maskCtx.globalCompositeOperation = mode === "eraser" ? "destination-out" : "source-over";
      maskCtx.lineWidth = Number(brushSizeInput.value);
      maskCtx.lineCap = "round";
      maskCtx.lineJoin = "round";
      maskCtx.strokeStyle = "#ff3b30";
      maskCtx.lineTo(pt.x, pt.y);
      maskCtx.stroke();
      maskCtx.beginPath();
      maskCtx.moveTo(pt.x, pt.y);
      maskCtx.restore();
    });

    window.addEventListener("mousemove", (e) => {
      if (!panning) return;
      e.preventDefault();
      workspace.scrollLeft = panStartScrollLeft - (e.clientX - panStartX);
      workspace.scrollTop = panStartScrollTop - (e.clientY - panStartY);
    });

    window.addEventListener("mouseup", () => {
      if (drawing) {
        drawing = false;
        if (mode === "lasso" && lassoPoints.length > 2) {
          maskCtx.save();
          maskCtx.fillStyle = "#ff3b30";
          maskCtx.beginPath();
          maskCtx.moveTo(lassoPoints[0].x, lassoPoints[0].y);
          lassoPoints.slice(1).forEach((point) => maskCtx.lineTo(point.x, point.y));
          maskCtx.closePath();
          maskCtx.fill();
          maskCtx.restore();
        }
        if (mode === "rectangle" && rectangleStart && rectangleEnd) {
          const left = Math.min(rectangleStart.x, rectangleEnd.x);
          const top = Math.min(rectangleStart.y, rectangleEnd.y);
          const width = Math.abs(rectangleEnd.x - rectangleStart.x);
          const height = Math.abs(rectangleEnd.y - rectangleStart.y);
          if (width > 0 && height > 0) {
            maskCtx.save();
            maskCtx.globalCompositeOperation = "source-over";
            maskCtx.fillStyle = "#ff3b30";
            maskCtx.fillRect(left, top, width, height);
            maskCtx.restore();
          }
        }
        lassoPoints = [];
        rectangleStart = null;
        rectangleEnd = null;
        document.getElementById("selectionRectangle").style.display = "none";
        maskCtx.beginPath();
        pushHistory();
      }
      if (panning) {
        panning = false;
        workspace.classList.remove("panning");
      }
    });

    function clearMask() {
      if (!imageLoaded || isProcessing) return;
      maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
      pushHistory();
    }

    function invertMask() {
      if (!imageLoaded || isProcessing) return;
      const pixels = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
      for (let i = 0; i < pixels.data.length; i += 4) {
        if (pixels.data[i + 3] > 8) {
          pixels.data[i + 3] = 0;
        } else {
          pixels.data[i] = 255;
          pixels.data[i + 1] = 59;
          pixels.data[i + 2] = 48;
          pixels.data[i + 3] = 255;
        }
      }
      maskCtx.putImageData(pixels, 0, 0);
      pushHistory();
    }

    async function importMask(file) {
      if (!file || !imageLoaded || isProcessing) return;
      const generation = ++importGeneration;
      const sourceUrl = URL.createObjectURL(file);
      try {
        const imported = await loadImage(sourceUrl);
        if (generation !== importGeneration) return;
        const source = document.createElement("canvas");
        source.width = maskCanvas.width;
        source.height = maskCanvas.height;
        const sourceCtx = source.getContext("2d");
        sourceCtx.drawImage(imported, 0, 0, source.width, source.height);
        const pixels = sourceCtx.getImageData(0, 0, source.width, source.height);
        let transparentPixels = 0;
        let opaquePixels = 0;
        for (let i = 3; i < pixels.data.length; i += 4) {
          if (pixels.data[i] <= 8) transparentPixels += 1;
          else if (pixels.data[i] >= 247) opaquePixels += 1;
        }
        const useAlpha = transparentPixels > 0 && opaquePixels > 0;
        for (let i = 0; i < pixels.data.length; i += 4) {
          const red = pixels.data[i];
          const green = pixels.data[i + 1];
          const blue = pixels.data[i + 2];
          const luminance = (red + green + blue) / 3;
          const selected = useAlpha
            ? pixels.data[i + 3] > 8
            : pixels.data[i + 3] > 8 && (
              luminance > 127 ||
              (red > green + 50 && red > blue + 50)
            );
          pixels.data[i] = 255;
          pixels.data[i + 1] = 59;
          pixels.data[i + 2] = 48;
          pixels.data[i + 3] = selected ? 255 : 0;
        }
        maskCtx.putImageData(pixels, 0, 0);
        pushHistory();
        showToast(tr("Mask imported and fitted to the image dimensions.", "Masque importé et ajusté aux dimensions de l'image."), "ok");
      } catch (error) {
        if (generation === importGeneration) showToast(tr("Invalid mask: ", "Masque invalide : ") + error.message, "err");
      } finally {
        URL.revokeObjectURL(sourceUrl);
      }
    }

    document.getElementById("maskFileInput").addEventListener("change", (event) => {
      const file = event.target.files && event.target.files[0];
      if (file) importMask(file);
      event.target.value = "";
    });

    function createBinaryMaskCanvas() {
      const tmp = document.createElement("canvas");
      tmp.width = maskCanvas.width;
      tmp.height = maskCanvas.height;
      const tCtx = tmp.getContext("2d");
      tCtx.fillStyle = "#000000";
      tCtx.fillRect(0, 0, tmp.width, tmp.height);

      const src = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
      const dst = tCtx.getImageData(0, 0, tmp.width, tmp.height);
      for (let i = 0; i < src.data.length; i += 4) {
        if (src.data[i + 3] > 8) {
          dst.data[i] = 255;
          dst.data[i + 1] = 255;
          dst.data[i + 2] = 255;
          dst.data[i + 3] = 255;
        }
      }
      tCtx.putImageData(dst, 0, 0);
      return tmp;
    }

    function exportBinaryMaskDataUrl() {
      return createBinaryMaskCanvas().toDataURL("image/png");
    }

    async function saveMask() {
      if (!imageLoaded || isProcessing) return;
      const blob = await canvasToBlob(createBinaryMaskCanvas());
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.download = `${currentFileBaseName}-${tr("mask", "masque")}.png`;
      link.href = url;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 0);
      showToast(tr("Mask saved as black-and-white PNG.", "Masque enregistré en PNG noir et blanc."), "ok");
    }

    function maskHasPixels() {
      const data = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height).data;
      for (let index = 3; index < data.length; index += 4) {
        if (data[index] > 8) return true;
      }
      return false;
    }

    function refreshCompareSource() {
      const activeVer = getActiveVersion();
      const refId = document.getElementById("compareRefSelect").value;
      const refVer = versions.find((v) => v.id === refId) || versions[0];
      if (!activeVer || !refVer) return;
      document.getElementById("compareBeforeImg").src = refVer.objectUrl;
      document.getElementById("compareAfterImg").src = activeVer.objectUrl;
      updateCompare(document.getElementById("compareSlider").value);
    }

    function toggleCompare(forceState = null) {
      if (versions.length < 2) return;
      compareActive = forceState !== null ? Boolean(forceState) : !compareActive;
      const overlay = document.getElementById("compareOverlay");
      const bar = document.getElementById("compareBar");
      const btn = document.getElementById("compareToggleBtn");
      btn.classList.toggle("active", compareActive);
      maskCanvas.classList.toggle("compare-mode", compareActive);
      if (compareActive) {
        brushCursor.style.display = "none";
        syncCompareSelect();
        refreshCompareSource();
        overlay.style.display = "block";
        bar.style.display = "flex";
      } else {
        overlay.style.display = "none";
        bar.style.display = "none";
      }
    }

    function updateCompare(val) {
      const pct = Number(val);
      document.getElementById("compareSlider").value = String(pct);
      document.getElementById("compareAfterWrap").style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
      document.getElementById("compareLine").style.left = `${pct}%`;
    }

    const compareOverlay = document.getElementById("compareOverlay");

    function moveCompareFromPointer(event) {
      const rect = compareOverlay.getBoundingClientRect();
      if (!rect.width) return;
      const pct = Math.max(0, Math.min(100, ((event.clientX - rect.left) / rect.width) * 100));
      updateCompare(pct);
    }

    compareOverlay.addEventListener("pointerdown", (event) => {
      if (!compareActive || (event.pointerType === "mouse" && event.button !== 0)) return;
      event.preventDefault();
      compareDragging = true;
      compareOverlay.setPointerCapture(event.pointerId);
      moveCompareFromPointer(event);
    });

    compareOverlay.addEventListener("pointermove", (event) => {
      if (!compareDragging) return;
      event.preventDefault();
      moveCompareFromPointer(event);
    });

    compareOverlay.addEventListener("pointerup", (event) => {
      if (!compareDragging) return;
      moveCompareFromPointer(event);
      compareDragging = false;
      if (compareOverlay.hasPointerCapture(event.pointerId)) {
        compareOverlay.releasePointerCapture(event.pointerId);
      }
    });

    compareOverlay.addEventListener("pointercancel", () => {
      compareDragging = false;
    });

    function buildMaskedCropData(includeMaskOverlay = false) {
      const w = maskCanvas.width;
      const h = maskCanvas.height;
      const src = maskCtx.getImageData(0, 0, w, h).data;
      let minX = w, minY = h, maxX = -1, maxY = -1;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          if (src[(y * w + x) * 4 + 3] > 8) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      const c = document.createElement("canvas");
      if (maxX >= minX && maxY >= minY) {
        const x0 = minX;
        const y0 = minY;
        const cw = Math.max(1, maxX - minX + 1);
        const ch = Math.max(1, maxY - minY + 1);
        c.width = cw;
        c.height = ch;
        const ctx = c.getContext("2d");
        ctx.drawImage(imgCanvas, x0, y0, cw, ch, 0, 0, cw, ch);
        if (includeMaskOverlay) {
          ctx.globalAlpha = 0.35;
          ctx.drawImage(maskCanvas, x0, y0, cw, ch, 0, 0, cw, ch);
        }
        return { url: c.toDataURL("image/png"), hasMask: true, cw, ch };
      }
      c.width = w;
      c.height = h;
      c.getContext("2d").drawImage(imgCanvas, 0, 0);
      return { url: c.toDataURL("image/png"), hasMask: false, cw: w, ch: h };
    }

    function openPromptHelper() {
      if (!imageLoaded || !assistantReady() || isProcessing) return;
      const preview = buildMaskedCropData(false);
      document.getElementById("helperPreviewImg").src = preview.url;
      document.getElementById("helperRegionMeta").textContent = preview.hasMask
        ? tr(
          `Exact crop of the masked area (${preview.cw}×${preview.ch} px). Only this crop will be sent to the prompt generator.`,
          `Crop exact de la zone masquée (${preview.cw}×${preview.ch} px). Seul ce crop sera envoyé au générateur de prompt.`
        )
        : tr(
          `No masked area: extraction will analyze the whole image (${preview.cw}×${preview.ch} px).`,
          `Aucune zone masquée : l'extraction analysera l'image entière (${preview.cw}×${preview.ch} px).`
        );

      const currentPrompt = document.getElementById("promptInput").value.trim();
      const area = document.getElementById("helperPromptArea");
      if (currentPrompt && !area.value.trim()) {
        area.value = currentPrompt;
      }
      const modal = document.getElementById("promptHelperModal");
      modal.classList.add("open");
      openDialog(modal);
    }

    function closePromptHelper() {
      if (isProcessing) return;
      closeDialog(document.getElementById("promptHelperModal"));
    }

    async function extractPromptFromMask() {
      if (!imageLoaded || !assistantReady() || isProcessing || updateBlocksGpuWork()) return;
      const lang = document.getElementById("helperLang").value || "fr";
      const crop = buildMaskedCropData(false);
      const encoderName = document.getElementById("optPromptEncoder").value.startsWith("molmo2")
        ? document.getElementById("optPromptEncoder").selectedOptions[0].text
        : "Qwen3-VL";
      document.getElementById("procLog").textContent = tr(
        `Analyzing crop (${crop.cw}×${crop.ch} px) with ${encoderName}...`,
        `Analyse du crop (${crop.cw}×${crop.ch} px) par ${encoderName}...`
      );
      setProcessingState(true, tr("Extracting the masked-area prompt...", "Extraction du prompt de la zone masquée..."));

      try {
        const cropBlob = dataUrlToBlob(crop.url);
        let data;
        if (imageTransport === "multipart") {
          const form = new FormData();
          form.append("image", cropBlob, "region.png");
          form.append("language", lang);
          data = await api("/api/describe-region-multipart", { method: "POST", body: form });
        } else {
          data = await api("/api/describe-region", {
            method: "POST",
            body: {
            image_b64: crop.url,
            mask_b64: "",
            language: lang,
            },
          });
        }
        if (data && !(data instanceof Blob) && data.telemetry) renderTelemetry(data.telemetry);

        const area = document.getElementById("helperPromptArea");
        area.value = data.extracted_prompt || "";
        const durTxt = data.duration_ms ? ` (${(data.duration_ms / 1000).toFixed(1)} s)` : "";
        showToast(tr(
          `Prompt extracted${durTxt} — you can edit and submit it.`,
          `Prompt extrait${durTxt} — vous pouvez le modifier et le soumettre.`
        ), "ok");
      } catch (err) {
        showToast(tr("Extraction error: ", "Erreur extraction : ") + err.message, "err");
      } finally {
        serverProcessing = false;
        setProcessingState(false);
        const area = document.getElementById("helperPromptArea");
        if (area) area.focus();
      }
    }

    function applyPromptTemplate(kind) {
      if (isProcessing) return;
      const area = document.getElementById("helperPromptArea");
      const current = area.value.trim();
      const lang = document.getElementById("helperLang").value || "fr";
      if (kind === "replace") {
        area.value =
          lang === "en"
            ? current
              ? `Replace ${current} with ...`
              : "Replace the masked object with ..."
            : current
            ? `Remplacer « ${current} » par ...`
            : "Remplacer l'élément masqué par ...";
      } else if (kind === "remove") {
        area.value =
          lang === "en"
            ? "Remove the masked object cleanly and fill the background naturally."
            : "Supprimer proprement l'élément dans la zone masquée et reconstruire l'arrière-plan naturellement.";
      } else if (kind === "color") {
        area.value =
          lang === "en"
            ? current
              ? `Change the color of ${current} to ...`
              : "Change the color of the masked object to ..."
            : current
            ? `Changer la couleur de « ${current} » en ...`
            : "Changer la couleur de l'élément masqué en ...";
      } else if (kind === "lighting") {
        area.value =
          lang === "en"
            ? current
              ? `Enhance the lighting, sharpness, and realistic texture of ${current}.`
              : "Enhance lighting, sharpness, and realistic surface texture in the masked area."
            : current
            ? `Améliorer l'éclairage, la netteté et la texture réaliste de : ${current}`
            : "Améliorer l'éclairage, la netteté et les textures réalistes de la zone masquée.";
      }
      area.focus();
    }

    function useHelperPromptOnly() {
      if (isProcessing) return;
      const text = document.getElementById("helperPromptArea").value.trim();
      document.getElementById("promptInput").value = text;
      updatePromptEditorControls();
      closePromptHelper();
      if (text) showToast(tr("Prompt copied to the editing bar.", "Prompt copié dans la barre d'édition."), "ok");
    }

    function submitHelperPromptAndEdit() {
      if (isProcessing) return;
      const text = document.getElementById("helperPromptArea").value.trim();
      document.getElementById("promptInput").value = text;
      updatePromptEditorControls();
      closeDialog(document.getElementById("promptHelperModal"), false);
      runEdit();
    }

    const PROMPT_STORAGE_KEY = "lampyre.prompt-history.v1";
    const LANGUAGE_STORAGE_KEY = "lampyre.language";
    let promptHistory = [];

    function readPromptHistory() {
      try {
        const value = JSON.parse(localStorage.getItem(PROMPT_STORAGE_KEY) || "[]");
        promptHistory = Array.isArray(value)
          ? value.filter((entry) => typeof entry === "string" && entry.trim()).slice(0, 20)
          : [];
      } catch (_) {
        promptHistory = [];
      }
      renderPromptHistory();
    }

    function persistPromptHistory() {
      try {
        localStorage.setItem(PROMPT_STORAGE_KEY, JSON.stringify(promptHistory));
      } catch (_) {
        showToast(tr("Unable to save prompts in this browser.", "Impossible d'enregistrer les prompts dans ce navigateur."), "err");
      }
    }

    function rememberPrompt(text) {
      const prompt = String(text || "").trim();
      if (!prompt) return;
      promptHistory = [prompt, ...promptHistory.filter((item) => item !== prompt)].slice(0, 20);
      persistPromptHistory();
      renderPromptHistory();
    }

    function savePromptPreset() {
      const input = document.getElementById("promptInput");
      const prompt = input.value.trim();
      if (!prompt) {
        showToast(language === "en" ? "Enter a prompt before saving it." : "Saisissez un prompt avant de l'enregistrer.", "err");
        return;
      }
      rememberPrompt(prompt);
      showToast(language === "en" ? "Prompt saved locally." : "Prompt enregistré localement.", "ok");
    }

    function renderPromptHistory() {
      const select = document.getElementById("promptPresetSelect");
      if (!select) return;
      const current = select.value;
      select.replaceChildren();
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = language === "en" ? "Prompt history" : "Historique des prompts";
      select.appendChild(placeholder);
      promptHistory.forEach((prompt) => {
        const option = document.createElement("option");
        option.value = prompt;
        option.textContent = prompt.length > 54 ? `${prompt.slice(0, 51)}…` : prompt;
        select.appendChild(option);
      });
      if (promptHistory.includes(current)) select.value = current;
    }

    document.getElementById("promptPresetSelect").addEventListener("change", (event) => {
      if (event.target.value) {
        document.getElementById("promptInput").value = event.target.value;
        updatePromptEditorControls();
      }
    });

    function applyLanguage(nextLanguage) {
      language = nextLanguage === "en" ? "en" : "fr";
      document.documentElement.lang = language;
      document.getElementById("uiLanguage").value = language;
      captureStaticLocalizations();
      localizedStaticNodes.forEach(({ node, original, leading, trailing }) => {
        node.data = `${leading}${englishText.get(original) && language === "en" ? englishText.get(original) : original}${trailing}`;
      });
      localizedStaticAttributes.forEach(({ element, attribute, original }) => {
        element.setAttribute(attribute, language === "en" ? englishText.get(original) : original);
      });
      document.title = tr("Lampyre — AI Photo Editor", "Lampyre — Retouche Photo IA");
      if (renderVersionsPanel && versions.length > 0) renderVersionsPanel();
      renderPromptHistory();
      updatePromptEditorControls();
      updateMaskModeUi();
      try {
        localStorage.setItem(LANGUAGE_STORAGE_KEY, language);
      } catch (_) {}
    }

    document.getElementById("uiLanguage").addEventListener("change", (event) => {
      applyLanguage(event.target.value);
    });

    document.addEventListener("click", (event) => {
      const target = event.target.closest("[data-action]");
      if (!target || target.disabled) return;
      const action = target.dataset.action;
      if (action === "openFilePicker") {
        document.getElementById("fileInput").click();
        return;
      }
      if (action === "openMaskPicker") {
        document.getElementById("maskFileInput").click();
        return;
      }
      const args = target.dataset.args ? JSON.parse(target.dataset.args) : [];
      if (target.dataset.versionId) args.unshift(target.dataset.versionId);
      const fn = window[action];
      if (typeof fn !== "function") return;
      try {
        const result = fn(...args);
        if (result && typeof result.catch === "function") {
          result.catch((error) => showToast(error.message || String(error), "err"));
        }
      } catch (error) {
        showToast(error.message || String(error), "err");
      }
    });

    document.addEventListener("keydown", (event) => {
      const target = event.target.closest('[role="button"][data-action]');
      if (!target || (event.key !== "Enter" && event.key !== " ")) return;
      event.preventDefault();
      target.click();
    });

    document.getElementById("compareRefSelect").addEventListener("change", refreshCompareSource);
    document.getElementById("compareSlider").addEventListener("input", (event) => {
      updateCompare(event.target.value);
    });
    document.getElementById("resolutionSlider").addEventListener("input", updateResolutionSelection);
    document.getElementById("upscaleFactorSlider").addEventListener("input", updateUpscaleSelection);

    initialiseSessionToken();
    initialiseProcessingOverlayDrag();
    readPromptHistory();
    let savedLanguage = "fr";
    try {
      savedLanguage = localStorage.getItem(LANGUAGE_STORAGE_KEY) || navigator.language.slice(0, 2);
    } catch (_) {}
    applyLanguage(savedLanguage);
    pollStatus();
