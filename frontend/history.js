function pruneHistoryBudget() {
      let total = historyStack.concat(redoStack).reduce((sum, entry) => sum + entry.bytes, 0);
      while (historyStack.length > MAX_HISTORY || total > MAX_HISTORY_BYTES) {
        const removed = historyStack.shift();
        if (!removed) break;
        total -= removed.bytes;
        releaseSnapshot(removed);
      }
      while (total > MAX_HISTORY_BYTES && redoStack.length) {
        const removed = redoStack.shift();
        total -= removed.bytes;
        releaseSnapshot(removed);
      }
    }

    async function pushHistory() {
      if (!imageLoaded) return;
      const sequence = ++historyCaptureSequence;
      const versionId = activeVersionId;
      const [imgBlob, maskBlob] = await Promise.all([
        canvasToBlob(imgCanvas),
        canvasToBlob(maskCanvas),
      ]);
      if (sequence < historyCaptureSequence - 2 || !imageLoaded) return;
      const entry = {
        sequence,
        versionId,
        imgUrl: URL.createObjectURL(imgBlob),
        maskUrl: URL.createObjectURL(maskBlob),
        bytes: imgBlob.size + maskBlob.size,
      };
      while (redoStack.length) releaseSnapshot(redoStack.pop());
      historyStack.push(entry);
      historyStack.sort((a, b) => a.sequence - b.sequence);
      pruneHistoryBudget();
      updateHistoryButtons();
    }

    function updateHistoryButtons() {
      document.getElementById("undoBtn").disabled = isProcessing || historyStack.length <= 1;
      document.getElementById("redoBtn").disabled = isProcessing || redoStack.length === 0;
    }

    async function restoreState(entry) {
      const generation = ++restoreGeneration;
      versionSelectionGeneration += 1;
      try {
        const [image, mask] = await Promise.all([
          loadImage(entry.imgUrl),
          loadImage(entry.maskUrl),
        ]);
        if (generation !== restoreGeneration) return;
        if (imgCanvas.width !== image.width || imgCanvas.height !== image.height) {
          imgCanvas.width = image.width;
          imgCanvas.height = image.height;
          maskCanvas.width = image.width;
          maskCanvas.height = image.height;
          configureBrushSizeForImage(image.width, image.height);
          applyZoom();
        }
        imgCtx.clearRect(0, 0, imgCanvas.width, imgCanvas.height);
        imgCtx.drawImage(image, 0, 0, imgCanvas.width, imgCanvas.height);
        maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
        maskCtx.drawImage(mask, 0, 0, maskCanvas.width, maskCanvas.height);
        if (entry.versionId && versions.some((v) => v.id === entry.versionId)) {
          activeVersionId = entry.versionId;
          renderVersionsPanel();
        }
        updateActionButtons();
      } catch (error) {
        if (generation === restoreGeneration) showToast(tr("Unable to restore this state: ", "Impossible de restaurer cet état : ") + error.message, "err");
      }
    }

    function undo() {
      if (isProcessing || historyStack.length <= 1) return;
      redoStack.push(historyStack.pop());
      restoreState(historyStack[historyStack.length - 1]);
      updateHistoryButtons();
    }

    function redo() {
      if (isProcessing || redoStack.length === 0) return;
      const next = redoStack.pop();
      historyStack.push(next);
      restoreState(next);
      updateHistoryButtons();
    }


