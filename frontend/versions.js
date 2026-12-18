function getActiveVersion() {
      return versions.find((v) => v.id === activeVersionId) || versions[versions.length - 1] || null;
    }

    function renderVersionsPanel() {
      const list = document.getElementById("versionsList");
      document.getElementById("versionsCount").textContent = String(versions.length);

      if (versions.length === 0) {
        list.innerHTML = `<div style="color:var(--muted); font-size:0.8rem; padding:8px;">${tr("No image loaded.", "Aucune image chargée.")}</div>`;
        return;
      }

      list.innerHTML = versions
        .slice()
        .reverse()
        .map((v) => {
          const isActive = v.id === activeVersionId;
          const isOrig = v.id === "v0";
          const sizeMeta = Number.isFinite(v.width) && Number.isFinite(v.height)
            ? `${v.width}×${v.height}px`
            : "";
          const metaSub = isOrig
            ? `${imgCanvas.width}×${imgCanvas.height}px • ${v.createdAt}`
            : `${sizeMeta ? sizeMeta + " • " : ""}${v.durationMs ? (v.durationMs / 1000).toFixed(1) + "s • " : ""}${v.createdAt}`;
          const promptTitle = isOrig
            ? tr("Original image", "Image originale")
            : (v.prompt || tr("AI erase / fill", "Effacement / remplissage IA"));
          const displayLabel = isOrig ? tr("Original", "Originale") : v.label;
          return `
            <div class="version-card ${isActive ? "active" : ""}" title="${escapeHtml(promptTitle)}${v.region ? "\n" + escapeHtml(v.region) : ""}">
              <button class="version-activate" type="button" data-action="selectVersion" data-version-id="${v.id}" aria-current="${isActive ? "true" : "false"}">
                <span class="version-thumb-wrap">
                  <img src="${v.objectUrl}" alt="${escapeHtml(displayLabel)}" />
                  <span class="version-tag">${escapeHtml(displayLabel)}${isActive ? ` • ${tr("Active", "Active")}` : ""}</span>
                </span>
                <span class="version-meta">
                  <span class="version-prompt">${escapeHtml(promptTitle)}</span>
                  <span class="version-sub"><span>${escapeHtml(metaSub)}</span></span>
                </span>
              </button>
              <div class="version-meta">
                <div class="version-actions">
                  <button class="secondary" data-action="downloadVersion" data-version-id="${v.id}" title="${tr("Download this version", "Télécharger cette version")}">⬇ ${tr("Download", "Télécharger")}</button>
                  <button class="secondary danger" data-action="deleteVersion" data-version-id="${v.id}" title="${tr("Close this version", "Fermer cette version")}">✕ ${tr("Close", "Fermer")}</button>
                </div>
              </div>
            </div>
          `;
        })
        .join("");

      syncCompareSelect();
    }

    function syncCompareSelect() {
      const sel = document.getElementById("compareRefSelect");
      if (!sel) return;
      const prevVal = sel.value;
      sel.innerHTML = versions
        .filter((v) => v.id !== activeVersionId)
        .map((v) => `<option value="${v.id}">${escapeHtml(v.label)}</option>`)
        .join("");
      if (prevVal && Array.from(sel.options).some((o) => o.value === prevVal)) {
        sel.value = prevVal;
      } else if (sel.options.length > 0) {
        sel.selectedIndex = 0;
      }
    }

    async function selectVersion(versionId) {
      if (isProcessing && document.getElementById("vhrMaskChoices").hidden) return;
      const ver = versions.find((v) => v.id === versionId);
      if (!ver) return;

      const generation = ++versionSelectionGeneration;
      restoreGeneration += 1;
      try {
        const img = await loadImage(ver.objectUrl);
        if (generation !== versionSelectionGeneration) return;
        activeVersionId = ver.id;
        if (imgCanvas.width !== img.width || imgCanvas.height !== img.height) {
          imgCanvas.width = img.width;
          imgCanvas.height = img.height;
          maskCanvas.width = img.width;
          maskCanvas.height = img.height;
          configureBrushSizeForImage(img.width, img.height);
          applyZoom();
        }
        imgCtx.clearRect(0, 0, imgCanvas.width, imgCanvas.height);
        imgCtx.drawImage(img, 0, 0, imgCanvas.width, imgCanvas.height);
        maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
        await pushHistory();
        renderVersionsPanel();
        if (compareActive) refreshCompareSource();
        updateActionButtons();
        showToast(`${tr("Displayed version:", "Version affichée :")} ${ver.id === "v0" ? tr("Original", "Originale") : ver.label}`);
      } catch (error) {
        if (generation === versionSelectionGeneration) showToast(error.message, "err");
      }
    }

    function deleteVersion(versionId) {
      if (isProcessing) return;
      const idx = versions.findIndex((v) => v.id === versionId);
      if (idx === -1) return;
      const removed = versions[idx];
      versions.splice(idx, 1);
      revokeVersionAsset(removed);
      if (versions.length === 0) {
        closeImage();
        return;
      }
      if (activeVersionId === versionId) {
        const fallback = versions[Math.max(0, idx - 1)] || versions[0];
        selectVersion(fallback.id);
      } else {
        renderVersionsPanel();
        if (compareActive) {
          if (versions.length < 2) toggleCompare(false);
          else refreshCompareSource();
        }
        updateActionButtons();
      }
      showToast(`${tr("Version closed:", "Version fermée :")} ${removed.id === "v0" ? tr("Original", "Originale") : removed.label}`);
    }

    // JPEG/WEBP : qualité élevée pour limiter la perte à l'export (le PNG reste sans perte).
    const EXPORT_LOSSY_QUALITY = 0.97;

    function exportDataUrlAsFormat(source, fileStem) {
      const fmt = (document.getElementById("exportFormat").value || "png").toLowerCase();
      const ext = fmt === "jpeg" ? "jpg" : fmt;
      const mime = fmt === "jpeg" ? "image/jpeg" : fmt === "webp" ? "image/webp" : "image/png";

      const triggerDownload = (href) => {
        const a = document.createElement("a");
        a.download = `${fileStem}.${ext}`;
        a.href = href;
        document.body.appendChild(a);
        a.click();
        a.remove();
        showToast(`${tr("Image saved:", "Image enregistrée :")} ${fileStem}.${ext}`, "ok");
      };

      if (fmt === "png") {
        triggerDownload(source);
        return;
      }

      loadImage(source)
        .then((img) => {
          const c = document.createElement("canvas");
          c.width = img.naturalWidth || img.width;
          c.height = img.naturalHeight || img.height;
          const ctx = c.getContext("2d");
          if (fmt === "jpeg") {
            ctx.fillStyle = "#ffffff";
            ctx.fillRect(0, 0, c.width, c.height);
          }
          ctx.drawImage(img, 0, 0);
          return canvasToBlob(c, mime, EXPORT_LOSSY_QUALITY);
        })
        .then((blob) => {
          const url = URL.createObjectURL(blob);
          triggerDownload(url);
          setTimeout(() => URL.revokeObjectURL(url), 60000);
        })
        .catch((error) => showToast(error.message, "err"));
    }

    function downloadVersion(versionId) {
      if (isProcessing) return;
      const ver = versions.find((v) => v.id === versionId);
      if (!ver) return;
      const suffix = ver.id === "v0" ? tr("original", "originale") : ver.id;
      exportDataUrlAsFormat(ver.objectUrl, `${currentFileBaseName}-${suffix}`);
    }

    function saveResult() {
      if (!imageLoaded || isProcessing) return;
      const ver = getActiveVersion();
      if (ver) {
        downloadVersion(ver.id);
      } else {
        exportDataUrlAsFormat(imgCanvas.toDataURL("image/png"), `${currentFileBaseName}-${tr("result", "resultat")}`);
      }
    }


