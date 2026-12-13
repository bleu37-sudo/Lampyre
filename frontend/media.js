function dataUrlToBlob(dataUrl) {
      const parts = String(dataUrl).split(",", 2);
      if (parts.length !== 2) throw new Error(tr("Invalid image returned by the server.", "Image renvoyée par le serveur invalide."));
      const mimeMatch = /^data:([^;]+);base64$/i.exec(parts[0]);
      if (!mimeMatch) throw new Error(tr("Unsupported server image format.", "Format d'image du serveur non pris en charge."));
      const binary = atob(parts[1]);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
      return new Blob([bytes], { type: mimeMatch[1] });
    }

    function canvasToBlob(canvas, type = "image/png", quality) {
      return new Promise((resolve, reject) => {
        canvas.toBlob((blob) => {
          if (blob) resolve(blob);
          else reject(new Error(tr("Unable to create the image.", "Impossible de créer l'image.")));
        }, type, quality);
      });
    }

    function blobToDataUrl(blob) {
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error(tr("Unable to read the image.", "Impossible de lire l'image.")));
        reader.readAsDataURL(blob);
      });
    }

    function loadImage(source) {
      return new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error(tr("The returned result is not a valid image.", "Le résultat renvoyé n'est pas une image valide.")));
        image.src = source;
      });
    }

    const completionSoundAudio = new Audio("/lampyre_fin_traitement.wav");
    completionSoundAudio.preload = "auto";

    function playCompletionSound(enabled) {
      if (!enabled) return;
      completionSoundAudio.currentTime = 0;
      const playback = completionSoundAudio.play();
      if (playback && typeof playback.catch === "function") {
        playback.catch((error) => {
          console.error("Impossible de jouer le son de fin de rendu :", error);
          showToast(
            tr("Unable to play the render completion sound.", "Impossible de jouer le son de fin de rendu."),
            "err"
          );
        });
      }
    }

    function resolutionDimensionsForPixels(sourceSize, targetPixels) {
      const [sourceWidth, sourceHeight] = sourceSize;
      const sourcePixels = sourceWidth * sourceHeight;
      if (targetPixels >= sourcePixels) return sourceSize;
      const scale = Math.sqrt(targetPixels / sourcePixels);
      let width = Math.max(1, Math.round(sourceWidth * scale));
      let height = Math.max(1, Math.round(sourceHeight * scale));
      if (width * height < targetPixels) {
        if (sourceWidth >= sourceHeight) {
          width = Math.min(sourceWidth, Math.ceil(targetPixels / height));
        } else {
          height = Math.min(sourceHeight, Math.ceil(targetPixels / width));
        }
        if (width * height < targetPixels) {
          width = Math.min(sourceWidth, Math.ceil(targetPixels / height));
          height = Math.min(sourceHeight, Math.ceil(targetPixels / width));
        }
      }
      return [width, height];
    }

    function formatMegapixels(pixels) {
      const megapixels = pixels / 1_000_000;
      return `${megapixels < 10 ? megapixels.toFixed(1) : megapixels.toFixed(0)} Mp`;
    }

    function updateResolutionSelection() {
      const slider = document.getElementById("resolutionSlider");
      const sourceSize = slider.dataset.sourceSize
        ? JSON.parse(slider.dataset.sourceSize)
        : [1, 1];
      const targetPixels = Number(slider.value);
      const [width, height] = resolutionDimensionsForPixels(
        sourceSize, targetPixels
      );
      document.getElementById("resolutionSelected").textContent =
        `${width} × ${height} px`;
      document.getElementById("resolutionSelectedMp").textContent =
        formatMegapixels(width * height);
    }

    function askImageResolution(estimate, sourceSize) {
      if (resolutionDecisionResolve) resolutionDecisionResolve(null);
      const slider = document.getElementById("resolutionSlider");
      const sourcePixels = sourceSize[0] * sourceSize[1];
      slider.min = "1000000";
      slider.max = String(sourcePixels);
      slider.value = String(sourcePixels);
      slider.dataset.sourceSize = JSON.stringify(sourceSize);
      document.getElementById("resolutionOriginal").textContent =
        `${estimate.original_size[0]} × ${estimate.original_size[1]} px`;
      document.getElementById("resolutionOriginalMp").textContent =
        formatMegapixels(sourcePixels);
      updateResolutionSelection();
      const modal = document.getElementById("resolutionModal");
      modal.classList.add("open");
      openDialog(modal);
      return new Promise((resolve) => {
        resolutionDecisionResolve = resolve;
      });
    }

    function chooseImageResolution(confirmed) {
      const resolve = resolutionDecisionResolve;
      resolutionDecisionResolve = null;
      const slider = document.getElementById("resolutionSlider");
      const sourceSize = slider.dataset.sourceSize
        ? JSON.parse(slider.dataset.sourceSize)
        : null;
      const choice = confirmed && sourceSize
        ? resolutionDimensionsForPixels(sourceSize, Number(slider.value))
        : null;
      closeDialog(document.getElementById("resolutionModal"));
      if (resolve) resolve(choice);
    }

    async function prepareImportedImageResolution(image, settings) {
      const estimate = await api("/api/edit/estimate-resolution-metadata", {
        method: "POST",
        body: {
          width: image.width,
          height: image.height,
          settings,
        },
      });
      const sourceSize = [image.width, image.height];
      const workSize = image.width * image.height > 1_000_000
        ? await askImageResolution(estimate, sourceSize)
        : sourceSize;
      if (!workSize) return null;
      return {
        estimate,
        policy: "native",
        sourceSize,
        workSize,
      };
    }


