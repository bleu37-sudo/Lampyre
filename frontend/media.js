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

    async function prepareImportedImageResolution(image, settings) {
      const estimate = await api("/api/edit/estimate-resolution-metadata", {
        method: "POST",
        body: {
          width: image.width,
          height: image.height,
          settings,
        },
      });
      let policy = estimate.resolution_policy || "ask";
      if (estimate.resolution_decision_required) {
        policy = await askResolutionMode(estimate);
        if (policy === "cancel") return null;
        if (policy === "reduce") policy = "resize";
        if (policy === "hq") policy = "tiles";
      }
      const workSize = estimate.native_limit_exceeded && policy === "resize"
        ? estimate.resize_proposal
        : [image.width, image.height];
      return {
        estimate,
        policy: estimate.native_limit_exceeded ? policy : "native",
        sourceSize: [image.width, image.height],
        workSize,
      };
    }


