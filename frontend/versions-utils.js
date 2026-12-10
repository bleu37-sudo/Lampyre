function revokeVersionAsset(version) {
      if (!version) return;
      if (version.objectUrl) URL.revokeObjectURL(version.objectUrl);
      version.objectUrl = "";
      version.blob = null;
    }

    function pruneVersionBudget() {
      let total = versions.reduce((sum, version) => sum + (version.blob ? version.blob.size : 0), 0);
      while (
        versions.length > MAX_VERSIONS ||
        total > MAX_VERSION_BYTES
      ) {
        const removable = versions.findIndex(
          (version) => version.id !== "v0" && version.id !== activeVersionId
        );
        if (removable < 0) break;
        const [removed] = versions.splice(removable, 1);
        total -= removed.blob ? removed.blob.size : 0;
        revokeVersionAsset(removed);
        showToast(`${removed.label} ${tr("removed from history to limit memory use.", "retirée de l'historique pour limiter la mémoire.")}`, "info");
      }
    }

    function createVersionObject(fields, blob) {
      return {
        ...fields,
        blob,
        objectUrl: URL.createObjectURL(blob),
      };
    }

    function releaseSnapshot(entry) {
      if (!entry) return;
      if (entry.imgUrl) URL.revokeObjectURL(entry.imgUrl);
      if (entry.maskUrl) URL.revokeObjectURL(entry.maskUrl);
    }


