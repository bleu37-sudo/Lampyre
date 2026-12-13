    function tr(english, french) {
      return language === "en" ? english : french;
    }

    function translateRuntimeText(value) {
      const text = String(value || "");
      if (language !== "en") return text;
      const replacements = [
        ["Modèle détecté sur disque : chargement local...", "Model found on disk: loading locally..."],
        ["Prêt —", "Ready —"],
        ["Connexion à Hugging Face requise.", "Hugging Face sign-in required."],
        ["Téléchargement des fichiers du modèle...", "Downloading model files..."],
        ["Vérification des fichiers du modèle...", "Checking model files..."],
        ["Chargement du modèle...", "Loading model..."],
        ["En attente du serveur", "Waiting for server"],
        ["Attente réponse serveur", "Waiting for server response"],
        ["Estimation de la résolution...", "Estimating resolution..."],
        ["Erreur :", "Error:"],
        ["Prêt", "Ready"],
      ];
      return replacements.reduce(
        (result, [french, english]) => result.replaceAll(french, english),
        text
      );
    }

    const englishText = new Map([
      ["Lampyre — Retouche Photo IA", "Lampyre — AI Photo Editor"],
      ["Préparation de Lampyre...", "Preparing Lampyre..."],
      ["Connexion au serveur local...", "Connecting to the local server..."],
      ["Ouvrez Hugging Face dans votre navigateur, connectez-vous à votre compte et acceptez l'accès au modèle", "Open Hugging Face in your browser, sign in to your account, and accept access to the model"],
      ["Ouvrez vos paramètres de jetons (", "Open your token settings ("],
      ["), copiez votre jeton", "), copy your token"],
      ["et validez ci-dessous :", "and submit it below:"],
      ["Se connecter dans le navigateur", "Sign in in the browser"],
      ["Page du modèle", "Model page"],
      ["Créer un jeton (Read)", "Create a token (Read)"],
      ["Collez votre jeton Hugging Face (hf_...)", "Paste your Hugging Face token (hf_...)"],
      ["Valider et télécharger", "Submit and download"],
      ["[Initialisation des journaux...]", "[Initializing logs...]"],
      ["Ouvrir Lampyre sur GitHub", "Open Lampyre on GitHub"],
      ["GPU : Détection...", "GPU: Detecting..."],
      ["Modèle : --", "Model: --"],
      ["Langue de l'interface", "Interface language"],
      ["Réglages & VRAM", "Settings & VRAM"],
      ["Ouvrir une photo", "Open photo"],
      ["Coller une image", "Paste image"],
      ["Fermer la photo", "Close photo"],
      ["Avant / Après", "Before / After"],
      ["Format d'enregistrement", "Save format"],
      ["Enregistrer", "Save"],
      ["Retouche IA en cours...", "AI editing in progress..."],
      ["Préparation du crop et envoi au moteur FIBO 2.0...", "Preparing the crop and sending it to the FIBO 2.0 engine..."],
      ["Demander l'annulation", "Request cancellation"],
      ["Le rendu est en cours. L'interface reste disponible pour consulter le projet ou demander son arrêt.", "Rendering is in progress. The interface remains available to inspect the project or stop it."],
      ["Réduire la résolution ?", "Reduce the resolution?"],
      ["Le mode normal réduit la zone envoyée au modèle pour préserver la VRAM. Choisissez la stratégie avant de lancer la retouche.", "Normal mode reduces the area sent to the model to preserve VRAM. Choose a strategy before starting the edit."],
      ["Image originale", "Original image"],
      ["Zones natives", "Native areas"],
      ["Résolution envoyée en mode normal", "Resolution sent in normal mode"],
      ["Résolution finale conservée", "Retained final resolution"],
      ["Si vous ne retouchez qu’une partie de l’image, préférez le mode Tuiles : il conserve la résolution originale et traite uniquement les zones utiles, mais prend davantage de temps.", "If you are editing only part of the image, prefer Tile mode: it preserves the original resolution and processes only useful areas, but takes longer."],
      ["Annuler", "Cancel"],
      ["Réduire la résolution", "Reduce resolution"],
      ["plus rapide", "faster"],
      ["Mode Tuiles : garder la résolution originale", "Tile mode: keep the original resolution"],
      ["plus lent", "slower"],
      ["Une mise à jour est disponible", "An update is available"],
      ["Lampyre peut installer la nouvelle version puis redémarrer automatiquement. Vos données locales et votre environnement Python portable seront conservés.", "Lampyre can install the new version and restart automatically. Your local data and portable Python environment will be preserved."],
      ["Version installée", "Installed version"],
      ["Nouvelle version", "New version"],
      ["Plus tard", "Later"],
      ["Mettre à jour et relancer", "Update and restart"],
      ["✨ Assistant Prompt — Zone masquée", "✨ Prompt Assistant — Masked area"],
      ["Aperçu zone", "Area preview"],
      ["Extrayez automatiquement la description de la zone coloriée au pinceau grâce à l'encodeur vision sélectionné dans les réglages (Qwen3-VL ou Molmo2), puis modifiez le prompt avant de lancer la retouche.", "Automatically extract the description of the brush-painted area using the vision encoder selected in Settings (Qwen3-VL or Molmo2), then edit the prompt before starting."],
      ["Français", "French"],
      ["🔍 Extraire le prompt de la zone", "🔍 Extract prompt from area"],
      ["Prompt d'édition (modifiable librement) :", "Editing prompt (freely editable):"],
      ["Cliquez sur « Extraire le prompt de la zone » ou saisissez directement votre description de retouche...", "Click “Extract prompt from area” or enter your editing description directly..."],
      ["Remplacer par...", "Replace with..."],
      ["Supprimer l'élément", "Remove object"],
      ["Changer la couleur en...", "Change the color to..."],
      ["Améliorer lumière & texture", "Improve lighting & texture"],
      ["Fermer", "Close"],
      ["Utiliser ce prompt", "Use this prompt"],
      ["Soumettre & Retoucher", "Submit & Edit"],
      ["Versions de l'image", "Image versions"],
      ["Glissez-déposez une photo ici", "Drag and drop a photo here"],
      ["Ou cliquez pour choisir un fichier (JPG, PNG, WEBP). Coloriez la zone à retoucher : Lampyre ne traite que le crop utile pour économiser la VRAM et accélérer le rendu.", "Or click to choose a file (JPG, PNG, WEBP). Paint the area to edit: Lampyre only processes the useful crop to save VRAM and speed up rendering."],
      ["Zoom arrière", "Zoom out"],
      ["Ajusté", "Fit"],
      ["Zoom avant", "Zoom in"],
      ["Ajuster à l'écran", "Fit to screen"],
      ["Ajuster", "Fit"],
      ["Avant", "Before"],
      ["Après", "After"],
      ["Comparer avec", "Compare with"],
      ["Active", "Active"],
      ["Outils du masque", "Mask tools"],
      ["Ajouter au masque (Pinceau, B)", "Add to mask (Brush, B)"],
      ["Ajouter au masque", "Add to mask"],
      ["Ajouter", "Add"],
      ["Retirer du masque (Gomme, E)", "Remove from mask (Eraser, E)"],
      ["Retirer du masque", "Remove from mask"],
      ["Retirer", "Remove"],
      ["Tracer un contour polygonal (L)", "Draw a polygonal outline (L)"],
      ["Lasso du masque", "Mask lasso"],
      ["Annuler (Ctrl+Z)", "Undo (Ctrl+Z)"],
      ["Annuler", "Undo"],
      ["Rétablir (Ctrl+Y)", "Redo (Ctrl+Y)"],
      ["Rétablir", "Redo"],
      ["Déplacer la barre d'outils", "Move the toolbar"],
      ["Effacer tout le masque", "Clear the entire mask"],
      ["Importer un masque", "Import a mask"],
      ["Enregistrer le masque", "Save mask"],
      ["Inverser le masque", "Invert mask"],
      ["Taille", "Size"],
      ["Teinte", "Hue"],
      ["Modèles, VRAM & Réglages", "Models, VRAM & Settings"],
      ["État Modèle & VRAM", "Model & VRAM status"],
      ["Précision (dtype)", "Precision (dtype)"],
      ["Offload / Placement", "Offload / placement"],
      ["Profil actif", "Active profile"],
      ["Taille max zone", "Max area size"],
      ["Dernier mode Tuiles", "Last tile run"],
      ["Inactif", "Inactive"],
      ["Dernière zone", "Last area"],
      ["Dernier rendu", "Last render"],
      ["Pic VRAM (rendu)", "Peak VRAM (render)"],
      ["VRAM allouée / libre", "Allocated / free VRAM"],
      ["Aucun composant chargé.", "No component loaded."],
      ["Mise à jour Lampyre", "Lampyre update"],
      ["Dernière version", "Latest version"],
      ["Rechercher une mise à jour", "Check for update"],
      ["Installer la mise à jour", "Install update"],
      ["Redémarrer Lampyre", "Restart Lampyre"],
      ["Optimisation VRAM & Crop", "VRAM & crop optimization"],
      ["Modèle d'encodage des prompts", "Prompt encoder model"],
      ["Qwen3-VL (intégré au pipeline)", "Qwen3-VL (built into the pipeline)"],
      ["Profil VRAM", "VRAM profile"],
      ["Automatique (détection VRAM)", "Automatic (VRAM detection)"],
      ["6 Go VRAM (FP16 + Group Offload 2 blocs + Crop 768px)", "6 GB VRAM (FP16 + 2-block group offload + 768 px crop)"],
      ["8 Go VRAM (FP16 + Group Offload 4 blocs + Crop 768px)", "8 GB VRAM (FP16 + 4-block group offload + 768 px crop)"],
      ["12 Go+ VRAM (Group Offload 6 blocs / CUDA direct >=24Go)", "12 GB+ VRAM (6-block group offload / direct CUDA >=24 GB)"],
      ["Résolution max zone retouchée (0 = auto)", "Max edited-area resolution (0 = auto)"],
      ["Automatique selon profil", "Automatic for profile"],
      ["512 px (Ultra rapide / 6 Go)", "512 px (Ultra fast / 6 GB)"],
      ["768 px (Équilibré 6–8 Go)", "768 px (Balanced / 6–8 GB)"],
      ["1024 px (Haute qualité 8 Go+)", "1024 px (High quality / 8 GB+)"],
      ["1280 px (Très détaillé)", "1280 px (Very detailed)"],
      ["Mode Tuiles — résolution originale, traitement en tuiles GPU et plus long", "Tile mode — original resolution, GPU tiling, and longer processing"],
      ["Taille des tuiles", "Tile size"],
      ["Automatique selon la VRAM disponible", "Automatic based on available VRAM"],
      ["1280 px (limité par la résolution max configurée)", "1280 px (limited by configured maximum resolution)"],
      ["Chevauchement des tuiles", "Tile overlap"],
      ["Revenir au mode actuel si toutes les tailles de tuile échouent", "Return to the current mode if all tile sizes fail"],
      ["Marge autour du masque (px)", "Padding around the mask (px)"],
      ["Fondu des bords au recollement (px)", "Edge feathering when merging (px)"],
      ["Étapes d'inférence (Turbo : 2–8)", "Inference steps (Turbo: 2–8)"],
      ["Graine aléatoire (optionnel)", "Random seed (optional)"],
      ["Aléatoire si vide", "Random if empty"],
      ["Décharger le modèle après chaque retouche (économie VRAM maximale)", "Unload the model after each edit (maximum VRAM savings)"],
      ["Enregistrer les réglages", "Save settings"],
      ["Appliquer & recharger le modèle", "Apply & reload model"],
      ["Libérer la VRAM maintenant", "Free VRAM now"],
      ["Extraire le prompt de la zone masquée et le modifier", "Extract and edit the masked-area prompt"],
      ["Aide prompt", "Prompt help"],
      ["Appliquer", "Apply"],
      ["Décrivez la retouche (ou laissez vide pour effacer l'élément)", "Describe the edit (or leave it empty to erase the object)"],
      ["Prompts enregistrés", "Saved prompts"],
      ["Historique des prompts", "Prompt history"],
      ["Enregistrer le prompt", "Save prompt"],
      ["Nombre d'images de référence envoyées à Fibo", "Number of reference images sent to Fibo"],
    ]);
    const localizedStaticNodes = [];
    const localizedStaticAttributes = [];

    function captureStaticLocalizations() {
      if (localizedStaticNodes.length || localizedStaticAttributes.length) return;
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      let textNode;
      while ((textNode = walker.nextNode())) {
        const normalized = textNode.data.trim();
        if (!englishText.has(normalized)) continue;
        const start = textNode.data.indexOf(normalized);
        localizedStaticNodes.push({
          node: textNode,
          original: normalized,
          leading: textNode.data.slice(0, start),
          trailing: textNode.data.slice(start + normalized.length),
        });
      }
      for (const element of document.querySelectorAll("[title], [aria-label], [placeholder], [alt]")) {
        for (const attribute of ["title", "aria-label", "placeholder", "alt"]) {
          if (!element.hasAttribute(attribute)) continue;
          const original = element.getAttribute(attribute);
          if (englishText.has(original)) {
            localizedStaticAttributes.push({ element, attribute, original });
          }
        }
      }
    }
