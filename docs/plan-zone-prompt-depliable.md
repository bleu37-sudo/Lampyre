# Plan d'implémentation — Zone de prompt dépliable (2/3 écran) & Aide à l'amélioration de prompt (texte détaillé / JSON)

## 1. Objectif fonctionnel

Permettre la saisie confortable de prompts très longs ou structurés en JSON directement depuis la zone de prompt principale, tout en intégrant une aide intelligente en haut de la zone dépliée :

1. **Dépliage au clic** : cliquer (ou donner le focus) sur la zone de prompt la déplie pour occuper **2/3 de la hauteur de la fenêtre** (`66.7vh`).
2. **Bouton de réduction** : un bouton dédié dans l'en-tête de la zone dépliée permet de la replier instantanément sans perdre la saisie en cours.
3. **Bouton « Aide prompt » en haut** : placé dans la barre supérieure de la zone dépliée, il permet d'**analyser le prompt actuel** et de l'**améliorer** soit en **prompt plus détaillé**, soit en **prompt structuré en JSON**, tout en conservant l'extraction depuis la zone masquée existante.

---

## 2. État actuel dans le codebase

- **Frontend** :
  - `frontend/index.html` : `#promptInput` est actuellement un `<input type="text">` mono-ligne dans `.toolbar > .prompt-controls`, accompagné du bouton `#promptHelperBtn` qui ouvre la modale `#promptHelperModal`.
  - `frontend/styles.css` : `.toolbar` est une barre horizontale compacte en bas d'écran ; les modales utilisent `z-index: 80` à `100`.
  - `frontend/app.js` : gère `openPromptHelper`, `extractPromptFromMask`, l'historique `promptHistory` et le raccourci `Enter` sur `#promptInput`.
  - `tests/test_frontend_contract.py` : impose l'absence de gestionnaires inline (`onclick`, etc.), la correspondance stricte `data-action` ↔ `function`, la centralisation des appels `fetch` via `api()`, et une taille de `frontend/app.js` inférieure à `70 000` octets.
- **Backend** :
  - `backend/assistant.py` : ne contient actuellement que `description_instruction()` et `bounded_token_count()` (plafonné à 96 tokens, insuffisant pour un prompt détaillé ou JSON).
  - `backend/engine.py` : `describe_masked_region()` et `_describe_with_molmo()` gèrent uniquement la description courte d'une image/crop via Qwen3-VL ou Molmo2.
  - `backend/server.py` : expose `/api/describe-region` et `/api/describe-region-multipart`, protégés par `_inference_lock`.
  - `backend/editing.py` : transmet `clean_prompt` au pipeline (en l'encapsulant si le masque n'est pas natif).

---

## 3. Architecture cible

### 3.1. Frontend — Zone de prompt dépliable

#### Structure HTML (`frontend/index.html`)
- Remplacer `<input type="text" id="promptInput" ...>` par un `<textarea id="promptInput" rows="1" ...>` (en conservant l'ID `#promptInput` pour la compatibilité totale avec `processing.js`, `app.js` et les tests).
- Envelopper la zone de prompt dans un conteneur `#promptEditorShell` (avec état `.expanded`) comprenant :
  1. **En-tête supérieur `#promptEditorHeader`** (visible à l'état déplié) :
     - **À gauche** : bouton **« ✨ Aide prompt »** (`#promptHelperBtn` ou `#promptAssistBtn`) avec accès direct aux actions :
       - *Analyser & améliorer (détaillé)*
       - *Analyser & améliorer (JSON)*
       - *Extraire depuis la zone masquée* (compatibilité avec l'existant)
     - **Au centre** : outils contextuels légers :
       - Sélecteur de langue de l'assistant (`FR` / `EN`)
       - Indicateur JSON (`JSON valide` / `JSON invalide` quand le texte commence par `{` ou `[`) + bouton **Formater JSON** (`data-action="formatPromptJson"`)
       - Compteur discret de caractères / lignes
     - **À droite** : bouton **« Réduire »** (`#collapsePromptBtn`, `data-action="collapsePromptEditor"`, `aria-expanded="true"`, raccourci `Échap`).
  2. **Zone de saisie principale** : `<textarea id="promptInput">` occupant toute la hauteur restante du panneau déplié, avec défilement vertical fluide (`overflow-y: auto`), police monospace automatique ou activable pour le JSON, et `spellcheck="false"` lorsque du JSON est détecté.
  3. **Bandeau d'analyse / aperçu d'amélioration** (affiché dans le panneau lorsqu'une analyse/amélioration est exécutée) :
     - Résumé court de l'analyse du prompt actuel (points forts, manques détectés : sujet, éclairage, style, contraintes).
     - Proposition générée (texte détaillé ou JSON indenté) avec boutons **Appliquer**, **Remplacer et lancer**, ou **Annuler** (pour ne jamais écraser silencieusement le prompt de l'utilisateur).

#### Comportement & CSS (`frontend/styles.css`)
- **État replié (défaut)** :
  - `#promptInput` affiche une hauteur compacte d'une ligne (`height: 36px`), parfaitement alignée dans `.toolbar`.
  - `#promptEditorHeader` est masqué (`display: none`).
- **État déplié (`.expanded`)** :
  - Le conteneur `#promptEditorShell.expanded` se déploie vers le haut depuis la barre inférieure (`position: fixed; left: 18px; right: 18px; bottom: <hauteur toolbar>; height: 66.67vh; max-height: calc(100vh - 96px); z-index: 65;`).
  - Transition fluide sur hauteur/opacité (`transition: height 180ms ease, opacity 150ms ease`), respectant `prefers-reduced-motion`.
  - Responsive mobile (`@media (max-width: 760px)`) : marges latérales réduites (`left: 8px; right: 8px; height: 66.67vh;`).
- **Interactions clavier & souris** :
  - **Clic / focus sur `#promptInput`** → déplie automatiquement la zone (`expandPromptEditor()`).
  - **Bouton « Réduire »** ou touche **`Escape`** → replie la zone (`collapsePromptEditor()`) en conservant le contenu intact.
  - **Touche `Enter`** :
    - À l'état replié : comportement actuel (`Enter` sans `Shift` lance `runEdit()`).
    - À l'état déplié : `Enter` insère un retour à la ligne (indispensable pour les prompts longs et le JSON) ; **`Ctrl+Enter`** lance `runEdit()`.
  - **Touche `Tab`** (optionnel, quand contenu JSON détecté) : insère 2 espaces au lieu de quitter le champ.
  - **Sélection dans l'historique (`#promptPresetSelect`)** : met à jour `#promptInput` sans perdre la possibilité de déplier.

#### Découpage JS (respect de la limite `< 70 Ko` de `frontend/app.js`)
- Créer un nouveau module dédié **`frontend/prompt-editor.js`** (chargé avant `app.js` dans `frontend/index.html` et ajouté à `SCRIPT_MODULES` dans `tests/test_frontend_contract.py`) contenant :
  - `expandPromptEditor()`, `collapsePromptEditor()`, `togglePromptEditor()`
  - Détection / validation / formatage JSON (`inspectPromptJson()`, `formatPromptJson()`)
  - Gestion de l'assistant d'amélioration (`openPromptAssistPanel()`, `runPromptEnhancement(mode)`, `applyEnhancedPrompt(runAfter)`)
  - Mise à jour du compteur de caractères/lignes et des attributs ARIA (`aria-expanded`).
- Conserver `openPromptHelper()` / `extractPromptFromMask()` fonctionnels et accessibles depuis le même bouton/panneau « Aide prompt ».
- Ajouter toutes les nouvelles chaînes FR/EN dans **`frontend/i18n.js`**.

---

### 3.2. Backend — Analyse et amélioration de prompt (détaillé & JSON)

#### 1. Module `backend/assistant.py`
Ajouter les helpers dédiés sans casser les fonctions existantes :
- `enhance_instruction(current_prompt: str, mode: str, language: str, has_image: bool) -> str`
  - `mode == "detailed"` : demande au modèle d'analyser brièvement le prompt actuel (manques, ambiguïtés) puis de produire un prompt de retouche photo riche et précis (sujet, matériaux, lumière, atmosphère, composition, intégration réaliste).
  - `mode == "json"` : demande d'analyser brièvement le prompt actuel puis de le transformer en un objet JSON structuré optimisé pour la génération/retouche (ex. `short_description`, `edit_instruction`, `objects`, `background_setting`, `lighting`, `aesthetics`, `photographic_characteristics`, `style_medium`, `constraints`).
- `bounded_enhance_token_count(value: int, mode: str) -> int` :
  - Plage plus large que `bounded_token_count` (ex. défaut `320` pour `"detailed"`, `640` pour `"json"`, borné entre `64` et `1024`).
- `parse_enhancement_output(raw_text: str, mode: str) -> dict` :
  - Sépare proprement l'analyse courte (`analysis`) et le prompt amélioré (`enhanced_prompt`).
  - Pour `mode == "json"` : extrait le bloc JSON (suppression des balises ```` ```json ````), valide via `json.loads()`, réindente proprement (`indent=2, ensure_ascii=False`), et renvoie `valid_json: bool`.

#### 2. Module `backend/engine.py`
Ajouter `enhance_prompt(...)` sur `LampyreEngine` :
- Signature :
  ```python
  def enhance_prompt(
      self,
      prompt: str,
      mode: str = "detailed",
      language: str = "fr",
      image: Image.Image | None = None,
      mask: Image.Image | None = None,
      max_new_tokens: int | None = None,
      settings: dict | None = None,
  ) -> dict:
  ```
- Réutilise l'encodeur configuré dans les réglages (`qwen3-vl` du pipeline chargé, ou `molmo2-4b` / `molmo2-8b`).
- Supporte **deux contextes** :
  - **Texte seul** (amélioration pure du prompt saisi, même si aucune zone n'est masquée).
  - **Texte + image/crop** (si une image est chargée, envoi optionnel du crop masqué ou d'une miniature de l'image pour contextualiser l'amélioration).
- Retourne `{ "analysis": str, "enhanced_prompt": str, "mode": str, "valid_json": bool | None, "duration_ms": int }`, avec journalisation `[AIDE PROMPT]` et `self.flush_vram(...)`.

#### 3. Module `backend/server.py`
- Ajouter le schéma Pydantic `EnhancePromptRequest` (`prompt: str`, `mode: Literal["detailed", "json"]`, `language: str = "fr"`, `image_b64: str = ""`, `mask_b64: str = ""`).
- Ajouter l'endpoint `POST /api/enhance-prompt` (et `POST /api/enhance-prompt-multipart` si transport multipart avec crop image) :
  - Vérifie que le modèle est prêt (`503` sinon).
  - Valide que `prompt.strip()` n'est pas vide (`400` sinon).
  - Acquiert `_inference_lock` (`409` si occupé) et met à jour `_set_status(processing=True/False)`.
  - Retourne le résultat enrichi de `telemetry`.

#### 4. Vérification compatibilité prompts JSON dans `backend/editing.py`
- Vérifier le comportement lorsque `clean_prompt` est un JSON valide (détection simple `clean_prompt.startswith("{")`) :
  - S'assurer qu'il n'est pas tronqué ni corrompu lors de l'encapsulation `has_mask_pixels and not has_native_mask` (ex. préfixer proprement l'instruction de masque sans casser la structure JSON, ou conserver le JSON intact selon ce que le pipeline attend).

---

## 4. Plan d'exécution par étapes

### Étape 1 — Backend : logique d'analyse et d'amélioration
1. Étendre `backend/assistant.py` avec les instructions `detailed` / `json`, les bornes de tokens étendues et le parseur/formateur JSON.
2. Implémenter `enhance_prompt()` dans `backend/engine.py` (support `qwen3-vl` et `molmo2`, mode texte seul et mode avec contexte image).
3. Exposer `POST /api/enhance-prompt` (et multipart si besoin) dans `backend/server.py`.
4. Vérifier le passage des prompts longs / JSON dans `backend/editing.py`.

### Étape 2 — Frontend : zone de prompt dépliable (2/3 hauteur)
1. Mettre à jour `frontend/index.html` : passer `#promptInput` en `<textarea>`, ajouter `#promptEditorShell`, l'en-tête supérieur `#promptEditorHeader` avec le bouton **Aide prompt** en haut et le bouton **Réduire** à droite, ainsi que la zone d'affichage de l'analyse/proposition.
2. Ajouter les styles dans `frontend/styles.css` (état replié, état déplié `66.67vh`, barre supérieure, badge JSON, responsive mobile, focus clavier).
3. Créer `frontend/prompt-editor.js` pour gérer :
   - Dépliage au clic/focus et repliage via bouton « Réduire » ou `Échap`.
   - Raccourcis clavier (`Enter` vs `Ctrl+Enter`).
   - Validation/formatage JSON en direct et compteur de caractères.
   - Appels API vers `/api/enhance-prompt` via `api()` pour les modes **Détaillé** et **JSON** + affichage de l'analyse et application contrôlée.
4. Ajouter les traductions FR/EN dans `frontend/i18n.js` et vérifier l'intégration dans `frontend/app.js` et `frontend/processing.js` (désactivation des boutons pendant le traitement GPU).

### Étape 3 — Tests et validation
1. **Tests unitaires backend** :
   - Ajouter des tests pour `backend/assistant.py` (génération des instructions `detailed` et `json`, extraction/validation/formatage JSON avec ou sans fences Markdown, gestion des erreurs JSON).
   - Ajouter des tests d'endpoint `/api/enhance-prompt` dans `tests/test_server.py` (validation prompt vide → `400`, verrou occupé → `409`, succès `detailed` et `json`).
2. **Tests contrats frontend** :
   - Mettre à jour `SCRIPT_MODULES` dans `tests/test_frontend_contract.py` pour inclure `prompt-editor.js`.
   - Ajouter un test vérifiant la présence de `#promptEditorShell`, `#collapsePromptBtn`, le `<textarea id="promptInput">`, l'absence de handlers inline et la liaison des `data-action`.
3. **Vérification manuelle UI** :
   - Clic sur la zone de prompt → dépliage fluide à 2/3 de la hauteur de la fenêtre.
   - Collage d'un prompt long et d'un JSON multi-lignes → défilement fluide, détection et formatage JSON.
   - Clic sur « Réduire » (et touche `Échap`) → retour propre à la barre compacte sans perte de texte.
   - Clic sur « Aide prompt » en haut → analyse du prompt actuel, amélioration en texte détaillé, amélioration en JSON valide, et possibilité d'accepter ou d'annuler.

---

## 5. Fichiers impactés

| Fichier | Nature du changement |
| --- | --- |
| `backend/assistant.py` | Instructions d'analyse/amélioration (`detailed`, `json`), plafond de tokens dédié, parseur/formateur JSON |
| `backend/engine.py` | Méthode `enhance_prompt()` (Qwen3-VL & Molmo2, texte seul ou avec image) |
| `backend/server.py` | Schéma `EnhancePromptRequest` et endpoint `/api/enhance-prompt` |
| `backend/editing.py` | Vérification/adaptation de l'encapsulation des prompts JSON longs |
| `frontend/index.html` | Passage en `<textarea>`, conteneur dépliable, barre supérieure avec « Aide prompt » et « Réduire » |
| `frontend/styles.css` | Styles replié/déplié (`66.67vh`), en-tête, panneau d'analyse, badge JSON, responsive |
| `frontend/prompt-editor.js` | Nouveau module JS dédié au dépliage, à l'édition JSON et à l'amélioration de prompt |
| `frontend/app.js` | Adaptation mineure du câblage clavier/assistant existant |
| `frontend/processing.js` | Désactivation des nouveaux contrôles pendant les traitements GPU |
| `frontend/i18n.js` | Traductions FR/EN des nouveaux libellés et messages |
| `tests/test_frontend_contract.py` | Ajout de `prompt-editor.js` et tests de contrat sur la zone dépliable |
| `tests/test_server.py` | Tests de l'endpoint `/api/enhance-prompt` |
| `tests/test_assistant.py` | Nouveaux tests unitaires pour `backend/assistant.py` |

---

## 6. Points d'attention / décisions à confirmer avant implémentation

- **Comportement du clic hors de la zone dépliée** : vaut-il mieux que la zone ne se réduise **que** via le bouton « Réduire » / touche `Échap` (pour éviter toute fermeture accidentelle pendant la rédaction d'un long JSON), ou aussi au clic sur le canvas ? *(Recommandation : uniquement bouton « Réduire » + `Échap`, plus sûr pour les longs prompts.)*
- **Contexte image lors de l'amélioration** : par défaut, l'amélioration du prompt actuel doit-elle envoyer uniquement le texte (plus rapide, fonctionne même sans masque) ou inclure aussi le crop de la zone masquée quand une image est chargée ? *(Recommandation : case à cocher « Tenir compte de l'image / zone masquée » activée si une image est chargée.)*
- **Schéma JSON cible** : utiliser un schéma JSON générique structuré pour la retouche/génération photo (ex. style FIBO) ou un schéma spécifique défini par l'utilisateur ?
