# Lampyre — Retouche Photo IA Locale

Application locale de retouche d'image par masque propulsée par **`briaai/Fibo-2.0-edit-turbo`** sur GPU NVIDIA, avec des profils mémoire ciblant les cartes dès **6 Go de VRAM**.

## Fonctionnalités principales

- **Retouche locale par masque** : sélectionnez une photo, peignez la zone à modifier, décrivez la transformation et lancez Fibo 2.0 Edit Turbo. Lampyre traite uniquement la zone utile ou les tuiles nécessaires pour limiter l'usage mémoire.
- **Outils de masque complets** : pinceau, gomme, lasso polygonal, sélection rectangulaire, taille du pinceau, teinte du masque, effacement global, inversion, import et export du masque.
- **Assistant Prompt intégré** : extrait automatiquement une description de la zone masquée avec Qwen3-VL, Molmo2-4B ou Molmo2-8B, puis permet de modifier le prompt. Des modèles rapides sont proposés pour remplacer, supprimer, recolorer ou améliorer lumière et texture.
- **Prompts réutilisables** : historique des prompts, enregistrement d'un prompt personnalisé et choix direct depuis l'interface.
- **Chargement simple** : glisser-déposer, sélecteur de fichier ou collage depuis le presse-papiers. Une décision de résolution peut être demandée pour les grandes images.
- **Multi-rendus** : générez plusieurs variantes avec des graines différentes et conservez plusieurs versions dans la même session.
- **Versions et comparaison** : gestion Originale/v1/v2…, activation ou suppression de chaque version, téléchargement individuel et comparateur interactif Avant / Après.
- **Export** : enregistrer la version active au format **PNG, JPG ou WEBP**.
- **Agrandissement avec IA** : agrandissement ×2 ou ×4 via Kandinsky ImageSR, téléchargement automatique du modèle ImageSR lors du premier usage.
- **Zoom et déplacement** : zoom, ajustage à l'écran, déplacement au clic-molette ou depuis la barre d'outils.
- **Annuler/Rétablir** : historique des tracés de masque avec `Ctrl+Z`, `Ctrl+Y` et les boutons dédiés.
- **Contrôle du rendu** : indicateur non bloquant, chronométrage, journaux de traitement et possibilité de demander l'annulation des rendus haute résolution.
- **Interface bilingue** : français et anglais, avec navigation clavier et dialogues accessibles.
- **Télémétrie VRAM** : GPU, mémoire libre/allouée, modèle chargé, dtype, stratégie d'offload, profil actif, région de rendu, temps d'inférence et pic VRAM.
- **Installation et mises à jour Windows 1-clic** : Python 3.11 portable, Redistributable Visual C++ x64 et PyTorch CUDA installés automatiquement lors du premier lancement.
- **Sécurité locale** : serveur sur `127.0.0.1`, jeton de session, restrictions d'origine/hôte, validation des images et données utilisateur conservées dans `data\`.

## Adaptation GPU

Lampyre détecte automatiquement la carte NVIDIA et sélectionne une distribution PyTorch compatible :

- PyTorch CUDA 12.8 pour les architectures Blackwell SM 12.x et séries RTX 50 ;
- PyTorch CUDA 12.4 pour les autres GPU NVIDIA compatibles ;
- repli de diagnostic en mode CPU lorsque CUDA n'est pas disponible.

Les profils 6 à 24 Go utilisent l'offload par blocs, le streaming asynchrone, le recadrage intelligent, les tuiles et les politiques anti-dépassement WDDM. Les performances réelles dépendent du pilote, de la VRAM réellement disponible et du modèle chargé.

Sélection automatique du format du transformer FIBO selon la VRAM :

| VRAM | Profil | Transformer | Placement |
|---|---|---|---|
| ≤ 6,6 Go | `6gb` | FP8 stockage | streaming par blocs |
| ≤ 9,2 Go | `8gb` | NF4 | résident en VRAM |
| ≤ 12,8 Go | `12gb` | NF4 | résident en VRAM |
| ≤ 20,5 Go | `16gb` | NF4 (FP8 stockage sans `bitsandbytes`) | résident en VRAM |
| ≤ 28 Go | `24gb` | BF16 natif | résident en VRAM (text encoder en streaming) |
| > 28 Go | `high` | BF16 natif | tout le pipeline en VRAM |

Sur toutes les cartes 6–24 Go, l'optimisation dédiée réduit le coût de transfert
du transformer FIBO :

- stockage FP8 avec calcul FP16/BF16 (`fp8_storage`), résident sur 16 Go sans `bitsandbytes` ;
- INT8 weight-only via TorchAO lorsqu'il est disponible ;
- NF4 via `bitsandbytes` sur 8, 12 et 16 Go lorsqu'il peut rester résident en VRAM
  (sur 12 Go, cela évite aussi de garder 15 Go de poids BF16 en RAM) ;
- cache NF4 local du transformer : après le premier chargement, le transformer
  quantifié est réutilisé depuis `data\models\Fibo-2.0-edit-turbo-nf4-cache`
  (~4,2 Go) au lieu d'être requantifié à chaque lancement ;
- épinglage persistant ou partiel des poids CPU selon la RAM libre ;
- cache des embeddings Qwen3-VL pour les multi-rendus (mêmes embeddings que le
  pipeline : image prétraitée et masque compris) ;
- diagnostics PCIe, format des poids, placement et temps par phase.

Les formats sont sélectionnables dans **Réglages & VRAM > Options Low-VRAM
avancées**. Le mode `Automatique` conserve les cartes > 28 Go en comportement
natif. Les changements de format ou de placement exigent **Appliquer & recharger
le modèle**. Le format `NF4` est replié vers FP8 si le backend n'est pas
disponible ; un transformer résident qui ne tient pas dans la VRAM disponible
repasse en streaming par blocs.

### Variantes des poids sur disque

| Variante | Espace disque | Cartes | Contenu |
|---|---|---|---|
| Officielle BF16 (défaut) | ~25,5 Go | toutes | dépôt Bria complet |
| Hybride NF4 | ~13,4 Go | 8, 12 et 16 Go | transformer NF4 + text encoder, VAE et polices officiels |
| NF4 complète | ~7,4 Go | 12 et 16 Go | transformer et text encoder Qwen3-VL en NF4 |

Les variantes NF4 utilisent un transformer pré-quantifié par la communauté
(`userisnotavailable/Fibo-2.0-edit-turbo-6GB-VRAM`, révision figée, tailles
vérifiées), sous la même licence CC BY-NC 4.0 que FIBO et non vérifié par Bria.
Les fichiers officiels (polices, VAE, text encoder) exigent toujours le jeton et
l'acceptation des conditions Bria ; s'ils sont déjà présents localement, ils sont
réutilisés par lien dur, sans retéléchargement ni double occupation du disque.
En profil 6 Go, en profil ≥ 24 Go ou sans `bitsandbytes`, la variante
officielle est utilisée automatiquement.

Le pilote NVIDIA peut déborder silencieusement dans la RAM partagée (5 à 10 fois
plus lent). Lampyre plafonne déjà son allocateur dans la VRAM dédiée ; vous pouvez
aussi régler « CUDA – Sysmem Fallback Policy » sur « Prefer No Sysmem Fallback »
pour `runtime\python.exe` dans le panneau de configuration NVIDIA.

## Prérequis
- Windows 10 / 11 (64 bits)
- Carte graphique NVIDIA compatible CUDA (**6 Go de VRAM visé ; validation matérielle recommandée selon le modèle**)
- 16 Go de RAM minimum (**32 Go recommandés**)
- ~30 Go d'espace disque libre pour le modèle local (~8 à 14 Go avec une variante NF4)
- Compte [Hugging Face](https://huggingface.co/briaai/Fibo-2.0-edit-turbo) (conditions du modèle acceptées + jeton *Read*)

## Mode Low-VRAM

Le mode standard reste actif par défaut. Dans **Réglages & VRAM**, le
gestionnaire Low-VRAM peut être activé séparément avec les profils 0 à 5 :

- profil 0 : placement direct, sans streaming, pour une VRAM haute ;
- profils 1 à 3 : offload groupé et budgets mémoire progressifs ;
- profil 4 : profil recommandé pour 6 à 8 Go, avec streaming DiT et pinning
  partiel ;
- profil 5 : profil secours, préfetch minimal et repli synchrone.

Une image au-delà du seuil de travail (1 MP natif par défaut) demande à l'import
une décision explicite : réduction alignée sur 16 px ou conservation de la
résolution en tuiles chevauchantes. Le traitement par tuiles préserve les
dimensions, mais ne constitue pas une attention globale et peut donc limiter
la cohérence sémantique sur de grandes distances.

Le mode **Très haute résolution (Global → Tuiles)** exécute une passe unique
cadrée sur la zone masquée (ou sur toute l'image sans masque), agrandit cette
retouche à la résolution native du masque, détecte uniquement les zones
réellement modifiées dans le masque peint, puis restaure des détails fins à la
résolution originale par tuiles HR chevauchantes. La dilatation et le fondu
peuvent étendre légèrement la sélection autour du masque peint. Il conserve
l'image originale HR hors de la sélection et fusionne les sorties HR par
bandes de 256 px avec un cache temporaire, afin de ne pas allouer un accumulateur
float32 plein cadre. La demande n'est envoyée qu'à la passe initiale ; chaque
tuile HR reçoit le contexte de la zone retouchée **sans masque natif** (FIBO ne
peut donc rien réinventer : ni personne fantôme, ni texte). La netteté locale
de l'original, rapportée au bruit propre à l'image (calibré automatiquement à
chaque retouche), décide du traitement de chaque tuile : en zone floue (bokeh,
arrière-plan), la tuile est un agrandissement fidèle de la passe globale
complété par le grain photographique d'origine, sans aucune génération ; en
zone nette, FIBO restitue les détails haute fréquence, plafonnés au niveau de
l'original voisin (basses fréquences ancrées à la passe initiale). Une zone
floue reste donc floue. Enfin, le **détail natif** (pores, poils, grain,
fibres, contours nets), que l'agrandissement efface et que FIBO ne recrée pas,
est rendu : là où la passe globale n'a rien changé (seuil calibré
automatiquement sur sa fidélité hors sélection), le détail de l'original est
restitué à l'identique ; là où le contenu s'est déplacé ou déformé (sourire,
regard, tête qui pivote), l'original est recalé par flux optique et son détail
(sourcils, cils, mèches, contours) est rendu à sa nouvelle place, seulement là
où la retouche montre la même structure au même contraste (un objet retiré ou
un œil fermé ne reviennent jamais) ; là où le contenu est nouveau, la
micro-texture est
empruntée à l'original intact voisin, bloc par bloc, sans motif sur les
aplats, et jamais au-delà du niveau de détail de l'original voisin. Les
raccords de teinte sur une même surface (visage repris par morceaux) sont
recalés sur l'original, sans toucher aux vrais contours. Une demande de
lissage (« lisse la peau ») désactive la restitution du détail.
Près de sujets nets, une **passe locale** retouche de
nouveau la zone sur l'original recadré, à résolution quasi native, et n'est
conservée que si l'objet retiré ne réapparaît pas ; le bord net des sujets
voisins non modifiés est préservé. Une grande zone (chevelure, vêtement) est
retouchée ainsi en tuiles natives : chaque tuile garde la teinte de la passe
globale et n'apporte que le détail fin (mèches, tissage), sans raccord. En cas de
mémoire GPU insuffisante pour toutes les tailles de tuile, le repli conserve la
passe globale sans relancer la retouche. Le mode est sélectionnable dans **Réglages & VRAM > Mode
d'édition grande image** ou activable automatiquement au seuil de 16 MP.

**Fidélité colorimétrique** (réglage `color_fidelity`, actif par défaut). FIBO
déplace légèrement la balance des couleurs de toute la zone qu'il redessine
(dominante de 1 à 3 ΔE00). Dans les deux modes, la dérive est mesurée en
CIEDE2000 sur les pixels que la retouche ne devait pas changer, puis retirée
par une transformation **globale** (gain et décalage par canal, comme une
« correspondance de la couleur ») : elle s'applique aussi au contenu nouveau,
supprime la marche de couleur au bord du masque et ne peut faire réapparaître
aucun objet retiré. Une dérive trop forte pour en être une (virage, exposition
voulue) n'est jamais corrigée. Le prompt envoyé à FIBO reçoit en outre une
consigne de préservation des couleurs, de la balance des blancs et des tons
chair, qui réduit les changements parasites hors de la cible. Une demande de
retouche globale de la couleur ou de la lumière (« noir et blanc », « plus
chaud », « augmente le contraste », « white balance »…) désactive ces deux
mesures. Le test `Tester_Images.bat` rapporte, pour chaque image, le ΔE00 et la
dominante (ΔL/Δa/Δb) des parties du masque non redessinées ; au-delà de 2 ΔE00
(seuil perceptible pour un œil exercé), le cas passe en ALERTE.

Le bouton **Masque AUTO** de la barre de titre (actif par défaut) change à
chaque clic de mode ; le choix est mémorisé dans le navigateur de chaque
utilisateur et transmis avec chacune de ses retouches :

- **Masque AUTO** : la fenêtre d'outils du masque est masquée et le masque
  peint ignoré ; le masque de différences « Équilibré », qui suit la forme de
  chaque élément modifié (jamais un rectangle englobant) et ignore les sujets
  nets simplement redessinés, est choisi automatiquement ;
- **Masque Semi-Auto** : même détection, mais les trois propositions de masque
  sont affichées pour validation manuelle ;
- **Masque Manuel** : la fenêtre d'outils du masque est affichée et la
  retouche se limite au masque peint.

Un long prompt libre est
par ailleurs reformulé par Qwen3-VL en une instruction courte qui nomme chaque
élément à modifier (option désactivable dans les réglages).

Valeurs avancées par défaut :

- passe globale : 1024 px max sur le plus grand côté, alignée sur 16 px et
  plafonnée par le profil modèle ;
- différence : seuil 24, dilatation 16 px (au moins 2,5 px de la passe
  globale), lissage 20 px ;
- sélection HR : au moins 1 % de couverture par tuile ;
- tuiles HR : taille automatique, chevauchement 96 px. La VRAM fixe la taille
  maximale (marge réelle sous le plafond de l'allocateur quand le transformer
  reste en VRAM, VRAM libre sinon) ; sous ce maximum, Lampyre retient la taille
  (768 px minimum) qui minimise le coût estimé de la grille réelle, car à
  nombre de tuiles égal une tuile plus grande est plus lente (en VHR, une tuile
  floue, traitée sans FIBO, ne compte presque pas). Une zone plus
  petite qu'une tuile reçoit une seule tuile centrée sur elle.

Les changements qui affectent le placement exigent **Appliquer & recharger le
modèle**. Les budgets, profils, phases, blocs DiT et décisions mémoire sont
exposés dans le panneau de télémétrie et dans `/api/status`.

## Installation et lancement

Lampyre est distribué sous forme d'une archive portable **`lampyre.zip`**. Aucun Python système n'est nécessaire.

### Lancement avec Docker

Sous Windows avec Docker Desktop, un pilote NVIDIA récent et le backend GPU WSL 2
activé, double-cliquez sur `Docker.bat`. Le script charge le nom d'utilisateur
et le mot de passe depuis `Documents\lampyre.conf` (ou les emplacements
`OneDrive\Documents` et `Mes documents`). Si ce fichier n'existe pas, ils sont
demandés puis enregistrés dans ce fichier. Il construit ensuite l'image avec le
moteur PyTorch CUDA adapté à la carte, démarre le conteneur avec `--gpus all`, puis publie Lampyre dans un
Cloudflare Quick Tunnel protégé par Caddy. Le navigateur ouvre l'URL
`https://*.trycloudflare.com` affichée à la fin du script.

Le dossier `data\` de l'installation est monté dans le conteneur : les modèles
téléchargés, la configuration, le jeton Hugging Face et les journaux restent
donc persistants même après la suppression ou la reconstruction du conteneur.
Le port backend de Lampyre n'est pas publié sur l'hôte : seul le tunnel Cloudflare
protégé par l'authentification Caddy est accessible. Les journaux temps réel
sont disponibles avec `docker.exe logs -f lampyre`.

1. Téléchargez **`lampyre.zip`** depuis la page des Releases GitHub ou depuis le lien de téléchargement officiel du projet.
2. Extrayez entièrement le contenu de `lampyre.zip` dans un dossier Windows ordinaire, par exemple `C:\Lampyre`.
3. Ne lancez pas directement les fichiers depuis l'archive ouverte ou d'un emplacement temporaire.
4. Dans le dossier extrait, double-cliquez sur **`Lancer_Lampyre.bat`** (ou `lancer_lampyre.bat` selon la casse utilisée).
5. Conservez la fenêtre ouverte : au premier démarrage, Lampyre vérifie NVIDIA, installe automatiquement l'environnement Python portable, Visual C++ Redistributable et les dépendances CUDA.
6. Une fois l'application prête, votre navigateur ouvre Lampyre sur `127.0.0.1:38888`. Si ce port est occupé, Lampyre choisit automatiquement le premier port libre entre `38201` et `38400`.
7. Lors du premier chargement du modèle Fibo, connectez-vous à Hugging Face, acceptez les conditions d'accès du modèle `briaai/Fibo-2.0-edit-turbo`, créez ou utilisez un jeton **Read**, puis collez-le dans Lampyre. Le modèle et les poids téléchargés sont conservés dans `data\`.

Une deuxième installation n'est pas nécessaire : les dépendances sont vérifiées et réparées automatiquement lors des lancements suivants.

### Tunnel Cloudflare et utilisation à plusieurs

Pour servir Lampyre via un tunnel Cloudflare, lancez `Service_web.bat` à la
place du lanceur habituel. Ce mode fixe l'adresse locale sur
`http://127.0.0.1:38888`, n'ouvre pas le navigateur et accepte les en-têtes
`Host`/`Origin` envoyés par le tunnel. Configurez le service Cloudflare pour
joindre cette adresse locale. Les deux lanceurs utilisent le même serveur :
seule la configuration change.

Plusieurs personnes peuvent utiliser Lampyre en même temps :

- chaque navigateur reçoit sa propre session (progression, choix du masque VHR,
  annulation et résultats ne sont visibles que par elle) ;
- les traitements GPU (retouche, agrandissement, analyse et amélioration de
  prompt) passent dans une **file d'attente** : un seul s'exécute à la fois, les
  suivants affichent leur position. Chaque session a au plus un traitement en
  attente ou en cours ;
- les traitements sont suivis de façon asynchrone, ce qui évite la coupure des
  requêtes longues par le tunnel ;
- un traitement en attente dont la page ne répond plus est abandonné.

**Administration.** Les réglages serveur (enregistrement, rechargement du
modèle, réglages mémoire), la libération de la VRAM, le jeton Hugging Face et
les mises à jour sont réservés à l'administrateur. Une session ouverte depuis la
machine elle-même (`127.0.0.1`) est administratrice d'office. À distance, saisissez
le code de `data\admin_code.txt` (généré au premier lancement de
`Service_web.bat`, modifiable) dans **Réglages & VRAM > Accès administrateur**.
Les autres utilisateurs peuvent ajuster les réglages de rendu pour leurs propres
retouches, sans toucher au placement mémoire.

Les filtres de source étant désactivés dans ce mode, l'URL Cloudflare ne doit
être partagée qu'avec des personnes autorisées ; protégez-la de préférence avec
Cloudflare Access. Pour revenir au fonctionnement local, fermez
`Service_web.bat` puis utilisez `Lancer_Lampyre.bat`.

Variables facultatives : `LAMPYRE_MAX_QUEUE` (taille de la file, 20),
`LAMPYRE_MAX_SESSIONS` (200), `LAMPYRE_SESSION_IDLE_SECONDS` (expiration des
sessions inactives, 7200), `LAMPYRE_ABANDONED_JOB_SECONDS` (120),
`LAMPYRE_ADMIN_CODE` (remplace le fichier de code).

### Prérequis GPU

Lampyre nécessite une carte NVIDIA compatible avec CUDA. Pour les cartes RTX 50/Blackwell, CUDA 12.8 est sélectionné ; pour les architectures NVIDIA plus anciennes compatibles, CUDA 12.4 est utilisé.

## Mise à jour automatique
- Lampyre vérifie les nouvelles GitHub Releases au démarrage.
- La mise à jour est disponible dans **Réglages & VRAM > Mise à jour Lampyre**.
- Le programme télécharge `lampyre.zip` et installe les nouveaux fichiers sans Git, en arrière-plan afin de garder l'interface utilisable.
- Vos données locales (`data\`), votre environnement Python portable (`runtime\`) et votre jeton Hugging Face sont conservés.
- Lampyre signale la fin de l'installation ; utilisez ensuite **Redémarrer Lampyre** pour appliquer la mise à jour.
- Les Releases et le repli `lampyre.zip` de la branche sont vérifiés par SHA-256 ; l'installation est transactionnelle avec sauvegarde, migration d'inventaire et retour arrière.
- L'ancien lanceur reste protégé pendant une mise à jour. Les changements de `requirements.txt` ou des contraintes déclenchent leur réinstallation.

## Dépannage

- Si aucune carte NVIDIA n'est détectée, installez ou mettez à jour le pilote NVIDIA, redémarrez Windows puis relancez `Lancer_Lampyre.bat`.
- Si l'installation échoue ou que Visual C++ Redistributable est demandé, acceptez l'autorisation Windows puis consultez `data\installation.log`.
- Si l'application ne s'ouvre pas automatiquement, ouvrez l'adresse locale affichée dans la fenêtre Lampyre.
- Pour une réinstallation de l'environnement Python/CUDA sans lancer l'interface : `Lancer_Lampyre.bat --setup-only`.
- Les journaux techniques rotatifs sont enregistrés dans `data\lampyre.log`.
- En cas d'erreur de mémoire GPU (`CUDA out of memory`), le panneau de journaux affiche un bloc `[OOM]` : message PyTorch, VRAM libre/allouée/réservée, plafond de l'allocateur, configuration (format des poids, placement, offload), taille de chaque composant et cause probable. Si le plafond de l'allocateur est en cause alors que de la VRAM reste libre, Lampyre le relève automatiquement et relance la retouche une fois (`[OOM RÉCUPÉRATION]`).

## Sécurité locale
- Le serveur écoute uniquement sur `127.0.0.1`.
- En lancement normal, les requêtes API sont limitées par `Host`, `Origin`, un jeton de session et une taille maximale.
- `Service_web.bat` désactive seulement les contrôles `Host`/`Origin` ; les sessions individuelles, le rôle administrateur, la limite de création de sessions par adresse et les limites de taille restent actifs.
- Les images sont validées avant décodage complet.
- `data\config.json` est écrit atomiquement et les logs sont rotatifs.
- Les images sont transférées en `multipart/form-data` pour éviter l'augmentation de volume du base64.

## Développement

Prérequis : Python 3.11.

```bat
runtime\python.exe -m unittest discover -s tests -p "test_*.py"
runtime\python.exe -m ruff check backend launcher.py tests
runtime\python.exe -m pip check
runtime\python.exe scripts\check_low_vram.py --cpu
runtime\python.exe scripts\check_low_vram.py --cuda
```

Vérification réelle de chaque modèle (FIBO dans tous ses formats et variantes,
assistant Qwen3-VL, Molmo2-4B/8B, Kandinsky ImageSR) sur la machine :

```bat
runtime\python.exe scripts\check_models.py --list
runtime\python.exe scripts\check_models.py --quick
runtime\python.exe scripts\check_models.py --cases F1,F4,S1
```

Le rapport (`report.md`, `report.json`, images produites) est écrit dans
`data\tests\check_models_<date>\`. Les cartes 6/8/12 Go et les GTX 1660 / 1070 Ti
sont simulées sur une carte plus grande via `LAMPYRE_SIMULATE_VRAM_MB`,
`LAMPYRE_SIMULATE_GPU_NAME` et `LAMPYRE_SIMULATE_COMPUTE_CAPABILITY` (mémoire,
réglages et chemins de code ; pas la vitesse ni le PCIe). Le même contrôle est
disponible dans la suite de tests avec `set LAMPYRE_MODEL_SMOKE=1`.

Les versions applicatives testées sont figées dans `constraints.txt`. Les
versions PyTorch/torchvision sont séparées dans `constraints-cu124.txt` et
`constraints-cu128.txt` afin de protéger le runtime CUDA installé.

Les tags `vX.Y.Z` sont publiés par la CI Windows après validation que
`VERSION` vaut `X.Y.Z`.
