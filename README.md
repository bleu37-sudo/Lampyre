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

Les profils 6 Go / 8 Go utilisent l'offload par blocs, le streaming asynchrone, le recadrage intelligent, les tuiles et les politiques anti-dépassement WDDM. Les performances réelles dépendent du pilote, de la VRAM réellement disponible et du modèle chargé.

Sur toutes les cartes 6–8 Go, l'optimisation dédiée réduit le coût de transfert
du transformer FIBO :

- stockage FP8 avec calcul FP16/BF16 (`fp8_storage`) ;
- INT8 weight-only via TorchAO lorsqu'il est disponible ;
- NF4 via `bitsandbytes` sur 8 Go lorsqu'il peut rester résident en VRAM ;
- épinglage persistant ou partiel des poids CPU selon la RAM libre ;
- cache des embeddings Qwen3-VL pour les multi-rendus ;
- diagnostics PCIe, format des poids, placement et temps par phase.

Les formats sont sélectionnables dans **Réglages & VRAM > Options Low-VRAM
avancées**. Le mode `Automatique` conserve les cartes ≥ 12 Go en comportement
natif. Les changements de format ou de placement exigent **Appliquer & recharger
le modèle**. Le format `NF4` est replié vers FP8 si le backend n'est pas
disponible ou si la VRAM estimée ne suffit pas pour le placement résident.

## Prérequis
- Windows 10 / 11 (64 bits)
- Carte graphique NVIDIA compatible CUDA (**6 Go de VRAM visé ; validation matérielle recommandée selon le modèle**)
- 16 Go de RAM minimum (**32 Go recommandés**)
- ~30 Go d'espace disque libre pour le modèle local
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
floue reste donc floue. Près de sujets nets, une **passe locale** retouche de
nouveau la zone sur l'original recadré, à résolution quasi native, et n'est
conservée que si l'objet retiré ne réapparaît pas ; le bord net des sujets
voisins non modifiés est préservé. En cas de
mémoire GPU insuffisante pour toutes les tailles de tuile, le repli conserve la
passe globale sans relancer la retouche. Le mode est sélectionnable dans **Réglages & VRAM > Mode
d'édition grande image** ou activable automatiquement au seuil de 16 MP.

Sans masque peint, la case **Mode Auto** de la barre d'outils du masque
(active par défaut) choisit automatiquement le masque de différences
« Équilibré », qui suit la forme de chaque élément modifié (jamais un rectangle
englobant) et ignore les sujets nets simplement redessinés. Décochée, les trois
propositions sont affichées pour validation manuelle. Un long prompt libre est
par ailleurs reformulé par Qwen3-VL en une instruction courte qui nomme chaque
élément à modifier (option désactivable dans les réglages).

Valeurs avancées par défaut :

- passe globale : 1024 px max sur le plus grand côté, alignée sur 16 px et
  plafonnée par le profil modèle ;
- différence : seuil 24, dilatation 16 px (au moins 2,5 px de la passe
  globale), lissage 20 px ;
- sélection HR : au moins 1 % de couverture par tuile ;
- tuiles HR : taille automatique selon la VRAM, chevauchement 96 px.

Les changements qui affectent le placement exigent **Appliquer & recharger le
modèle**. Les budgets, profils, phases, blocs DiT et décisions mémoire sont
exposés dans le panneau de télémétrie et dans `/api/status`.

## Installation et lancement

Lampyre est distribué sous forme d'une archive portable **`lampyre.zip`**. Aucun Python système n'est nécessaire.

1. Téléchargez **`lampyre.zip`** depuis la page des Releases GitHub ou depuis le lien de téléchargement officiel du projet.
2. Extrayez entièrement le contenu de `lampyre.zip` dans un dossier Windows ordinaire, par exemple `C:\Lampyre`.
3. Ne lancez pas directement les fichiers depuis l'archive ouverte ou d'un emplacement temporaire.
4. Dans le dossier extrait, double-cliquez sur **`Lancer_Lampyre.bat`** (ou `lancer_lampyre.bat` selon la casse utilisée).
5. Conservez la fenêtre ouverte : au premier démarrage, Lampyre vérifie NVIDIA, installe automatiquement l'environnement Python portable, Visual C++ Redistributable et les dépendances CUDA.
6. Une fois l'application prête, votre navigateur ouvre Lampyre sur une adresse locale `127.0.0.1`.
7. Lors du premier chargement du modèle Fibo, connectez-vous à Hugging Face, acceptez les conditions d'accès du modèle `briaai/Fibo-2.0-edit-turbo`, créez ou utilisez un jeton **Read**, puis collez-le dans Lampyre. Le modèle et les poids téléchargés sont conservés dans `data\`.

Une deuxième installation n'est pas nécessaire : les dépendances sont vérifiées et réparées automatiquement lors des lancements suivants.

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
- Les requêtes API sont limitées par `Host`, `Origin`, un jeton de session et une taille maximale.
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

Les versions applicatives testées sont figées dans `constraints.txt`. Les
versions PyTorch/torchvision sont séparées dans `constraints-cu124.txt` et
`constraints-cu128.txt` afin de protéger le runtime CUDA installé.

Les tags `vX.Y.Z` sont publiés par la CI Windows après validation que
`VERSION` vaut `X.Y.Z`.
