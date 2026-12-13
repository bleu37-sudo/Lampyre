# Lampyre — Retouche Photo IA Locale

Application locale de retouche d'image par masque propulsée par **`briaai/Fibo-2.0-edit-turbo`** sur GPU NVIDIA, avec des profils mémoire ciblant les cartes dès **6 Go de VRAM**.

## Fonctionnalités
- **Installation 1-clic sous Windows** : environnement Python 3.11 portable, Redistributable Microsoft Visual C++ x64 et PyTorch CUDA installés automatiquement au premier lancement via `Lancer_Lampyre.bat`.
- **Adaptation NVIDIA automatique** : détecte la capacité de calcul CUDA, installe PyTorch CUDA 12.8 pour les architectures Blackwell SM 12.x, CUDA 12.4 pour les cartes NVIDIA compatibles plus anciennes, et affiche un diagnostic avant tout fallback CPU.
- **Profils 6 Go / 8 Go VRAM** : streaming asynchrone CUDA (`use_stream`), offload par couches sur Qwen3-VL, plafonnement VRAM anti-spillover WDDM et recadrage intelligent (*smart crop* mono et multi-zones). Les performances réelles dépendent du pilote, de la carte et du modèle chargé.
- **Assistant Prompt intégré** : extraction automatique de la description de la zone masquée par vision IA (Qwen3-VL), modifiable et soumissible depuis une popup.
- **Interface complète** : gestion multi-versions (Originale, v1, v2…), comparateur Avant / Après entre versions, export **PNG / JPG / WEBP**, pinceau/gomme avec aperçu de taille, réglage de la teinte du masque, zoom avec déplacement au clic-molette, Annuler/Rétablir (`Ctrl+Z` / `Ctrl+Y`) et indicateur de calcul GPU non bloquant avec arrêt immédiat du rendu.
- **Historique mémoire borné** : les versions utilisent des `Blob` et des URL révoquées, avec limites de nombre et de poids.
- **Interface bilingue et accessible** : français/anglais, navigation clavier, dialogues accessibles et outils de masque étendus.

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
tuile HR reçoit le contexte net de l'original autour de la zone retouchée et
transfère ses détails haute fréquence par séparation fréquentielle (basses
fréquences ancrées à la passe initiale), afin de ne pas redessiner le sujet tout
en restituant des détails aussi fins que l'image originale. En cas de
mémoire GPU insuffisante pour toutes les tailles de tuile, le repli conserve la
passe globale sans relancer la retouche. Le mode est sélectionnable dans **Réglages & VRAM > Mode
d'édition grande image** ou activable automatiquement au seuil de 16 MP.

Valeurs avancées par défaut :

- passe globale : 1024 px max sur le plus grand côté, alignée sur 16 px et
  plafonnée par le profil modèle ;
- différence : seuil 24, dilatation 16 px, lissage 20 px ;
- sélection HR : au moins 1 % de couverture par tuile ;
- tuiles HR : taille automatique selon la VRAM, chevauchement 96 px.

Les changements qui affectent le placement exigent **Appliquer & recharger le
modèle**. Les budgets, profils, phases, blocs DiT et décisions mémoire sont
exposés dans le panneau de télémétrie et dans `/api/status`.

## Installation et lancement
1. Téléchargez ou clonez ce dépôt.
2. Double-cliquez sur **`Lancer_Lampyre.bat`**. Si Windows demande une autorisation pour installer Microsoft Visual C++ Redistributable, acceptez-la.
3. Au premier démarrage, l'environnement Python/CUDA s'installe automatiquement puis votre navigateur s'ouvre : collez votre jeton Hugging Face pour télécharger le modèle localement (une seule fois).

## Mise à jour automatique
- Lampyre vérifie les nouvelles GitHub Releases au démarrage.
- La mise à jour est disponible dans **Réglages & VRAM > Mise à jour Lampyre**.
- Le programme télécharge `lampyre.zip` avec Python et installe les nouveaux fichiers sans Git.
- Vos données locales (`data\`), votre environnement Python portable (`runtime\`) et votre jeton Hugging Face sont conservés.
- Après installation, utilisez **Redémarrer Lampyre** pour appliquer la mise à jour.
- Les Releases et le repli `lampyre.zip` de la branche sont vérifiés par SHA-256 ; l'installation est transactionnelle avec sauvegarde, migration d'inventaire et retour arrière.
- L'ancien lanceur reste protégé pendant une mise à jour. Les changements de `requirements.txt` ou des contraintes déclenchent leur réinstallation.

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
