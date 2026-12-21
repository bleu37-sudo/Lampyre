# Dépannage

## Le GPU n'est pas détecté

1. vérifier que la carte est NVIDIA et compatible CUDA ;
2. mettre à jour le pilote NVIDIA ;
3. redémarrer Windows ;
4. ouvrir une invite de commandes et lancer `nvidia-smi` ;
5. relancer `Lancer_Lampyre.bat`.

Sans CUDA, le frontend et le serveur peuvent être diagnostiqués, mais les modèles FIBO ne sont pas exploitables dans le parcours Windows normal.

## L'installation échoue

Consultez :

- `data\installation.log` ;
- le message de l'étape 1 à 5 du lanceur ;
- l'espace disque ;
- les autorisations du dossier ;
- l'installation de Visual C++ Redistributable.

Pour forcer uniquement la préparation de l'environnement :

```bat
Lancer_Lampyre.bat --setup-only
```

## Le navigateur ne s'ouvre pas

Utilisez l'URL affichée dans la console. En mode normal, elle est `http://127.0.0.1:38888` ou un port 38201–38400 si 38888 est occupé.

## Le modèle reste en chargement

Les retouches peuvent répondre 503 tant que FIBO n'est pas prêt. Vérifiez :

- `data\lampyre.log` ;
- le jeton HF ;
- l'acceptation des conditions du modèle ;
- l'espace disque et le réseau ;
- la complétude de `data\models\Fibo-2.0-edit-turbo`.

## CUDA out of memory

Essayez dans cet ordre :

1. fermer les autres applications GPU ;
2. choisir le profil correspondant à la VRAM réelle ;
3. utiliser FP8/NF4 plutôt que natif si pris en charge ;
4. activer le streaming par blocs ;
5. réduire la taille de travail ou de tuile ;
6. libérer la VRAM depuis les réglages ;
7. recharger le modèle après une modification de placement.

Le bloc `[OOM]` indique la mémoire libre, allouée, réservée, le format des poids, le placement et la cause probable. Lampyre peut faire une tentative de récupération automatique.

## Job abandonné ou bloqué

La file ne lance qu'un travail GPU à la fois. Un job visible derrière un autre indique une position d'attente. Une session inactive est détectée après 120 secondes par défaut.

## Cloudflare ou service web

Vérifiez que le tunnel externe pointe bien vers `127.0.0.1:38888`. Contrôlez le journal du service tunnel. L'absence de Caddy dans `Service_web.bat` implique que Cloudflare Access ou une autre barrière externe est nécessaire.

## Docker

```bat
docker.exe inspect lampyre
docker.exe logs -f lampyre
```

Points fréquents :

- GPU non exposé à Docker Desktop ;
- backend WSL 2 non actif ;
- pilote NVIDIA Windows insuffisant ;
- identifiants `lampyre.conf` invalides ;
- image non reconstruite après changement des contraintes ;
- tunnel Quick Tunnel indisponible temporairement.

## Différences de couleur ou de texture

Vérifiez que `color_fidelity` est actif. Une opération volontaire sur la couleur, la lumière, le contraste ou la balance des blancs le désactive intentionnellement.

En mode VHR, les zones floues peuvent recevoir un agrandissement fidèle plutôt qu'une génération ; une opération visant à « lisser » désactive volontairement la restitution de micro-détail.

## Où collecter les informations

- application et exceptions : `data\lampyre.log` ;
- installation : `data\installation.log` ;
- tunnel Docker : `data\tunnel.log` ;
- conteneur : `docker.exe logs -f lampyre` ;
- validation modèle : `data\tests\check_models_<date>\`.

