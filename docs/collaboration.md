# Collaboration à distance

Lampyre permet à une personne disposant d'un PC NVIDIA suffisamment puissant de le partager avec un ou plusieurs utilisateurs autorisés.

## Rôle du fournisseur GPU

La personne qui fournit la machine :

- utilise Windows 10 ou 11 ;
- possède une carte NVIDIA avec au moins 6 Go de VRAM ;
- installe Docker Desktop avec le backend WSL 2 ;
- lance `Docker.bat` dans une copie complète de Lampyre ;
- crée ou fournit un nom d'utilisateur et un mot de passe Caddy ;
- transmet l'URL publique temporaire et les identifiants aux utilisateurs autorisés.

`Docker.bat` construit ou réutilise le conteneur, donne accès au GPU avec `--gpus all`, démarre Caddy avec HTTP Basic et publie Caddy via un Cloudflare Quick Tunnel.

## Rôle de l'utilisateur distant

L'utilisateur distant ouvre l'URL dans son navigateur et se connecte avec les identifiants reçus. Il utilise ensuite l'interface Lampyre normalement :

- envoi d'image et de masque ;
- retouches et agrandissement ;
- suivi de la position dans la file ;
- téléchargement ou enregistrement des résultats.

L'inférence est exécutée sur le GPU du collaborateur, et non par un service externe d'IA.

## Vie des données

Lampyre ne stocke pas automatiquement les images traitées. Elles restent dans la mémoire du navigateur pendant la session et dans la mémoire du serveur uniquement pendant le traitement. Les résultats à conserver doivent être téléchargés ou enregistrés explicitement.

Les fichiers persistants sur la machine du fournisseur sont :

- les modèles téléchargés ;
- la configuration ;
- le token Hugging Face du fournisseur ;
- les journaux techniques ;
- les identifiants locaux nécessaires au lancement.

## Concurrence

Plusieurs utilisateurs peuvent disposer de sessions distinctes, mais les traitements GPU sont exécutés un par un. Une file signale la position d'attente. Une session ne peut pas consulter ni annuler le travail d'une autre.

## Sécurité et confiance

L'URL est publique mais protégée par HTTP Basic. Les identifiants et l'URL ne doivent être transmis qu'à des personnes autorisées. Pour une exposition plus durable, ajoutez Cloudflare Access ou une autre politique d'accès.

L'utilisateur distant doit faire confiance à l'administrateur du PC, qui contrôle le conteneur, les journaux, le réseau et les versions exécutées. La collaboration partage la puissance de calcul, pas une garantie absolue d'infrastructure indépendante.
