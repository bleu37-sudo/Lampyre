# Changelog

Toutes les modifications notables sont recensées ici. Le format suit les
principes de [Keep a Changelog](https://keepachangelog.com/) et le versionnage
sémantique.

## [Unreleased]

### Sécurité

- Mise à jour locale protégée par contrôle d'hôte/origine et jeton de session.
- Limites de taille pour les requêtes JSON et les images décodées.
- Écriture atomique du fichier de configuration.

### Corrigé

- Dépendances réinstallées lorsque les exigences ou contraintes changent.
- Mise à jour sans écrasement du lanceur actif, avec validation SHA-256 et
  retour arrière transactionnel.
- Détection d'authentification Hugging Face plus précise.
- Codes HTTP 409/400/503 conservés et rechangements de modèle sérialisés.
- Validation bornée des réglages, conservation de la transparence RGBA et
  restauration des couches après une erreur d'offload.
- Chargement d'images, undo/redo et affichage des résultats asynchrones
  sérialisés côté navigateur.
- Calcul de résolution partagé entre estimation et traitement.

### Technique

- Configuration, matériel, offload, cropping, tuilage et assistant séparés du
  moteur principal.
- Interface découpée en CSS et modules JavaScript.
- Contraintes de dépendances reproductibles, tests serveur/updater/frontend et
  CI Windows.
- Rotation des logs et suivi des constantes/métriques de mémoire.
