# Pipelines image, modèles et mémoire GPU

## Modèles

| Usage | Modèle |
|---|---|
| Retouche | `briaai/Fibo-2.0-edit-turbo` |
| Super-résolution | `kandinskylab/Kandinsky-ImageSR-2.0` |
| Description/amélioration | Qwen3-VL, Molmo2-4B ou Molmo2-8B |

Le poids FIBO officiel est le mode par défaut. Trois variantes sont gérées : `official`, `hybrid_nf4` et `full_nf4`. Les variantes NF4 diminuent l'espace disque et le coût mémoire, mais reposent sur une quantification communautaire contrôlée par le projet.

| Variante | Occupation indicative | Cartes visées | Contenu |
|---|---:|---|---|
| Officielle BF16 | ~25,5 Go | toutes | dépôt Bria complet |
| Hybride NF4 | ~13,4 Go | 8, 12, 16 Go | transformer NF4 + composants officiels |
| NF4 complète | ~7,4 Go | 12, 16 Go | transformer et text encoder en NF4 |

Les composants officiels exigent l'acceptation des conditions Bria. Les variantes NF4 réutilisent les fichiers officiels par liens durs lorsqu'ils sont déjà présents. Elles retombent sur la variante officielle sur les profils 6 Go, ≥ 24 Go ou quand `bitsandbytes` n'est pas disponible.

Le cache NF4 local est conservé sous `data\models\Fibo-2.0-edit-turbo-nf4-cache`. Il évite de requantifier le transformer à chaque lancement.

## Choix CUDA

Les lanceurs inspectent la capacité de calcul ou le nom du GPU :

- CUDA 12.8 avec PyTorch 2.7.1/torchvision 0.22.1 pour les architectures Blackwell/RTX 50 ;
- CUDA 12.4 avec PyTorch 2.6.0/torchvision 0.21.0 pour les autres GPU NVIDIA pris en charge.

Le backend dispose aussi de profils et d'optimisations propres aux anciennes GTX, notamment le fallback de calcul pour certaines quantifications.

## Profils mémoire

Le profil `vram_profile` peut être `auto`, `6gb`, `8gb`, `12gb`, `16gb`, `24gb` ou `high`.

| Profil automatique | Format généralement choisi | Placement |
|---|---|---|
| ≤ 6,6 Go | FP8 stockage | streaming par blocs |
| ≤ 9,2 Go | NF4 | résident |
| ≤ 12,8 Go | NF4 | résident |
| ≤ 20,5 Go | NF4, ou FP8 stockage sans `bitsandbytes` | résident |
| ≤ 28 Go | BF16 natif | résident, text encoder en streaming possible |
| > 28 Go | BF16 natif | pipeline natif en VRAM |

Ces choix sont des politiques de code, pas une garantie de performance ou de compatibilité matérielle.

Le format de poids `transformer_weight_format` peut être :

- `native` ;
- `fp8_storage` ;
- `int8_wo` ;
- `nf4` ;
- `auto`.

Le placement peut être `auto`, `stream` ou `resident`. Le pinning peut être automatique, préchargé, partiel ou désactivé.

Un changement de format ou de placement nécessite un rechargement du modèle.

## Gestion Low-VRAM

`backend/low_vram` découpe la mémoire en :

- budgets par composant ;
- registre des blocs du transformer ;
- anneau de pinning CPU ;
- streaming vers le GPU ;
- prefetch asynchrone ;
- télémétrie des phases.

Les profils techniques 0 à 5 servent de base au gestionnaire indépendant :

- profil 0 : placement direct ;
- profils 1 à 3 : offload et budgets progressifs ;
- profil 4 : cible 6 à 8 Go ;
- profil 5 : profil de secours synchrone.

## Pipeline standard

1. Validation du contenu et des dimensions.
2. Décodage de l'image et du masque.
3. Fusion des réglages globaux et de la requête.
4. Choix de la politique de résolution.
5. Recadrage autour du masque.
6. Encodage du prompt.
7. Diffusion FIBO sur la zone utile.
8. Correction de couleur éventuelle.
9. Recomposition dans l'image d'origine.
10. Export PNG avec métadonnées et télémétrie.

## Pipeline par tuiles

Le mode `tiles` génère une grille chevauchante sur les zones de masque. La taille de tuile est choisie selon la mémoire disponible et le coût estimé. Les graines, la progression et l'assemblage sont suivis tuile par tuile.

Ce mode conserve les dimensions natives, mais l'attention n'est pas globale entre tuiles distantes. De longues zones cohérentes peuvent donc nécessiter un mode global puis HR.

## Pipeline Global → Tuiles HR

Le mode `global_then_hr_tiles` fonctionne en quatre grandes étapes :

1. une passe globale à résolution réduite ;
2. calcul des différences réellement générées ;
3. sélection des tuiles HR qui couvrent ces changements ;
4. restauration locale des détails à la résolution d'origine.

Il combine :

- seuil et dilatation du masque de différence ;
- fusion par bandes pour éviter un accumulateur float32 plein cadre ;
- détection des zones nettes ou floues ;
- recalage optique et restauration de texture ;
- réutilisation déterministe dans les zones qui ne demandent pas de génération ;
- fallback vers la passe globale en cas de mémoire insuffisante.

Les pixels hors sélection restent ancrés dans l'image source. La demande de retirer un objet ne doit pas faire réapparaître l'objet d'origine.

## Fidélité colorimétrique

`color_fidelity` corrige la dérive de balance mesurée sur les pixels qui devaient rester proches de l'original. La correction est globale afin d'éviter une marche de couleur au bord du masque. Elle est désactivée lorsqu'une opération modifie volontairement couleur, lumière ou balance des blancs.

Les scripts de validation image calculent notamment :

- modification dans la zone ;
- préservation hors zone ;
- SSIM entre configurations ;
- ΔE00 dans les zones non redessinées.

## Surveiller les performances

L'API et le panneau de réglages exposent le modèle, dtype, format de poids, placement, profil, quantité de VRAM, phases, tuiles et statistiques HQ/VHR.

En cas d'OOM, le backend ajoute une cause probable et peut relever une fois le plafond allocateur puis recommencer le rendu.

Important : l'option NVIDIA « Prefer No Sysmem Fallback » pour `runtime\python.exe` peut éviter un débordement silencieux dans la mémoire système, très lent.

