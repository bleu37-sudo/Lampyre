# API HTTP

## Vue générale

Le serveur expose le frontend et l'API sur le même port. Le frontend ajoute automatiquement le jeton de session et, pour les opérations longues, `X-Lampyre-Async: 1`.

Les erreurs sont des objets de forme `{"detail": "..."}`. Les corps d'image peuvent être envoyés en base64 JSON ou en multipart. Le multipart est le format recommandé.

## Ressources

- `GET /`
- `GET /logo.png`
- `GET /styles.css`
- `GET /lampyre_fin_traitement.wav`
- `GET /{script_name}` pour une liste fixe de scripts autorisés.

## État

### `GET /api/status`

Crée une session pour le navigateur et expose :

- état du moteur ;
- modèle et matériel ;
- capacités frontend ;
- réglages normalisés ;
- état d'authentification ;
- télémétrie mémoire et modèle ;
- état de mise à jour ;
- rôles et files.

### Progression

- `GET /api/edit/progress?progress_id=...&after=...`
- `POST /api/edit/mask-approval`

La progression est attachée à une session. Le client peut recevoir la liste des événements, puis approuver une proposition de masque VHR.

## Jobs

- `GET /api/jobs/{job_id}`
- `POST /api/jobs/{job_id}/cancel`

Les états sont `queued`, `running`, `done`, `failed` et `cancelled`. Un job appartient à la session qui l'a créé.

## Retouche

### JSON

`POST /api/edit`

```json
{
  "image_b64": "...",
  "mask_b64": "...",
  "prompt": "replace the object with a vase",
  "steps": 4,
  "seed": null,
  "reference_count": 1,
  "settings": {},
  "resolution_policy": "auto",
  "progress_id": "uuid"
}
```

### Multipart

`POST /api/edit-multipart`

Champs principaux : `image`, `mask`, `prompt`, `steps`, `seed`, `reference_count`, `settings_json`, `resolution_policy`, `progress_id`.

### Estimation

- `POST /api/edit/estimate-resolution`
- `POST /api/edit/estimate-resolution-metadata`
- `POST /api/edit/estimate-resolution-multipart`

Ces routes déterminent si l'image doit être redimensionnée, conservée en natif ou traitée en tuiles.

`POST /api/edit/cancel` annule les signaux de retouche attachés à la progression.

## Agrandissement

- `POST /api/upscale`
- `POST /api/upscale-multipart`

Les facteurs acceptés sont 2 et 4.

## Assistant

- `POST /api/describe-region`
- `POST /api/describe-region-multipart`
- `POST /api/enhance-prompt`
- `POST /api/enhance-prompt-multipart`

Le mode et la langue peuvent être transmis. `describe-region` accepte un masque vide.

## Administration

- `POST /api/admin/login` avec `{"code": "..."}`
- `POST /api/settings`
- `POST /api/flush-vram`
- `POST /api/open-hf-browser`
- `POST /api/auth`
- `GET /api/update/check`
- `POST /api/update/install`
- `POST /api/update/restart`

Les changements de placement mémoire demandent généralement `reload_model: true`.

## Codes importants

| Code | Sens |
|---|---|
| 200 | Résultat immédiat |
| 202 | Job asynchrone créé |
| 400 | Paramètre ou image invalide |
| 403 | Session, origine ou rôle non autorisé |
| 404 | Job ou ressource introuvable |
| 413 | Requête trop volumineuse |
| 422 | Décision de résolution requise ou données invalides |
| 429 | Session ou file saturée |
| 503 | Modèle indisponible ou toujours en chargement |

