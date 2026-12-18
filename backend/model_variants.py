"""Variantes de poids FIBO sur disque et cache NF4 local du transformer.

- ``official``   : dépôt Bria complet en BF16 (comportement historique).
- ``hybrid_nf4`` : transformer NF4 pré-quantifié (dépôt communautaire, révision figée)
                   + text encoder, VAE, processor, scheduler et polices officiels.
- ``full_nf4``   : idem avec le text encoder Qwen3-VL en NF4 (cartes 12 Go uniquement).

Les fichiers officiels déjà présents localement sont réutilisés par lien dur (sinon
copiés) pour ne pas les retélécharger ni doubler l'espace disque.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger("LampyreModelVariants")

OFFICIAL_REPO = "briaai/Fibo-2.0-edit-turbo"
COMMUNITY_NF4_REPO = "userisnotavailable/Fibo-2.0-edit-turbo-6GB-VRAM"
COMMUNITY_NF4_REVISION = "84cda8e64f5b190f10d22f4f7be663cd43074eb1"

VARIANT_DIRNAMES = {
    "official": "Fibo-2.0-edit-turbo",
    "hybrid_nf4": "Fibo-2.0-edit-turbo-hybrid-nf4",
    "full_nf4": "Fibo-2.0-edit-turbo-full-nf4",
}
NF4_CACHE_DIRNAME = "Fibo-2.0-edit-turbo-nf4-cache"
NF4_CACHE_MANIFEST = "lampyre_nf4.json"
NF4_CACHE_FORMAT = 1
FULL_NF4_MIN_VRAM_MB = 11500.0
VARIANT_PROFILES = {"hybrid_nf4": ("8gb", "12gb", "16gb"), "full_nf4": ("12gb", "16gb")}

OFFICIAL_SHARED_FILES = (
    "model_index.json",
    "processor/chat_template.jinja",
    "processor/processor_config.json",
    "processor/tokenizer.json",
    "processor/tokenizer_config.json",
    "scheduler/scheduler_config.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "fonts/Aileron-Regular.otf",
    "fonts/DejaVuSans.ttf",
    "fonts/LICENSE-Aileron.txt",
    "fonts/LICENSE-DejaVu.txt",
    "fonts/README.md",
)
OFFICIAL_TEXT_ENCODER_FILES = (
    "text_encoder/config.json",
    "text_encoder/generation_config.json",
    "text_encoder/model.safetensors",
)
# Tailles exactes à la révision COMMUNITY_NF4_REVISION (vérification d'intégrité).
COMMUNITY_TRANSFORMER_FILES = {
    "nf4/transformer/config.json": 1173,
    "nf4/transformer/diffusion_pytorch_model.safetensors": 4198296547,
}
COMMUNITY_TEXT_ENCODER_FILES = {
    "nf4/text_encoder/config.json": 2155,
    "nf4/text_encoder/generation_config.json": 242,
    "nf4/text_encoder/model.safetensors": 2874045882,
}


@dataclass(frozen=True)
class VariantFile:
    source: str  # "official" ou "community"
    repo_path: str
    dest_path: str
    expected_size: int | None


def variant_dir(models_root: str, variant: str) -> str:
    return os.path.join(models_root, VARIANT_DIRNAMES.get(variant, VARIANT_DIRNAMES["official"]))


def nf4_cache_dir(models_root: str) -> str:
    return os.path.join(models_root, NF4_CACHE_DIRNAME)


def _strip_nf4_prefix(path: str) -> str:
    return path[len("nf4/"):] if path.startswith("nf4/") else path


def variant_file_plan(variant: str) -> list[VariantFile]:
    if variant not in ("hybrid_nf4", "full_nf4"):
        return []
    plan = [VariantFile("official", path, path, None) for path in OFFICIAL_SHARED_FILES]
    if variant == "hybrid_nf4":
        plan += [
            VariantFile("official", path, path, None) for path in OFFICIAL_TEXT_ENCODER_FILES
        ]
    else:
        plan += [
            VariantFile("community", path, _strip_nf4_prefix(path), size)
            for path, size in COMMUNITY_TEXT_ENCODER_FILES.items()
        ]
    plan += [
        VariantFile("community", path, _strip_nf4_prefix(path), size)
        for path, size in COMMUNITY_TRANSFORMER_FILES.items()
    ]
    return plan


def variant_download_bytes(variant: str) -> int:
    """Taille approximative de la variante sur disque (pour l'affichage)."""
    approximate = {
        "official": 25_485_587_073,
        "hybrid_nf4": 13_430_000_000,
        "full_nf4": 7_430_000_000,
    }
    return approximate.get(variant, approximate["official"])


def _file_ok(path: str, expected_size: int | None) -> bool:
    if not os.path.isfile(path):
        return False
    size = os.path.getsize(path)
    if expected_size is not None:
        return size == expected_size
    return size > 0


def is_variant_complete(directory: str, variant: str) -> bool:
    plan = variant_file_plan(variant)
    if not plan or not os.path.isdir(directory):
        return False
    return all(
        _file_ok(os.path.join(directory, item.dest_path), item.expected_size)
        for item in plan
    )


def missing_variant_files(directory: str, variant: str) -> list[VariantFile]:
    return [
        item
        for item in variant_file_plan(variant)
        if not _file_ok(os.path.join(directory, item.dest_path), item.expected_size)
    ]


def link_or_copy(source: str, destination: str) -> str:
    """Lien dur si possible (même volume NTFS), copie sinon. Écriture atomique."""
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    partial = destination + ".part"
    if os.path.exists(partial):
        os.remove(partial)
    method = "lien"
    try:
        os.link(os.path.realpath(source), partial)
    except OSError:
        method = "copie"
        shutil.copyfile(source, partial)
    os.replace(partial, destination)
    return method


def resolve_effective_variant(
    requested: str,
    *,
    profile: str,
    total_vram_mb: float,
    bnb_available: bool,
    small_vram_active: bool,
) -> tuple[str, str | None]:
    """Variante réellement utilisable et raison du repli éventuel."""
    value = str(requested or "official").strip().lower()
    if value not in VARIANT_DIRNAMES or value == "official":
        return "official", None
    if not bnb_available:
        return "official", "bitsandbytes est indisponible"
    if not small_vram_active:
        return "official", "les optimisations petites cartes sont inactives pour ce GPU"
    if profile not in VARIANT_PROFILES["hybrid_nf4"]:
        return "official", f"variante NF4 non validée pour le profil {profile}"
    if value == "full_nf4" and (
        profile not in VARIANT_PROFILES["full_nf4"]
        or float(total_vram_mb) < FULL_NF4_MIN_VRAM_MB
    ):
        return "hybrid_nf4", (
            "le text encoder NF4 résident demande un profil 12 ou 16 Go "
            f"(≥ {FULL_NF4_MIN_VRAM_MB:.0f} Mo)"
        )
    return value, None


def materialize_variant(
    variant: str,
    destination: str,
    *,
    official_dir: str,
    token: str | None,
    notify: Callable[[str], None],
    downloader: Callable[..., str] | None = None,
) -> dict[str, int]:
    """Assemble la variante dans ``destination`` ; renvoie le décompte lien/copie/téléchargement."""
    if downloader is None:
        from huggingface_hub import hf_hub_download

        downloader = hf_hub_download
    counts = {"lien": 0, "copie": 0, "téléchargé": 0, "présent": 0}
    previous_xet = os.environ.get("HF_HUB_DISABLE_XET")
    # hf_xet peut se bloquer sur les gros safetensors sous Windows (cf. agrandisseur).
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    try:
        for item in variant_file_plan(variant):
            target = os.path.join(destination, item.dest_path)
            if _file_ok(target, item.expected_size):
                counts["présent"] += 1
                continue
            source_path = None
            if item.source == "official":
                local = os.path.join(official_dir, item.repo_path)
                if _file_ok(local, None):
                    source_path = local
            if source_path is None:
                kwargs: dict[str, Any] = {"filename": item.repo_path}
                if item.source == "official":
                    kwargs["repo_id"] = OFFICIAL_REPO
                    if token:
                        kwargs["token"] = token
                else:
                    kwargs["repo_id"] = COMMUNITY_NF4_REPO
                    kwargs["revision"] = COMMUNITY_NF4_REVISION
                notify(f"[VARIANTE] Téléchargement de {kwargs['repo_id']}/{item.repo_path}...")
                source_path = downloader(**kwargs)
                counts["téléchargé"] += 1
            if item.expected_size is not None and os.path.getsize(source_path) != item.expected_size:
                raise RuntimeError(
                    f"Fichier {item.repo_path} inattendu ({os.path.getsize(source_path)} octets, "
                    f"{item.expected_size} attendus)."
                )
            counts[link_or_copy(source_path, target)] += 1
    finally:
        if previous_xet is None:
            os.environ.pop("HF_HUB_DISABLE_XET", None)
        else:
            os.environ["HF_HUB_DISABLE_XET"] = previous_xet
    if not is_variant_complete(destination, variant):
        missing = ", ".join(item.dest_path for item in missing_variant_files(destination, variant))
        raise RuntimeError(f"Variante {variant} incomplète après assemblage : {missing}")
    return counts


def official_transformer_fingerprint(official_dir: str) -> list[list[Any]]:
    transformer_dir = os.path.join(official_dir, "transformer")
    entries: list[list[Any]] = []
    if not os.path.isdir(transformer_dir):
        return entries
    for name in sorted(os.listdir(transformer_dir)):
        path = os.path.join(transformer_dir, name)
        if os.path.isfile(path):
            stat = os.stat(path)
            entries.append([name, int(stat.st_size), int(stat.st_mtime_ns)])
    return entries


def nf4_cache_manifest(
    official_dir: str,
    *,
    bitsandbytes_version: str,
    diffusers_version: str,
) -> dict[str, Any]:
    return {
        "format": NF4_CACHE_FORMAT,
        "bitsandbytes": bitsandbytes_version,
        "diffusers": diffusers_version,
        "source": official_transformer_fingerprint(official_dir),
    }


def is_nf4_cache_valid(cache_dir: str, expected_manifest: dict[str, Any]) -> bool:
    manifest_path = os.path.join(cache_dir, NF4_CACHE_MANIFEST)
    if not os.path.isfile(manifest_path):
        return False
    try:
        with open(manifest_path, "r", encoding="utf-8") as stream:
            stored = json.load(stream)
    except (OSError, ValueError):
        return False
    if stored != expected_manifest or not expected_manifest.get("source"):
        return False
    weights = [
        name for name in os.listdir(cache_dir)
        if name.endswith(".safetensors") and os.path.getsize(os.path.join(cache_dir, name)) > 0
    ]
    return bool(weights) and os.path.isfile(os.path.join(cache_dir, "config.json"))


def write_nf4_cache(
    transformer: Any,
    cache_dir: str,
    manifest: dict[str, Any],
) -> None:
    """Sérialise le transformer NF4 dans un dossier temporaire puis le met en place."""
    staging = cache_dir + ".tmp"
    if os.path.isdir(staging):
        shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging, exist_ok=True)
    try:
        transformer.save_pretrained(staging, safe_serialization=True)
        with open(os.path.join(staging, NF4_CACHE_MANIFEST), "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2)
        if os.path.isdir(cache_dir):
            shutil.rmtree(cache_dir)
        os.replace(staging, cache_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "inconnue"
