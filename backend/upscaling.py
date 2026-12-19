"""Kandinsky ImageSR 2.0 super-resolution pipeline and VRAM-optimized runner."""

from __future__ import annotations

import gc
import inspect
import io
import json
import logging
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, ClassVar

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL, DiffusionPipeline
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.transformers.transformer_kandinsky import (
    Kandinsky5Attention,
    Kandinsky5FeedForward,
    Kandinsky5Modulation,
    Kandinsky5OutLayer,
    Kandinsky5RoPE3D,
    Kandinsky5VisualEmbeddings,
    fractal_flatten,
    fractal_unflatten,
)
from diffusers.utils import BaseOutput
from huggingface_hub import constants as hf_constants
from huggingface_hub import snapshot_download
from PIL import Image, ImageCms, ImageOps

from backend import hardware
from backend.config import DATA_DIR, DEFAULT_SETTINGS, load_config, normalize_settings
from backend.low_vram.manager import LowVRAMManager

try:
    from diffusers.hooks import apply_group_offloading
except Exception:
    apply_group_offloading = None

logger = logging.getLogger("LampyreUpscaling")

SR_MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
SR_MODELS_DIR = os.path.join(DATA_DIR, "models", "Kandinsky-ImageSR-2.0")
ALLOWED_SCALE_FACTORS = (2, 4)
MAX_UPSCALE_OUTPUT_PIXELS = int(
    os.environ.get("LAMPYRE_MAX_UPSCALE_PIXELS", 67_108_864)
)

DEFAULT_TIMESTEPS = {1: 0.05, 2: 0.15, 4: 0.244}


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def pad_to_min_tile(image: torch.Tensor, tile: int) -> tuple[torch.Tensor, int, int]:
    _, _, height, width = image.shape
    pad_h = max(0, tile - height)
    pad_w = max(0, tile - width)
    if pad_h == 0 and pad_w == 0:
        return image, height, width
    return F.pad(image, (0, pad_w, 0, pad_h), mode="replicate"), height, width


def boundary_aware_window(
    height: int,
    width: int,
    *,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    device: torch.device,
) -> torch.Tensor:
    wy = 0.5 - 0.5 * torch.cos(
        2 * math.pi * torch.arange(height, device=device) / height
    )
    wx = 0.5 - 0.5 * torch.cos(
        2 * math.pi * torch.arange(width, device=device) / width
    )
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2 :] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2 :] = 1.0
    return wy[:, None] * wx[None, :]


def _to_srgb_rgb(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    profile_bytes = image.info.get("icc_profile")
    if not profile_bytes:
        return image.convert("RGB")
    image.load()
    try:
        source = ImageCms.getOpenProfile(io.BytesIO(profile_bytes))
        desc = ImageCms.getProfileDescription(source).strip().lower()
        if desc.startswith("srgb"):
            return image.convert("RGB")
        src = image.convert("RGB") if image.mode not in ("RGB", "CMYK", "L", "LA") else image
        if src.mode in ("L", "LA"):
            src = src.convert("L")
        rgb = ImageCms.profileToProfile(
            src,
            source,
            ImageCms.createProfile("sRGB"),
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            outputMode="RGB",
        )
        rgb.info.pop("icc_profile", None)
        return rgb
    except Exception:
        return image.convert("RGB")


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    rgb = _to_srgb_rgb(image)
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).clamp(0.0, 1.0)


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    array = (
        tensor.squeeze(0)
        .mul(255.0)
        .clamp(0.0, 255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return Image.fromarray(array, mode="RGB")


class KandinskyImageSRBakedBlock(nn.Module):
    """Kandinsky 5 visual block with zero-text cross-attention replaced by a table."""

    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        ff_dim: int,
        head_dim: int,
        num_timesteps: int,
        baked_visual_modulation: bool = False,
    ) -> None:
        super().__init__()
        self.visual_modulation = (
            None
            if baked_visual_modulation
            else Kandinsky5Modulation(time_dim, model_dim, 9)
        )
        table = (
            torch.zeros(num_timesteps, 6 * model_dim, dtype=torch.bfloat16)
            if baked_visual_modulation
            else None
        )
        self.register_buffer("visual_modulation_table", table)
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = Kandinsky5Attention(model_dim, head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = Kandinsky5FeedForward(model_dim, ff_dim)
        self.register_buffer(
            "xattn_bias_table",
            torch.zeros(num_timesteps, model_dim, dtype=torch.float32),
        )

    def forward(
        self,
        visual_embed: torch.Tensor,
        time_embed: torch.Tensor,
        rope: torch.Tensor,
        sparse_params: dict[str, Any] | None,
        timestep_indices: torch.Tensor,
    ) -> torch.Tensor:
        if self.visual_modulation_table is None:
            self_attn_params, _, ff_params = (
                self.visual_modulation(time_embed).unsqueeze(1).chunk(3, dim=-1)
            )
        else:
            modulation = self.visual_modulation_table.index_select(
                0, timestep_indices
            ).unsqueeze(1)
            self_attn_params, ff_params = modulation.chunk(2, dim=-1)

        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        visual_out = (
            self.self_attention_norm(visual_embed.float()) * (scale.float() + 1.0)
            + shift.float()
        ).type_as(visual_embed)
        visual_out = self.self_attention(
            visual_out, rotary_emb=rope, sparse_params=sparse_params
        )
        visual_embed = (
            visual_embed.float() + gate.float() * visual_out.float()
        ).type_as(visual_embed)

        baked_bias = self.xattn_bias_table.index_select(
            0, timestep_indices
        ).unsqueeze(1)
        visual_embed = (visual_embed.float() + baked_bias).type_as(visual_embed)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        visual_out = (
            self.feed_forward_norm(visual_embed.float()) * (scale.float() + 1.0)
            + shift.float()
        ).type_as(visual_embed)
        visual_out = self.feed_forward(visual_out)
        return (visual_embed.float() + gate.float() * visual_out.float()).type_as(
            visual_embed
        )


class KandinskyImageSRBakedTransformer3DModel(ModelMixin, ConfigMixin):
    """Kandinsky 5 ImageSR DiT with zero-text conditioning baked for fixed timesteps."""

    _supports_gradient_checkpointing = False
    _repeated_blocks: ClassVar[tuple[str, ...]] = ("KandinskyImageSRBakedBlock",)
    _keep_in_fp32_modules: ClassVar[list[str]] = [
        "modulation",
        "visual_modulation",
        "time_embed_table",
        "xattn_bias_table",
    ]

    @register_to_config
    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        time_dim: int = 512,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        model_dim: int = 2560,
        ff_dim: int = 10240,
        num_visual_blocks: int = 50,
        axes_dims: tuple[int, int, int] = (16, 24, 24),
        visual_cond: bool = False,
        attention_type: str = "regular",
        baked_timesteps: tuple[float, ...] | list[float] = (0.15, 0.244),
        baked_latent_size: int = 128,
        baked_visual_modulation: bool = False,
    ) -> None:
        super().__init__()
        if not baked_timesteps:
            raise ValueError("baked_timesteps must not be empty")
        if attention_type != "regular":
            raise ValueError(
                "the baked ImageSR transformer currently supports regular attention only"
            )

        head_dim = sum(axes_dims)
        visual_embed_dim = 2 * in_visual_dim + 1 if visual_cond else in_visual_dim
        self.in_visual_dim = in_visual_dim
        self.model_dim = model_dim
        self.patch_size = patch_size
        self.visual_cond = visual_cond
        self.attention_type = attention_type
        self.baked_timesteps = tuple(float(value) for value in baked_timesteps)
        self.baked_latent_size = int(baked_latent_size)

        self.visual_embeddings = Kandinsky5VisualEmbeddings(
            visual_embed_dim, model_dim, patch_size
        )
        self.visual_rope_embeddings = Kandinsky5RoPE3D(axes_dims)
        self.visual_transformer_blocks = nn.ModuleList(
            [
                KandinskyImageSRBakedBlock(
                    model_dim,
                    time_dim,
                    ff_dim,
                    head_dim,
                    len(self.baked_timesteps),
                    baked_visual_modulation,
                )
                for _ in range(num_visual_blocks)
            ]
        )
        self.out_layer = Kandinsky5OutLayer(
            model_dim, time_dim, out_visual_dim, patch_size
        )
        self.register_buffer(
            "time_embed_table",
            torch.zeros(len(self.baked_timesteps), time_dim, dtype=torch.float32),
        )

    def _timestep_indices(self, timestep: torch.Tensor) -> torch.Tensor:
        requested = timestep.float() / 1000.0
        available = torch.tensor(
            self.baked_timesteps, device=timestep.device, dtype=torch.float32
        )
        distance, indices = (requested[:, None] - available[None]).abs().min(dim=1)
        if bool((distance > 1e-6).any()):
            bad = requested[distance > 1e-6].detach().cpu().tolist()
            raise ValueError(
                f"timesteps {bad} are not baked; available values: {list(self.baked_timesteps)}"
            )
        return indices

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        timestep: torch.Tensor,
        pooled_projections: torch.Tensor | None,
        visual_rope_pos: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        text_rope_pos: torch.Tensor | None,
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
        sparse_params: dict[str, Any] | None = None,
        return_dict: bool = True,
        baked_timestep_indices: torch.Tensor | None = None,
    ) -> Transformer2DModelOutput | torch.Tensor:
        del encoder_hidden_states, pooled_projections, text_rope_pos
        if hidden_states.shape[2:4] != (self.baked_latent_size, self.baked_latent_size):
            raise ValueError(
                f"baked transformer expects {self.baked_latent_size}x{self.baked_latent_size} latents, "
                f"got {tuple(hidden_states.shape[2:4])}"
            )
        if self.config.baked_visual_modulation:
            device_type = hidden_states.device.type
            if (
                device_type not in ("cpu", "cuda", "mps")
                or hidden_states.dtype not in (torch.bfloat16, torch.float16)
                or not torch.is_autocast_enabled(device_type)
                or torch.get_autocast_dtype(device_type) != hidden_states.dtype
            ):
                raise ValueError(
                    "The baked modulation bundle requires matching BF16 or FP16 autocast on CPU, CUDA, or MPS"
                )
            if hidden_states.shape[0] != 1:
                raise ValueError(
                    "The baked modulation bundle requires one tile per transformer call"
                )
        timestep_indices = (
            self._timestep_indices(timestep)
            if baked_timestep_indices is None
            else baked_timestep_indices
        )
        time_embed = self.time_embed_table.index_select(0, timestep_indices)
        visual_embed = self.visual_embeddings(hidden_states)
        visual_shape = visual_embed.shape[:-1]
        visual_rope = self.visual_rope_embeddings(
            visual_shape, visual_rope_pos, scale_factor
        )
        to_fractal = sparse_params["to_fractal"] if sparse_params is not None else False
        visual_embed, visual_rope = fractal_flatten(
            visual_embed, visual_rope, visual_shape, block_mask=to_fractal
        )

        for block in self.visual_transformer_blocks:
            visual_embed = block(
                visual_embed, time_embed, visual_rope, sparse_params, timestep_indices
            )

        visual_embed = fractal_unflatten(
            visual_embed, visual_shape, block_mask=to_fractal
        )
        output = self.out_layer(visual_embed, None, time_embed)
        if not return_dict:
            return output
        return Transformer2DModelOutput(sample=output)


@dataclass
class KandinskyImageSROutput(BaseOutput):
    images: list[Image.Image]


class KandinskyImageSRPipeline(DiffusionPipeline):
    """Prompt-free one-step tiled super-resolution pipeline for Kandinsky ImageSR 2.0."""

    model_cpu_offload_seq = "transformer->vae"
    _optional_components: ClassVar[list[str]] = []
    _exclude_from_cpu_offload: ClassVar[list[str]] = []

    def __init__(
        self,
        transformer: torch.nn.Module,
        vae: torch.nn.Module,
        upscale_factors: tuple[int, ...] | list[int] = (1, 2, 4),
        one_step_t_by_factor: dict[str, float] | None = None,
        tile_size: int = 1024,
        overlap: float = 0.25,
        text_sequence_length: int = 4,
        scale_factor: tuple[float, float, float] | list[float] = (1.0, 1.0, 1.0),
    ) -> None:
        super().__init__()
        self.register_modules(transformer=transformer, vae=vae)
        self._lampyre_execution_device: torch.device | None = None
        factors = tuple(int(value) for value in upscale_factors)
        timesteps = one_step_t_by_factor or DEFAULT_TIMESTEPS
        timestep_config = {str(key): float(value) for key, value in timesteps.items()}
        self.register_to_config(
            upscale_factors=list(factors),
            one_step_t_by_factor=timestep_config,
            tile_size=int(tile_size),
            overlap=float(overlap),
            text_sequence_length=int(text_sequence_length),
            scale_factor=list(scale_factor),
        )

    @property
    def upscale_factors(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.config.upscale_factors)

    def default_timestep(self, upscale_factor: int) -> float:
        key = str(upscale_factor)
        if key in self.config.one_step_t_by_factor:
            return float(self.config.one_step_t_by_factor[key])
        if upscale_factor in DEFAULT_TIMESTEPS:
            return float(DEFAULT_TIMESTEPS[upscale_factor])
        raise ValueError(f"Aucun timestep par défaut pour x{upscale_factor}")

    def _model_dtype(self) -> torch.dtype:
        visual_embeddings = getattr(self.transformer, "visual_embeddings", self.transformer)
        return next(visual_embeddings.parameters()).dtype

    def _vae_dtype(self) -> torch.dtype:
        return next(self.vae.parameters()).dtype

    def _resolve_device(self) -> torch.device:
        if self._lampyre_execution_device is not None:
            return self._lampyre_execution_device
        return self._execution_device

    def _autocast(self, device: torch.device, dtype: torch.dtype) -> Any:
        if device.type == "cpu" and dtype == torch.bfloat16:
            return torch.autocast(device_type="cpu", dtype=dtype)
        if device.type in ("cuda", "mps") and dtype in (torch.float16, torch.bfloat16):
            return torch.autocast(device_type=device.type, dtype=dtype)
        return nullcontext()

    def _encode(self, pixels: torch.Tensor, device: torch.device) -> torch.Tensor:
        vae_input = (pixels * 2.0 - 1.0).to(device=device, dtype=self._vae_dtype())
        encoded = self.vae.encode(vae_input)
        latent_dist = encoded.latent_dist if hasattr(encoded, "latent_dist") else encoded[0]
        latents = latent_dist.mode()
        return latents.float() * float(self.vae.config.scaling_factor)

    def _decode(self, latents: torch.Tensor) -> torch.Tensor:
        scaled = (latents / float(self.vae.config.scaling_factor)).to(
            dtype=self._vae_dtype()
        )
        with self._autocast(latents.device, self._vae_dtype()):
            decoded = self.vae.decode(scaled)
        if hasattr(decoded, "sample"):
            decoded = decoded.sample
        elif isinstance(decoded, tuple):
            decoded = decoded[0]
        return (decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5

    def _infer_tile(
        self,
        pixels: torch.Tensor,
        timestep: float,
        device: torch.device,
        timestep_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lq = self._encode(pixels, device)
        batch, _, height, width = lq.shape
        latent = lq.permute(0, 2, 3, 1).unsqueeze(1)
        use_visual_condition = bool(getattr(self.transformer.config, "visual_cond", False))
        if use_visual_condition:
            mask = torch.ones(batch, 1, height, width, 1, device=device, dtype=latent.dtype)
            hidden_states = torch.cat([latent, latent, mask], dim=-1)
        else:
            hidden_states = latent

        model_dtype = self._model_dtype()
        baked = getattr(self.transformer.config, "baked_timesteps", None) is not None
        text_length = int(self.config.text_sequence_length)
        if baked:
            text = None
            pooled = None
            text_rope_pos = None
        else:
            text_dim = int(getattr(self.transformer.config, "in_text_dim", 3584))
            pooled_dim = int(getattr(self.transformer.config, "in_text_dim2", 768))
            text = torch.zeros(batch, text_length, text_dim, device=device, dtype=model_dtype)
            pooled = torch.zeros(batch, pooled_dim, device=device, dtype=model_dtype)
            text_rope_pos = torch.arange(text_length, device=device)

        patch_t, patch_h, patch_w = tuple(int(v) for v in self.transformer.config.patch_size)
        visual_rope_pos = (
            torch.arange(1 // patch_t, device=device),
            torch.arange(height // patch_h, device=device),
            torch.arange(width // patch_w, device=device),
        )
        model_t = torch.full((batch,), timestep * 1000.0, device=device, dtype=torch.float32)
        baked_args = (
            {}
            if timestep_index is None
            else {"baked_timestep_indices": timestep_index.expand(batch)}
        )
        with self._autocast(device, model_dtype):
            prediction = self.transformer(
                hidden_states=hidden_states.to(dtype=model_dtype),
                encoder_hidden_states=text,
                timestep=model_t,
                pooled_projections=pooled,
                visual_rope_pos=visual_rope_pos,
                text_rope_pos=text_rope_pos,
                scale_factor=tuple(float(v) for v in self.config.scale_factor),
                return_dict=False,
                **baked_args,
            )
        if isinstance(prediction, tuple):
            prediction = prediction[0]
        elif hasattr(prediction, "sample"):
            prediction = prediction.sample
        prediction = prediction.squeeze(1).permute(0, 3, 1, 2).float()
        if model_dtype == torch.float16 and not bool(torch.isfinite(prediction).all()):
            raise RuntimeError(
                "Instabilité numérique FP16 détectée dans Kandinsky ImageSR."
            )
        corrected = lq - timestep * prediction
        return self._decode(corrected)

    @torch.no_grad()
    def __call__(
        self,
        image: Image.Image,
        *,
        upscale_factor: int = 2,
        one_step_t: float | None = None,
        tile_size: int | None = None,
        overlap: float | None = None,
        cancel_check: Callable[[], None] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> KandinskyImageSROutput:
        upscale_factor = int(upscale_factor)
        if upscale_factor not in self.upscale_factors:
            raise ValueError(
                f"Facteur d'agrandissement non supporté : x{upscale_factor} "
                f"(attendu : {self.upscale_factors})"
            )
        tile_size = int(tile_size or self.config.tile_size)
        overlap = float(self.config.overlap if overlap is None else overlap)
        timestep = (
            self.default_timestep(upscale_factor)
            if one_step_t is None
            else float(one_step_t)
        )

        input_tensor = image_to_tensor(image)
        lq_tile = tile_size // upscale_factor
        stride = max(1, int(lq_tile * (1.0 - overlap)))
        padded, original_h, original_w = pad_to_min_tile(input_tensor, lq_tile)
        tops = tile_positions(padded.shape[-2], lq_tile, stride)
        lefts = tile_positions(padded.shape[-1], lq_tile, stride)
        cells = [(row, col) for row in range(len(tops)) for col in range(len(lefts))]

        device = self._resolve_device()
        timestep_index = None
        if isinstance(self.transformer, KandinskyImageSRBakedTransformer3DModel):
            model_t = torch.tensor([timestep * 1000.0], dtype=torch.float32, device="cpu")
            timestep_index = self.transformer._timestep_indices(model_t).to(device)

        # Accumulate on CPU to avoid holding 4K/8K full-resolution float32 buffers in GPU VRAM.
        cpu_device = torch.device("cpu")
        output_h = padded.shape[-2] * upscale_factor
        output_w = padded.shape[-1] * upscale_factor
        accumulator = torch.zeros(1, 3, output_h, output_w, device=cpu_device)
        weights = torch.zeros(1, 1, output_h, output_w, device=cpu_device)

        total_tiles = len(cells)
        for idx, (row, col) in enumerate(cells, start=1):
            if cancel_check is not None:
                cancel_check()
            if progress_callback is not None:
                progress_callback(idx, total_tiles)
            top, left = tops[row], lefts[col]
            tile = padded[:, :, top : top + lq_tile, left : left + lq_tile]
            if upscale_factor != 1:
                tile = F.interpolate(
                    tile,
                    size=(tile_size, tile_size),
                    mode="bicubic",
                    align_corners=False,
                )
            tile = tile.clamp(0.0, 1.0)
            prediction = self._infer_tile(tile, timestep, device, timestep_index).to(
                cpu_device
            )
            window = boundary_aware_window(
                tile_size,
                tile_size,
                top=row == 0,
                bottom=row == len(tops) - 1,
                left=col == 0,
                right=col == len(lefts) - 1,
                device=cpu_device,
            )[None, None]
            top_hr = top * upscale_factor
            left_hr = left * upscale_factor
            accumulator[
                :, :, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size
            ] += prediction * window
            weights[
                :, :, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size
            ] += window

        tensor = (accumulator / weights.clamp_min(1e-6))[
            :, :, : original_h * upscale_factor, : original_w * upscale_factor
        ]
        return KandinskyImageSROutput(images=[tensor_to_pil(tensor)])


def is_sr_model_downloaded(models_dir: str = SR_MODELS_DIR) -> bool:
    if not os.path.isdir(models_dir):
        return False
    index_path = os.path.join(models_dir, "model_index.json")
    if not os.path.isfile(index_path) or os.path.getsize(index_path) == 0:
        return False
    for component in ("transformer", "vae"):
        comp_dir = os.path.join(models_dir, component)
        if not os.path.isfile(os.path.join(comp_dir, "config.json")):
            return False
        has_weights = False
        for root, _, filenames in os.walk(comp_dir):
            for fname in filenames:
                if fname.endswith((".safetensors", ".bin")):
                    fpath = os.path.join(root, fname)
                    if os.path.exists(fpath) and os.path.getsize(fpath) > 1024 * 1024:
                        has_weights = True
                        break
            if has_weights:
                break
        if not has_weights:
            return False
    return True


def download_sr_model(
    engine,
    hf_token: str = "",
    progress_callback=None,
    models_dir: str = SR_MODELS_DIR,
) -> None:
    def notify(msg: str):
        engine.emit_log(msg)
        if progress_callback:
            progress_callback(msg)

    if is_sr_model_downloaded(models_dir):
        notify(
            f"[SR CACHE OK] Modèle {SR_MODEL_ID} déjà présent dans {models_dir} "
            "— aucun téléchargement nécessaire."
        )
        return

    token = engine.resolve_token(hf_token)
    os.makedirs(models_dir, exist_ok=True)
    notify(
        f"[SR TÉLÉCHARGEMENT] Téléchargement automatique de {SR_MODEL_ID} "
        f"vers {models_dir} (~7,5 Go)..."
    )

    # hf_xet can stall during multi-GB safetensors reconstruction on Windows;
    # force standard resumable HTTPS range downloads.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    prev_disable_xet = getattr(hf_constants, "HF_HUB_DISABLE_XET", False)
    hf_constants.HF_HUB_DISABLE_XET = True

    dl_kwargs: dict[str, Any] = {
        "repo_id": SR_MODEL_ID,
        "local_dir": models_dir,
        "allow_patterns": ["model_index.json", "transformer/*", "vae/*"],
        "max_workers": 2,
    }
    if token:
        dl_kwargs["token"] = token
    try:
        if "resume_download" in inspect.signature(snapshot_download).parameters:
            dl_kwargs["resume_download"] = True
    except Exception as exc:
        logger.debug("Signature de snapshot_download indisponible: %s", exc)

    try:
        snapshot_download(**dl_kwargs)
    finally:
        hf_constants.HF_HUB_DISABLE_XET = prev_disable_xet
    notify(f"[SR TÉLÉCHARGEMENT OK] Modèle {SR_MODEL_ID} prêt dans {models_dir}.")


def _from_pretrained_compat(model_cls, path: str, dtype, local_only: bool):
    kwargs: dict[str, Any] = {"local_files_only": local_only}
    if dtype is not None:
        kwargs["dtype"] = dtype
    try:
        return model_cls.from_pretrained(path, **kwargs)
    except TypeError as exc:
        retry = dict(kwargs)
        if "dtype" in str(exc) and "dtype" in retry:
            retry["torch_dtype"] = retry.pop("dtype")
        return model_cls.from_pretrained(path, **retry)


def load_sr_pipeline_from_local(
    models_dir: str = SR_MODELS_DIR,
    dtype=torch.bfloat16,
    local_only: bool = True,
) -> KandinskyImageSRPipeline:
    index_path = os.path.join(models_dir, "model_index.json")
    index_meta: dict[str, Any] = {}
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as stream:
            loaded = json.load(stream)
            if isinstance(loaded, dict):
                index_meta = loaded

    transformer = _from_pretrained_compat(
        KandinskyImageSRBakedTransformer3DModel,
        os.path.join(models_dir, "transformer"),
        dtype=dtype,
        local_only=local_only,
    )
    vae = _from_pretrained_compat(
        AutoencoderKL,
        os.path.join(models_dir, "vae"),
        dtype=dtype,
        local_only=local_only,
    )
    return KandinskyImageSRPipeline(
        transformer=transformer,
        vae=vae,
        upscale_factors=index_meta.get("upscale_factors", (1, 2, 4)),
        one_step_t_by_factor=index_meta.get("one_step_t_by_factor"),
        tile_size=int(index_meta.get("tile_size", 1024)),
        overlap=float(index_meta.get("overlap", 0.25)),
        text_sequence_length=int(index_meta.get("text_sequence_length", 4)),
        scale_factor=index_meta.get("scale_factor", (1.0, 1.0, 1.0)),
    )


def _is_cuda_oom(engine, exc: BaseException) -> bool:
    checker = getattr(engine, "_is_cuda_oom", None)
    return bool(callable(checker) and isinstance(exc, Exception) and checker(exc))


def _log_oom_if_needed(engine, exc: BaseException, context: str) -> None:
    """Journalise le diagnostic OOM sans jamais masquer l'erreur d'origine."""
    try:
        reporter = getattr(engine, "log_oom_diagnostics", None)
        if callable(reporter) and _is_cuda_oom(engine, exc):
            reporter(exc, context)
    except Exception as report_exc:
        logger.warning("Diagnostic OOM de l'agrandissement impossible: %s", report_exc)


def _configure_sr_vae_tile_size(
    engine,
    pipe: KandinskyImageSRPipeline,
    profile: str,
    total_vram: float,
    free_vram: float,
    notify: Callable[[str], None],
) -> int | None:
    """Tuile le décodage VAE de l'agrandisseur pour tenir dans la VRAM (cartes < 12 Go).

    Sans cela, le VAE décode une tuile de 1024 px d'un bloc : 3,8 Go de pic en FP32
    (2,4 Go en BF16), ce qui dépasse les 8 Go une fois le transformer en mémoire.
    """
    if profile not in ("6gb", "8gb") and total_vram >= 12000:
        return None
    first_param = next(pipe.vae.parameters(), None)
    if first_param is None:
        return None
    cap_mb = getattr(engine, "_vram_cap_mb", None) or float(free_vram) * 0.85
    budget_mb = float(cap_mb) - hardware.SR_WORKING_SET_MB - 600.0
    side = hardware.pick_vae_tile_side(budget_mb, first_param.element_size())
    previous = hardware.lower_vae_tile_size(pipe.vae, side)
    if previous is None:
        return None
    notify(
        f"[SR GPU] VAE : tuiles de décodage {side}px (au lieu de {previous}px) "
        f"pour tenir dans {max(0.0, budget_mb):.0f} Mo de VRAM de travail."
    )
    return side


def apply_sr_memory_optimizations(
    engine,
    pipe: KandinskyImageSRPipeline,
    *,
    profile: str,
    settings: dict[str, Any],
    total_vram: float,
    free_vram: float,
    cuda_arch: dict[str, Any],
    notify: Callable[[str], None],
    models_dir: str = SR_MODELS_DIR,
) -> tuple[LowVRAMManager | None, str]:
    if engine.device != "cuda":
        pipe._lampyre_execution_device = torch.device("cpu")
        if hasattr(pipe, "to"):
            pipe.to("cpu")
        notify("[SR CPU] Aucun GPU CUDA actif : agrandissement sur processeur.")
        return None, "cpu"

    try:
        torch.backends.cudnn.benchmark = False
    except Exception as exc:
        logger.debug("Configuration cuDNN indisponible: %s", exc)

    legacy_spec = (
        engine._resolve_legacy_gtx_spec(settings, total_vram)
        if hasattr(engine, "_resolve_legacy_gtx_spec")
        else None
    )
    try:
        engine._configure_vram_fraction(
            profile, notify=notify, legacy_spec=legacy_spec
        )
    except TypeError:
        engine._configure_vram_fraction(profile, notify=notify)

    try:
        if getattr(pipe, "vae", None) is not None:
            first_vae_param = next(pipe.vae.parameters(), None)
            if first_vae_param is not None and first_vae_param.dtype == torch.float16:
                pipe.vae.to(dtype=torch.float32)
                notify("[SR GPU] VAE Kandinsky ImageSR en float32 pour éviter les artefacts FP16.")
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
            _configure_sr_vae_tile_size(engine, pipe, profile, total_vram, free_vram, notify)
    except Exception as exc:
        notify(f"[SR GPU] Optimisation VAE ignorée ({exc}).")

    pipe._lampyre_execution_device = torch.device("cuda")

    if settings.get("low_vram_enabled"):
        # Keep visual_embeddings in its loaded dtype as required by baked_visual_modulation.
        sr_low_vram_settings = dict(settings)
        sr_low_vram_settings["preserve_sensitive_layers"] = False
        manager = LowVRAMManager(
            sr_low_vram_settings,
            torch_module=torch,
            total_vram_mb=total_vram,
            free_vram_mb=free_vram,
            bf16_supported=bool(cuda_arch.get("bf16_supported")),
            checkpoint_dir=models_dir,
            offloader=apply_group_offloading,
            cancel_check=engine._check_cancelled,
            log_callback=notify,
            require_text_encoder=False,
            legacy_spec=legacy_spec,
        ).prepare()
        manager.attach(pipe).apply_load_strategy()
        return manager, manager.strategy

    if profile in ("high", "24gb") and total_vram >= 23000:
        try:
            notify("[SR GPU HIGH >=24Go] Placement direct sur CUDA...")
            pipe.to("cuda")
            return None, "cuda_direct"
        except Exception as exc:
            notify(f"[SR GPU] Placement CUDA direct indisponible ({exc}).")

    if apply_group_offloading is not None:
        try:
            cuda_dev = torch.device("cuda")
            cpu_dev = torch.device("cpu")
            if getattr(pipe, "transformer", None) is not None:
                apply_group_offloading(
                    pipe.transformer,
                    onload_device=cuda_dev,
                    offload_device=cpu_dev,
                    offload_type="block_level",
                    num_blocks_per_group=1,
                    non_blocking=True,
                    use_stream=True,
                    record_stream=False,
                    low_cpu_mem_usage=True,
                )
            vae_resident = (
                bool(legacy_spec.vae_resident_cuda)
                if legacy_spec is not None
                else profile != "6gb"
            )
            if getattr(pipe, "vae", None) is not None:
                if not vae_resident:
                    apply_group_offloading(
                        pipe.vae,
                        onload_device=cuda_dev,
                        offload_device=cpu_dev,
                        offload_type="leaf_level",
                        non_blocking=True,
                        use_stream=False,
                        low_cpu_mem_usage=True,
                    )
                else:
                    pipe.vae.to(cuda_dev)
            mode_tag = legacy_spec.tier if legacy_spec is not None else profile
            mode = f"async_stream_offload ({mode_tag})"
            vae_note = "VAE sur CUDA" if vae_resident else "VAE déchargé"
            notify(
                f"[SR GPU {mode_tag.upper()}] Streaming asynchrone CUDA activé "
                f"(transformer=stream async, {vae_note})."
            )
            return None, mode
        except Exception as err_grp:
            try:
                pipe.to("cpu")
            except Exception:
                pass
            notify(
                f"[SR GPU] Streaming asynchrone indisponible ({err_grp}), "
                "repli sur sequential_cpu_offload..."
            )

    try:
        notify(f"[SR GPU {profile.upper()}] Activation de enable_sequential_cpu_offload()...")
        pipe.enable_sequential_cpu_offload()
        return None, f"sequential_cpu_offload ({profile})"
    except Exception as err_seq:
        notify(
            f"[SR GPU] sequential_cpu_offload indisponible ({err_seq}), "
            "repli sur model_cpu_offload..."
        )
        pipe.enable_model_cpu_offload()
        return None, f"model_cpu_offload ({profile})"


def upscale_image(
    engine,
    image: Image.Image,
    scale_factor: int = 2,
    settings: dict[str, Any] | None = None,
    progress_callback=None,
    defer_model_restore: bool = False,
) -> Image.Image:
    t0 = time.perf_counter()
    try:
        factor = int(scale_factor)
    except (TypeError, ValueError) as exc:
        raise ValueError("Coefficient d'agrandissement invalide (attendu : 2 ou 4).") from exc
    if factor not in ALLOWED_SCALE_FACTORS:
        raise ValueError(
            f"Coefficient d'agrandissement non supporté : ×{factor} (choisissez ×2 ou ×4)."
        )

    orig_w, orig_h = image.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("Dimensions d'image invalides.")
    target_w = orig_w * factor
    target_h = orig_h * factor
    if target_w * target_h > MAX_UPSCALE_OUTPUT_PIXELS:
        raise ValueError(
            f"Résolution cible trop élevée ({target_w}×{target_h} px ; "
            f"maximum {MAX_UPSCALE_OUTPUT_PIXELS:,} pixels)."
        )

    engine._check_cancelled()

    cfg_settings = {
        **DEFAULT_SETTINGS,
        **normalize_settings(load_config().get("settings") or {}),
        **normalize_settings(settings or {}),
    }

    fibo_was_loaded = engine.pipe is not None
    molmo_model_id = getattr(engine, "molmo_model_id", None)
    molmo_was_loaded = getattr(engine, "molmo_model", None) is not None
    primary_error = None

    try:
        if fibo_was_loaded or molmo_was_loaded:
            engine.emit_log(
                "[SR VRAM] Déchargement temporaire des modèles actifs avant l'agrandissement..."
            )
            engine.unload_model()

        engine.load_sr_model(settings=cfg_settings, progress_callback=progress_callback)
        engine._check_cancelled()

        png_metadata = {
            key: image.info[key]
            for key in ("icc_profile", "exif", "dpi")
            if key in image.info
        }
        alpha_channel = image.getchannel("A") if "A" in image.getbands() else None
        rgb_image = image.convert("RGB")

        if engine.device == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        def on_tile_progress(tile_index: int, total_tiles: int):
            msg = (
                f"[SR] Agrandissement ×{factor} "
                f"({orig_w}×{orig_h} → {target_w}×{target_h} px) "
                f"— tuile {tile_index}/{total_tiles}..."
            )
            engine.emit_log(msg)
            if progress_callback:
                progress_callback(msg)

        legacy_spec = (
            engine._resolve_legacy_gtx_spec(cfg_settings)
            if hasattr(engine, "_resolve_legacy_gtx_spec")
            else None
        )

        def run_call():
            with hardware.legacy_cuda_math_context(torch, legacy_spec):
                return engine.sr_pipe(
                    rgb_image,
                    upscale_factor=factor,
                    cancel_check=engine._check_cancelled,
                    progress_callback=on_tile_progress,
                )

        def run_with_oom_recovery():
            try:
                return run_call()
            except Exception as exc:
                if not _is_cuda_oom(engine, exc):
                    raise
                previous = hardware.lower_vae_tile_size(engine.sr_pipe.vae, 512)
                if previous is None:
                    raise
                engine.emit_log(
                    f"[SR OOM RÉCUPÉRATION] Décodage VAE abaissé de {previous}px à 512px ; "
                    f"nouvelle tentative ({str(exc).splitlines()[0][:120]})."
                )
                gc.collect()
                if engine.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return run_call()

        if engine.sr_low_vram_manager is not None:
            result = engine.sr_low_vram_manager.run_pipeline_call(run_with_oom_recovery)
        else:
            result = run_with_oom_recovery()

        engine._check_cancelled()
        out_img = result.images[0]

        if alpha_channel is not None:
            resized_alpha = alpha_channel.resize(
                out_img.size, Image.Resampling.BICUBIC
            )
            out_img = out_img.convert("RGBA")
            out_img.putalpha(resized_alpha)

        for key, val in png_metadata.items():
            out_img.info[key] = val

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        engine.last_inference_ms = elapsed_ms
        engine.last_edit_region = (
            f"Agrandissement ×{factor} "
            f"({orig_w}×{orig_h} → {out_img.size[0]}×{out_img.size[1]} px)"
        )
        if engine.device == "cuda" and torch.cuda.is_available():
            try:
                engine.last_peak_vram_mb = round(
                    torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1
                )
            except Exception:
                pass

        engine.flush_vram("après agrandissement Kandinsky ImageSR")
        engine.emit_log(
            f"[SR OK] Image agrandie ×{factor} en {elapsed_ms / 1000.0:.2f}s "
            f"({out_img.size[0]}×{out_img.size[1]} px)."
        )
        return out_img
    except BaseException as exc:
        primary_error = exc
        # Diagnostic AVANT le `finally` : il recharge FIBO, ce qui fausserait les mesures mémoire.
        _log_oom_if_needed(engine, exc, "l'agrandissement")
        raise
    finally:
        cleanup_errors = []
        try:
            engine.unload_sr_model()
        except Exception as exc:
            cleanup_errors.append(exc)
            engine.emit_log(
                f"[SR ERREUR] Échec du déchargement de Kandinsky ImageSR : {exc}"
            )

        if fibo_was_loaded and (primary_error is not None or not defer_model_restore):
            try:
                engine.emit_log(
                    "[SR VRAM] Restauration de FIBO 2.0 après l'agrandissement..."
                )
                engine.load_model(
                    settings=cfg_settings,
                    progress_callback=progress_callback,
                )
            except Exception as exc:
                cleanup_errors.append(exc)
                engine.emit_log(f"[SR ERREUR] Échec de la restauration de FIBO 2.0 : {exc}")

        if (
            molmo_was_loaded
            and molmo_model_id
            and (primary_error is not None or not defer_model_restore)
        ):
            try:
                molmo_choice = (
                    "molmo2-8b" if molmo_model_id.endswith("Molmo2-8B") else "molmo2-4b"
                )
                engine.emit_log(
                    f"[SR VRAM] Restauration de {molmo_model_id} après l'agrandissement..."
                )
                engine._load_molmo_encoder(molmo_choice)
            except Exception as exc:
                cleanup_errors.append(exc)
                engine.emit_log(f"[SR ERREUR] Échec de la restauration de Molmo2 : {exc}")

        if cleanup_errors:
            detail = "; ".join(
                f"{type(error).__name__}: {error}" for error in cleanup_errors
            )
            if primary_error is not None:
                raise RuntimeError(
                    f"L'agrandissement a échoué ({primary_error}) et la restauration "
                    f"de la mémoire a également échoué : {detail}"
                ) from primary_error
            raise RuntimeError(
                f"Agrandissement terminé, mais restauration des modèles impossible : {detail}"
            ) from cleanup_errors[0]
