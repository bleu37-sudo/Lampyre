import gc
import logging
import time
from contextlib import contextmanager
from typing import Any, Callable

from backend import hardware
from backend.low_vram.budgets import (
    MemoryBudget,
    build_placement_plan,
    calculate_budget,
)
from backend.low_vram.exceptions import (
    LowVRAMConfigError,
    LowVRAMHookConflictError,
)
from backend.low_vram.phases import PHASES, phase_definition
from backend.low_vram.profiler import VRAMProfiler, query_system_ram_mb
from backend.low_vram.profiles import MemoryProfile, downgrade_profile, select_profile
from backend.low_vram.registry import ModelRegistry
from backend.low_vram.streaming import CudaBlockStreamer
from backend.low_vram.dtypes import restore_sensitive_float32
from backend.low_vram.quantization import (
    apply_quantization_policy,
    inspect_checkpoint_quantization,
)
from backend.low_vram.pinning import resolve_pinning_budget
from backend.offload import PinBudget, attach_qwen_layer_offload


logger = logging.getLogger("LampyreLowVRAMManager")
CONFLICTING_HOOK_ATTRIBUTES = (
    "_hf_hook",
    "_diffusers_hook",
    "_offload_hook",
    "_group_offload_hook",
)


def detect_hook_conflicts(pipe: Any) -> dict[str, str]:
    conflicts: dict[str, str] = {}
    modules = (
        "text_encoder",
        "transformer",
        "vae",
        "unet",
        "text_encoder_2",
    )
    for name in modules:
        module = getattr(pipe, name, None)
        if module is None:
            continue
        for attribute in CONFLICTING_HOOK_ATTRIBUTES:
            if getattr(module, attribute, None) is not None:
                conflicts[name] = attribute
                break
    return conflicts


class LowVRAMManager:
    def __init__(
        self,
        settings: dict[str, Any],
        *,
        torch_module: Any,
        total_vram_mb: float,
        free_vram_mb: float,
        ram_available_mb: float | None = None,
        bf16_supported: bool = False,
        checkpoint_dir: str | None = None,
        offloader: Callable[..., Any] | None = None,
        cancel_check: Callable[[], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
        require_text_encoder: bool = True,
        legacy_spec: Any = None,
        tuning: Any = None,
    ):
        self.settings = dict(settings)
        self.torch = torch_module
        self.total_vram_mb = float(total_vram_mb)
        self.free_vram_mb = float(free_vram_mb)
        ram_used, detected_available = query_system_ram_mb()
        del ram_used
        self.ram_available_mb = (
            detected_available if ram_available_mb is None else float(ram_available_mb)
        )
        self.bf16_supported = bf16_supported
        self.checkpoint_dir = checkpoint_dir
        self.offloader = offloader
        self.cancel_check = cancel_check
        self.log_callback = log_callback
        self.require_text_encoder = bool(require_text_encoder)
        self.legacy_spec = legacy_spec
        self.tuning = tuning
        self.pipe = None
        self.registry: ModelRegistry | None = None
        self.profile: MemoryProfile | None = None
        self.profile_reasons: list[str] = []
        self.budget: MemoryBudget | None = None
        self.placement = None
        self.profiler = VRAMProfiler(torch_module)
        self.current_phase = "load"
        self.managed_modules: set[str] = set()
        self._custom_handles: list[Any] = []
        self.strategy = "none"
        self.transformer_pin_mode = "on_the_fly"
        self.block_streamer: CudaBlockStreamer | None = None
        self.closed = False
        self.quantization_status = {
            "requested": "none",
            "applied": "none",
            "converted_layers": 0,
            "prequantized": False,
        }
        self.quantization_report = None
        self.pinning_budget_bytes = resolve_pinning_budget(
            self.ram_available_mb, self.settings
        )
        self._started_at = time.perf_counter()

    def _log(self, message: str) -> None:
        logger.info(message)
        if self.log_callback:
            self.log_callback(message)

    def _check_cancelled(self) -> None:
        if self.cancel_check:
            self.cancel_check()

    def prepare(self) -> "LowVRAMManager":
        profile, reasons = select_profile(
            self.settings,
            total_vram_mb=self.total_vram_mb,
            free_vram_mb=self.free_vram_mb,
            ram_available_mb=self.ram_available_mb,
            bf16_supported=self.bf16_supported,
        )
        self.profile = profile
        self.profile_reasons = reasons
        self.budget = calculate_budget(
            self.settings,
            profile,
            total_vram_mb=self.total_vram_mb,
        )
        self._log(
            f"[LowVRAM] Profil {profile.index} sélectionné "
            f"({profile.name}) : {'; '.join(reasons)}."
        )
        self.profiler.snapshot("load", "budget")
        return self

    def attach(self, pipe: Any) -> "LowVRAMManager":
        if self.profile is None or self.budget is None:
            raise LowVRAMConfigError("LowVRAMManager.prepare() doit précéder attach().")
        conflicts = detect_hook_conflicts(pipe)
        if conflicts:
            details = ", ".join(
                f"{component}:{attribute}"
                for component, attribute in conflicts.items()
            )
            raise LowVRAMHookConflictError(
                f"Hooks antagonistes déjà actifs sur le pipeline: {details}."
            )
        self.pipe = pipe
        self.quantization_report = inspect_checkpoint_quantization(
            self.checkpoint_dir, pipe
        )
        self.quantization_status = apply_quantization_policy(
            pipe, self.settings, self.torch, self.quantization_report
        )
        if bool(self.settings.get("preserve_sensitive_layers", True)) and not bool(
            self.settings.get("lock_dtype", False)
        ):
            transformer = getattr(pipe, "transformer", None)
            restored = restore_sensitive_float32(transformer, self.torch)
            self.quantization_status["sensitive_layers_restored"] = restored
        self.registry = ModelRegistry(
            pipe, require_text_encoder=self.require_text_encoder
        ).discover()
        self.placement = build_placement_plan(
            self.registry,
            self.profile,
            self.budget,
            activation_mb=min(1024.0, self.budget.working_vram_mb * 0.25),
        )
        self._log(
            f"[LowVRAM] Registre: {len(self.registry.transformer_blocks)} "
            f"bloc(s) DiT | budget poids={self.budget.weight_budget_mb:.0f} Mo."
        )
        self.profiler.snapshot("load", "attach")
        return self

    def apply_load_strategy(self) -> "LowVRAMManager":
        if self.pipe is None or self.profile is None or self.registry is None:
            raise LowVRAMConfigError("LowVRAMManager.attach() doit précéder l'application.")
        if self.profile.index == 0:
            self.pipe.to("cuda")
            self.strategy = "cuda_direct"
        else:
            if self.offloader is None:
                raise LowVRAMConfigError(
                    "L'API Diffusers d'offload requise par le profil n'est pas disponible."
                )
            cuda = self.torch.device("cuda")
            cpu = self.torch.device("cpu")
            transformer = getattr(self.pipe, "transformer", None)
            if transformer is not None and self.tuning is not None:
                transformer_bytes = sum(
                    int(parameter.numel()) * int(parameter.element_size())
                    for parameter in transformer.parameters()
                )
                self.transformer_pin_mode = hardware.resolve_transformer_pin_mode(
                    self.tuning.transformer_pin_mode,
                    transformer_bytes=transformer_bytes,
                    pin_budget_bytes=self.pinning_budget_bytes,
                )
            use_custom_stream = (
                self.profile.index >= 4
                and bool(self.settings.get("block_streaming", True))
                and hasattr(self.torch.cuda, "Stream")
                and self.torch.cuda.is_available()
                and not (
                    self.quantization_report is not None
                    and self.quantization_report.quantized
                )
            )
            for name in ("text_encoder", "vae"):
                module = getattr(self.pipe, name, None)
                if module is None:
                    continue
                if bool(getattr(module, "is_loaded_in_4bit", False)) or bool(
                    getattr(module, "is_loaded_in_8bit", False)
                ):
                    self.managed_modules.add(name)
                    continue
                if (
                    name == "text_encoder"
                    and (
                        (
                            self.tuning is not None
                            and self.tuning.pin_text_encoder
                        )
                        or self.legacy_spec is not None
                    )
                ):
                    effective_tuning = self.tuning or self.legacy_spec
                    pin_budget = (
                        PinBudget(self.pinning_budget_bytes // 2)
                        if (
                            self.settings.get("pinned_memory") != "off"
                            and self.pinning_budget_bytes > 0
                        )
                        else None
                    )
                    qwen_handles = attach_qwen_layer_offload(
                        module,
                        cuda,
                        cpu,
                        pin_budget=pin_budget,
                        enable_async_prefetch=bool(
                            getattr(
                                effective_tuning,
                                "qwen_async_prefetch",
                                True,
                            )
                        ),
                    )
                    if qwen_handles is not None:
                        self._custom_handles.extend(qwen_handles)
                        self.managed_modules.add(name)
                        self._log(
                            f"[LowVRAM "
                            f"{getattr(effective_tuning, 'profile', self.legacy_spec.tier if self.legacy_spec else 'auto')}] "
                            f"text_encoder en offload par couche "
                            f"({len(qwen_handles)} blocs, épinglé="
                            f"{(pin_budget.used_bytes / (1024 ** 2)) if pin_budget else 0.0:.0f} Mo)."
                        )
                        continue
                if name == "vae" and self.legacy_spec is not None and self.legacy_spec.vae_resident_cuda:
                    module.to(cuda)
                    self.managed_modules.add(name)
                    continue
                if name == "transformer":
                    offload_type = "block_level"
                    group_size = max(1, self.profile.resident_transformer_blocks or 1)
                else:
                    offload_type = "leaf_level"
                    group_size = 1
                self.offloader(
                    module,
                    onload_device=cuda,
                    offload_device=cpu,
                    offload_type=offload_type,
                    num_blocks_per_group=group_size,
                    non_blocking=True,
                    use_stream=name == "transformer"
                    and self.profile.block_streaming,
                    record_stream=bool(self.settings.get("record_stream", False)),
                    low_cpu_mem_usage=True,
                )
                self.managed_modules.add(name)
            transformer = getattr(self.pipe, "transformer", None)
            if transformer is not None and use_custom_stream:
                for registration_name in (
                    "transformer.noise_refiner",
                    "transformer.perceiver",
                    "transformer.final_layer",
                    "transformer.visual_embeddings",
                    "transformer.visual_rope_embeddings",
                    "transformer.out_layer",
                ):
                    registration = self.registry.registrations.get(registration_name)
                    if registration is not None:
                        registration.module.to(cuda)
                if hasattr(transformer, "buffers"):
                    try:
                        for buf in transformer.buffers(recurse=False):
                            buf.data = buf.data.to(cuda)
                    except TypeError:
                        pass
                blocks = self.registry.transformer_blocks
                self.block_streamer = CudaBlockStreamer(
                    blocks,
                    torch_module=self.torch,
                    prefetch_blocks=int(self.settings.get("prefetch_blocks", 1))
                    if bool(self.settings.get("async_prefetch", True))
                    else 0,
                    record_stream=True,
                    cancel_check=self.cancel_check,
                    pin_budget_bytes=(
                        self.pinning_budget_bytes
                        if self.settings.get("pinned_memory") != "off"
                        else 0
                    ),
                ).install()
                self.managed_modules.add("transformer")
                self.strategy = f"block_stream_profile_{self.profile.index}"
            elif transformer is not None:
                transformer_quantized = bool(
                    getattr(transformer, "is_loaded_in_4bit", False)
                    or getattr(transformer, "is_loaded_in_8bit", False)
                )
                if transformer_quantized:
                    placement = "stream"
                    if self.tuning is not None:
                        transformer_bytes = sum(
                            int(parameter.data.numel())
                            * int(parameter.data.element_size())
                            for parameter in transformer.parameters()
                        )
                        max_side = self.tuning.resident_max_side or hardware.resolve_max_edit_side(
                            self.settings,
                            self.tuning.profile,
                            legacy_spec=self.legacy_spec,
                        )
                        placement = hardware.resolve_transformer_placement(
                            self.tuning.transformer_placement,
                            weight_format=self.tuning.transformer_weight_format,
                            transformer_bytes=transformer_bytes,
                            free_vram_mb=self.free_vram_mb,
                            activation_mb=hardware.estimate_dit_activation_mb(
                                max_side, max_side
                            ),
                        )
                    if placement == "resident":
                        transformer.to(cuda)
                        self.managed_modules.add("transformer")
                        self.strategy = "transformer_resident_quantized"
                    else:
                        raise LowVRAMConfigError(
                            "Le transformer quantifié ne peut pas être streamé par blocs."
                        )
                else:
                    group_size = max(1, self.profile.resident_transformer_blocks or 1)
                    if self.tuning is not None and hasattr(
                        transformer, "parameters"
                    ):
                        transformer_bytes = sum(
                            int(parameter.numel()) * int(parameter.element_size())
                            for parameter in transformer.parameters()
                        )
                        self.transformer_pin_mode = hardware.resolve_transformer_pin_mode(
                            self.tuning.transformer_pin_mode,
                            transformer_bytes=transformer_bytes,
                            pin_budget_bytes=self.pinning_budget_bytes,
                        )
                    else:
                        self.transformer_pin_mode = "on_the_fly"
                    if self.legacy_spec is not None:
                        group_size = min(
                            group_size,
                            max(
                                1,
                                int(
                                    self.legacy_spec.transformer_blocks_per_group
                                ),
                            ),
                        )
                    self.offloader(
                        transformer,
                        onload_device=cuda,
                        offload_device=cpu,
                        offload_type="block_level",
                        num_blocks_per_group=group_size,
                        non_blocking=True,
                        use_stream=self.profile.block_streaming,
                        record_stream=bool(
                            self.settings.get("record_stream", False)
                        ),
                        low_cpu_mem_usage=(
                            self.transformer_pin_mode != "prepin"
                        ),
                    )
                    self.managed_modules.add("transformer")
                    self.strategy = f"group_offload_profile_{self.profile.index}"
        self._log(f"[LowVRAM] Stratégie de placement exclusive: {self.strategy}.")
        self.profiler.snapshot("load", "strategy_applied")
        return self

    @contextmanager
    def phase(self, name: str):
        definition = phase_definition(name)
        self.current_phase = name
        self._check_cancelled()
        self.profiler.snapshot(name, "enter")
        try:
            yield definition
            self._check_cancelled()
        finally:
            self.profiler.snapshot(name, "exit")

    def release(self, component: str) -> bool:
        if self.registry is None or self.pipe is None:
            return False
        module = getattr(self.pipe, component, None)
        if module is None or component in self.managed_modules:
            return False
        self._check_cancelled()
        if hasattr(module, "to"):
            module.to("cpu")
        self._log(f"[LowVRAM] {component} relâché vers CPU.")
        self.profiler.snapshot("release", component)
        return True

    def unload_all(self, keep: tuple[str, ...] = ()) -> None:
        if self.registry is None:
            return
        valid_keep = set(keep)
        unknown = valid_keep - set(self.registry.registrations)
        if unknown:
            raise LowVRAMConfigError(
                f"Composants keep inconnus: {', '.join(sorted(unknown))}."
            )
        for component in ("text_encoder", "transformer", "vae"):
            if component not in valid_keep:
                self.release(component)
        self.profiler.snapshot("release", "unload_all")

    def run_pipeline_call(
        self,
        call: Callable[[], Any],
        *,
        phase_hints: tuple[str, ...] | None = None,
    ):
        del phase_hints
        try:
            with self.phase("encode_prompt"):
                self._check_cancelled()
                result = call()
            self._check_cancelled()
            return result
        finally:
            if self.block_streamer is not None:
                self.block_streamer.finish()
            self.release("text_encoder")
            self.profiler.snapshot("release", "pipeline_return")

    def downgrade_after_oom(self, exc: BaseException) -> MemoryProfile:
        if self.profile is None:
            raise LowVRAMConfigError(
                "Impossible de réduire le profil avant sa sélection."
            )
        previous = self.profile
        self.profile = downgrade_profile(previous)
        self.budget = calculate_budget(
            self.settings,
            self.profile,
            total_vram_mb=self.total_vram_mb,
        )
        if self.block_streamer is not None and self.profile.index >= 4:
            self.block_streamer.prefetch_blocks = (
                1 if self.profile.index == 4 else 0
            )
        self._log(
            f"[LowVRAM OOM] Repli profil {previous.index} -> "
            f"{self.profile.index} ({type(exc).__name__}: {exc})."
        )
        self.profiler.snapshot("release", "oom_downgrade")
        return self.profile

    def close(self) -> None:
        if self.closed:
            return
        try:
            self._check_cancelled()
        except InterruptedError:
            pass
        if self.block_streamer is not None:
            self.block_streamer.close()
            self.block_streamer = None
        for handle in self._custom_handles:
            try:
                handle.remove()
            except Exception:
                continue
        self._custom_handles.clear()
        if (
            self.legacy_spec is not None
            and self.legacy_spec.vae_resident_cuda
            and self.pipe is not None
        ):
            vae = getattr(self.pipe, "vae", None)
            if vae is not None and hasattr(vae, "to"):
                try:
                    vae.to("cpu")
                except Exception:
                    pass
        self.unload_all()
        self.managed_modules.clear()
        self.profiler.snapshot("release", "close")
        gc.collect()
        try:
            if self.torch.cuda.is_available():
                self.torch.cuda.synchronize()
        except Exception as exc:
            logger.warning("Synchronisation CUDA à la fermeture impossible: %s", exc)
        self.closed = True

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "profile": self.profile.to_dict() if self.profile else None,
            "profile_reasons": list(self.profile_reasons),
            "budget": self.budget.to_dict() if self.budget else None,
            "placement": self.placement.to_dict() if self.placement else None,
            "strategy": self.strategy,
            "managed_modules": sorted(self.managed_modules),
            "transformer_pin_mode": self.transformer_pin_mode,
            "block_streaming": {
                "active": self.block_streamer is not None,
                "blocks": (
                    len(self.registry.transformer_blocks) if self.registry else 0
                ),
                "prefetch_blocks": (
                    self.block_streamer.prefetch_blocks
                    if self.block_streamer
                    else 0
                ),
                "pinned_ram_mb": (
                    self.block_streamer.pinned_bytes / (1024 ** 2)
                    if self.block_streamer
                    else 0.0
                ),
                "pinning_budget_mb": self.pinning_budget_bytes / (1024 ** 2),
            },
            "current_phase": self.current_phase,
            "registered_components": (
                self.registry.to_dict() if self.registry else []
            ),
            "quantization": {
                **self.quantization_status,
                "report": (
                    self.quantization_report.to_dict()
                    if self.quantization_report
                    else None
                ),
            },
            "latest_memory": self.profiler.latest(),
            "memory_history": self.profiler.export(),
            "elapsed_ms": round(
                (time.perf_counter() - self._started_at) * 1000.0, 1
            ),
        }
