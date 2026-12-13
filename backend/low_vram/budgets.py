from dataclasses import dataclass
from typing import Any

from backend.low_vram.exceptions import LowVRAMBudgetError
from backend.low_vram.profiles import MemoryProfile
from backend.low_vram.registry import ModelRegistry


MIB = 1024 ** 2


@dataclass(frozen=True)
class MemoryBudget:
    total_vram_mb: float
    safe_vram_mb: float
    working_vram_mb: float
    weight_budget_mb: float
    component_budgets_mb: dict[str, float]
    safety_coefficient: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_vram_mb": round(self.total_vram_mb, 1),
            "safe_vram_mb": round(self.safe_vram_mb, 1),
            "working_vram_mb": round(self.working_vram_mb, 1),
            "weight_budget_mb": round(self.weight_budget_mb, 1),
            "component_budgets_mb": {
                key: round(value, 1)
                for key, value in self.component_budgets_mb.items()
            },
            "safety_coefficient": self.safety_coefficient,
        }


@dataclass(frozen=True)
class PlacementPlan:
    profile: int
    budget: MemoryBudget
    persistent_bytes: int
    current_block_bytes: int
    prefetch_bytes: int
    cuda_buffers_mb: float
    activation_mb: float
    valid: bool
    reason: str
    registrations: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "budget": self.budget.to_dict(),
            "persistent_mb": round(self.persistent_bytes / MIB, 1),
            "current_block_mb": round(self.current_block_bytes / MIB, 1),
            "prefetch_mb": round(self.prefetch_bytes / MIB, 1),
            "cuda_buffers_mb": self.cuda_buffers_mb,
            "activation_mb": self.activation_mb,
            "valid": self.valid,
            "reason": self.reason,
            "registrations": list(self.registrations),
        }


def calculate_budget(
    settings: dict[str, Any] | None,
    profile: MemoryProfile,
    *,
    total_vram_mb: float,
) -> MemoryBudget:
    settings = settings if isinstance(settings, dict) else {}
    coefficient = float(settings.get("vram_safety_coefficient", 0.85))
    coefficient = max(0.5, min(0.98, coefficient))
    safe_vram = max(0.0, float(total_vram_mb)) * coefficient
    explicit_working = float(settings.get("working_vram_mb", 0) or 0)
    percent_working = float(settings.get("working_vram_percent", 0) or 0)
    if explicit_working > 0:
        working = explicit_working
    elif percent_working > 0:
        working = float(total_vram_mb) * max(0.0, min(0.8, percent_working))
    else:
        working = float(profile.working_vram_mb)
    if working >= safe_vram:
        raise LowVRAMBudgetError(
            "La réserve workingVRAM doit rester inférieure au budget VRAM sûr "
            f"({working:.0f} >= {safe_vram:.0f} Mo)."
        )
    weight_budget = safe_vram - working
    configured = settings.get("model_vram_budgets")
    budgets: dict[str, float] = {"*": weight_budget}
    if isinstance(configured, dict):
        for key, raw_value in configured.items():
            if raw_value == "auto":
                budgets[str(key)] = weight_budget
                continue
            try:
                budgets[str(key)] = min(weight_budget, float(raw_value))
            except (TypeError, ValueError):
                continue
    return MemoryBudget(
        total_vram_mb=float(total_vram_mb),
        safe_vram_mb=safe_vram,
        working_vram_mb=working,
        weight_budget_mb=weight_budget,
        component_budgets_mb=budgets,
        safety_coefficient=coefficient,
    )


def _module_size(module: Any) -> int:
    parameter_total = 0
    for parameter in module.parameters(recurse=True):
        try:
            parameter_total += int(parameter.numel()) * int(parameter.element_size())
        except Exception:
            continue
    for buffer in module.buffers(recurse=True):
        try:
            parameter_total += int(buffer.numel()) * int(buffer.element_size())
        except Exception:
            continue
    return parameter_total


def build_placement_plan(
    registry: ModelRegistry,
    profile: MemoryProfile,
    budget: MemoryBudget,
    *,
    persistent_bytes: int = 0,
    activation_mb: float = 0.0,
    cuda_buffers_mb: float = 0.0,
) -> PlacementPlan:
    blocks = registry.transformer_blocks
    if profile.resident_transformer_blocks > 0 and not blocks:
        raise LowVRAMBudgetError("Le profil résident demande des blocs DiT absents.")
    current_bytes = _module_size(blocks[0]) if blocks else 0
    prefetch_count = min(profile.prefetch_blocks, max(0, len(blocks) - 1))
    prefetch_bytes = (
        _module_size(blocks[1]) if prefetch_count and len(blocks) > 1 else 0
    )
    required_mb = (
        (persistent_bytes + current_bytes + prefetch_bytes) / MIB
        + cuda_buffers_mb
        + activation_mb
    )
    valid = required_mb <= budget.weight_budget_mb
    reason = (
        "placement dans le budget"
        if valid
        else (
            f"placement estimé {required_mb:.1f} Mo > "
            f"budget poids {budget.weight_budget_mb:.1f} Mo"
        )
    )
    return PlacementPlan(
        profile=profile.index,
        budget=budget,
        persistent_bytes=max(0, int(persistent_bytes)),
        current_block_bytes=current_bytes,
        prefetch_bytes=prefetch_bytes,
        cuda_buffers_mb=float(cuda_buffers_mb),
        activation_mb=float(activation_mb),
        valid=valid,
        reason=reason,
        registrations=tuple(registry.to_dict()),
    )
