class LowVRAMError(RuntimeError):
    """Base exception for Low-VRAM failures."""


class LowVRAMConfigError(LowVRAMError):
    """Raised when Low-VRAM settings cannot produce a safe execution plan."""


class LowVRAMHookConflictError(LowVRAMError):
    """Raised when another offload mechanism already owns a module."""


class LowVRAMBudgetError(LowVRAMError):
    """Raised when the requested placement exceeds its memory budget."""


class LowVRAMCancelledError(InterruptedError):
    """Raised when Low-VRAM work is cancelled."""


class ResolutionPolicyRequiredError(LowVRAMError):
    """Raised when a large non-interactive input needs an explicit policy."""

    def __init__(self, estimate: dict):
        self.estimate = estimate
        super().__init__("RESOLUTION_POLICY_REQUIRED")
