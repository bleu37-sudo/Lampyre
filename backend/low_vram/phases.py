from dataclasses import dataclass


@dataclass(frozen=True)
class PhaseDefinition:
    name: str
    required: frozenset[str]
    retain: frozenset[str]
    release_after: frozenset[str]


PHASES = {
    "load": PhaseDefinition(
        "load", frozenset(), frozenset(), frozenset()
    ),
    "encode_prompt": PhaseDefinition(
        "encode_prompt",
        frozenset({"processor", "text_encoder"}),
        frozenset(),
        frozenset({"text_encoder"}),
    ),
    "vae_encode": PhaseDefinition(
        "vae_encode",
        frozenset({"vae"}),
        frozenset(),
        frozenset(),
    ),
    "denoise": PhaseDefinition(
        "denoise",
        frozenset({"transformer"}),
        frozenset({"transformer.persistent"}),
        frozenset({"text_encoder", "vae"}),
    ),
    "vae_decode": PhaseDefinition(
        "vae_decode",
        frozenset({"vae"}),
        frozenset(),
        frozenset({"transformer"}),
    ),
    "tile_step": PhaseDefinition(
        "tile_step",
        frozenset({"vae", "transformer"}),
        frozenset(),
        frozenset(),
    ),
    "global_edit_step": PhaseDefinition(
        "global_edit_step",
        frozenset({"processor", "text_encoder", "vae", "transformer"}),
        frozenset(),
        frozenset(),
    ),
    "change_mask": PhaseDefinition(
        "change_mask", frozenset(), frozenset(), frozenset({"transformer", "vae"})
    ),
    "hr_composite": PhaseDefinition(
        "hr_composite", frozenset(), frozenset(), frozenset()
    ),
    "release": PhaseDefinition(
        "release", frozenset(), frozenset(), frozenset()
    ),
}


def phase_definition(name: str) -> PhaseDefinition:
    try:
        return PHASES[name]
    except KeyError as exc:
        raise ValueError(f"Phase Low-VRAM inconnue: {name}") from exc
