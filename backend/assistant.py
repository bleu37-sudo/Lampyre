import json
import re
from functools import lru_cache
from pathlib import Path


PROMPT_TO_JSON_PATH = Path(__file__).resolve().parent / "prompts" / "prompt_to_json.md"


@lru_cache(maxsize=1)
def prompt_to_json_template() -> str:
    try:
        template = PROMPT_TO_JSON_PATH.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError(
            f"Le modèle de transformation JSON est introuvable : {PROMPT_TO_JSON_PATH}"
        ) from exc
    if not template:
        raise RuntimeError("Le modèle de transformation JSON est vide.")
    return template


def model_id(encoder_choice: str) -> str:
    return (
        "allenai/Molmo2-8B"
        if encoder_choice == "molmo2-8b"
        else "allenai/Molmo2-4B"
    )


def description_instruction(language: str) -> str:
    if (language or "fr").strip().lower() == "en":
        return (
            "Describe concisely in one short English sentence the main subject "
            "or element in this image region (appearance, color, material, "
            "lighting), so the user can edit this description as an "
            "image-editing prompt. Output only the description, no preamble."
        )
    return (
        "Décris de façon concise en une seule phrase courte en français "
        "l'objet ou l'élément principal visible dans cette zone d'image "
        "(apparence, couleur, matière, éclairage), afin que l'utilisateur "
        "puisse modifier cette description comme prompt de retouche photo. "
        "Réponds uniquement par la description."
    )


def clean_generated_text(text: str) -> str:
    cleaned = (text or "").strip()
    if (
        len(cleaned) >= 2
        and cleaned[0] == cleaned[-1]
        and cleaned[0] in ('"', "'")
    ):
        return cleaned[1:-1].strip()
    return cleaned


def bounded_token_count(value: int) -> int:
    try:
        return max(12, min(96, int(value)))
    except (TypeError, ValueError):
        return 48


CONDENSE_MIN_WORDS = 20
CONDENSE_MAX_CHARS = 400


def should_condense_prompt(prompt: str) -> bool:
    """Un long prompt descriptif dilue l'action pour FIBO (sujets non retirés,
    éléments « à conserver » redessinés) : il est alors reformulé."""
    text = (prompt or "").strip()
    if not text or text.startswith("{"):
        return False
    return len(text.split()) > CONDENSE_MIN_WORDS


def condense_instruction(prompt: str) -> str:
    return (
        "You convert a user's photo-editing request into one short English "
        "imperative instruction for an image-editing model.\n"
        "Rules: state only the actions to perform; name every object to remove "
        "or change explicitly and specifically, using what is visible in the "
        "image; when the request removes several people or objects, say 'all' "
        "and list them; do not describe what must be kept, the lighting, the "
        "style or the mood; never add objects or text; at most 30 words. "
        "Output only the instruction.\n"
        f"Request: {prompt.strip()}"
    )


def parse_condensed_prompt(text: str) -> str | None:
    cleaned = clean_generated_text(text).strip()
    cleaned = re.sub(
        r"^(?:instruction|output|answer)\s*:\s*", "", cleaned, flags=re.IGNORECASE
    )
    cleaned = cleaned.split("\n\n", 1)[0].strip()
    cleaned = clean_generated_text(cleaned)
    if (
        not cleaned
        or len(cleaned) > CONDENSE_MAX_CHARS
        or len(cleaned.split()) < 2
        or cleaned.startswith("{")
        or "<" in cleaned
    ):
        return None
    return cleaned


def instruction_cache_key(prompt: str) -> str:
    return " ".join((prompt or "").split())


def enhance_stop_marker(mode: str) -> str | None:
    """La réponse détaillée se termine par cette balise : inutile de décoder au-delà."""
    if (mode or "").strip().lower() == "detailed":
        return "</enhanced_prompt>"
    return None


def enhance_instruction(
    current_prompt: str,
    mode: str = "detailed",
    language: str = "fr",
    has_image: bool = False,
) -> str:
    normalized_mode = (mode or "").strip().lower()
    if normalized_mode not in ("detailed", "json"):
        raise ValueError("Le mode d'amélioration doit être 'detailed' ou 'json'.")

    if normalized_mode == "json":
        return (
            f"{prompt_to_json_template()}\n\n"
            "USER INPUT\n"
            f"{current_prompt.strip()}\n"
        )

    language_name = "English" if (language or "fr").strip().lower() == "en" else "French"
    visual_context = (
        "An image or masked crop is provided. Use only the visible evidence to ground your choices."
        if has_image
        else "No image is provided. Improve the user's intent without inventing unavailable visual facts."
    )
    output_language = (
        "Write the analysis and the improved prompt in English."
        if language_name == "English"
        else "Rédige l'analyse et le prompt amélioré en français."
    )
    result_instruction = (
        "For the ENHANCED_PROMPT, output one production-ready, detailed image-editing "
        "prompt. Preserve the user's intent while clarifying the subject, edit, materials, "
        "lighting, framing, background continuity, realistic integration, and constraints. "
        "Do not invent an unrelated scene."
    )

    return (
        "You are an expert image-editing prompt assistant. Analyze the current prompt briefly, "
        "identify missing or ambiguous details, and then improve it.\n"
        f"{visual_context}\n"
        f"{output_language}\n"
        f"CURRENT_PROMPT:\n{current_prompt.strip()}\n"
        "Return the result in this exact format:\n"
        "<analysis>one concise sentence</analysis>\n"
        f"<enhanced_prompt>{'valid JSON object' if normalized_mode == 'json' else 'improved prompt'}</enhanced_prompt>\n"
        f"{result_instruction}"
    )


def bounded_enhance_token_count(value: int | None, mode: str = "detailed") -> int:
    normalized_mode = (mode or "").strip().lower()
    default = 640 if normalized_mode == "json" else 320
    try:
        requested = default if value is None else int(value)
    except (TypeError, ValueError):
        requested = default
    return max(64, min(1024, requested))


def _extract_json_document(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_enhancement_output(raw_text: str, mode: str = "detailed") -> dict:
    normalized_mode = (mode or "").strip().lower()
    if normalized_mode not in ("detailed", "json"):
        raise ValueError("Le mode d'amélioration doit être 'detailed' ou 'json'.")

    cleaned = clean_generated_text(raw_text)
    analysis = ""
    analysis_match = re.search(
        r"<analysis>\s*(.*?)\s*</analysis>",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if analysis_match:
        analysis = clean_generated_text(analysis_match.group(1))

    prompt_match = re.search(
        r"<enhanced_prompt>\s*(.*?)\s*</enhanced_prompt>",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    enhanced = clean_generated_text(prompt_match.group(1)) if prompt_match else cleaned

    if not analysis:
        label_match = re.match(
            r"^\s*(?:ANALYSE|ANALYSIS)\s*:\s*(.*?)(?:\n+\s*(?:PROMPT[^:\n]*|ENHANCED_PROMPT)\s*:|\Z)",
            cleaned,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if label_match:
            analysis = clean_generated_text(label_match.group(1))
            remainder = cleaned[label_match.end():].lstrip()
            if remainder:
                enhanced = remainder

    if normalized_mode == "json":
        value = _extract_json_document(enhanced)
        if value is None:
            return {
                "analysis": analysis,
                "enhanced_prompt": enhanced,
                "mode": normalized_mode,
                "valid_json": False,
            }
        return {
            "analysis": analysis,
            "enhanced_prompt": json.dumps(value, ensure_ascii=False, indent=2),
            "mode": normalized_mode,
            "valid_json": True,
        }

    return {
        "analysis": analysis,
        "enhanced_prompt": enhanced,
        "mode": normalized_mode,
        "valid_json": None,
    }
