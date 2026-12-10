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
