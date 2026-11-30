"""Patient-readable descriptions for PAD-UFES-20 diagnosis labels."""

SUPER_NAMES = {
    "melanocytic": "Melanocytic lesion",
    "keratinocytic": "Keratinocytic lesion",
}

# code: display name, group, label, plain-language description
LESIONS = {
    "ACK": (
        "Actinic keratosis", "keratinocytic", "Actinic keratosis",
        "A rough or scaly spot associated with sun exposure. This dataset label is not an individual diagnosis.",
    ),
    "BCC": (
        "Basal cell carcinoma", "keratinocytic", "Basal cell carcinoma",
        "A keratinocyte skin cancer. The dataset label does not confirm a diagnosis for an individual image.",
    ),
    "MEL": (
        "Melanoma", "melanocytic", "Melanoma",
        "A cancer of pigment-producing cells. Any concerning or changing lesion should be assessed by a clinician.",
    ),
    "NEV": (
        "Nevus (mole)", "melanocytic", "Nevus, unspecified",
        "PAD-UFES-20 uses a broad nevus label and does not specify a nevus subtype.",
    ),
    "SCC": (
        "Squamous cell carcinoma", "keratinocytic", "Squamous cell carcinoma",
        "A keratinocyte skin cancer. The dataset label does not confirm a diagnosis for an individual image.",
    ),
    "SEK": (
        "Seborrheic keratosis", "keratinocytic", "Seborrheic keratosis",
        "A common benign growth that can look waxy or wart-like. The dataset label does not confirm a diagnosis for an individual image.",
    ),
}


def get_lesion_info(code: str) -> dict:
    name, group, main_class, description = LESIONS.get(
        code, (code, "unknown", "unknown", "No class description is available."))
    return {
        "code": code,
        "name": name,
        "superclass": SUPER_NAMES.get(group, group),
        "main_class": main_class,
        "description": description,
        "source": "PAD-UFES-20 diagnosis labels",
    }


def all_lesion_info() -> list[dict]:
    return [get_lesion_info(code) for code in sorted(LESIONS)]
