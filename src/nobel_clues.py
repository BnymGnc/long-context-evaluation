ANSWER_VARIANTS = ("roentgen", "rœntgen")
NAME_CLUES = ("wilhelm conrad", "wilhelm konrad")
CLUES = {
    "award_year": r"\b1901\b",
    "award_priority": r"\b(?:first|inaugural|earliest)\b.{0,90}\bnobel\b.{0,55}\bphysics\b|\bnobel\b.{0,55}\bphysics\b.{0,80}\b(?:first awarded|first recipient|inaugural laureate)\b",
    "discovery": r"\bx[\s‐‑–-]*ray(?:s|ed)?\b|\bx[\s‐‑–-]*radiation\b|\b(?:cathode rays?|crookes tubes?|radiograph\w*|fluoroscop\w*)\b",
    "biography": r"\b(?:wurzburg|lennep|1845|1923|german.{0,16}physicist)\b",
}
