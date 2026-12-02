"""Reply languages the customer can choose in the app. English is the default; nothing is auto-detected.

Live voice tests showed auto-detection picking the wrong language for an accented English speaker (replies in
Spanish, transcripts in Devanagari), so the language is a setting rather than a guess.
"""

LANGUAGES: dict[str, str] = {"en": "English", "hi": "Hindi", "ne": "Nepali", "es": "Spanish"}
DEFAULT_LANGUAGE = "en"


def language_name(code: str | None) -> str:
    return LANGUAGES.get((code or "").lower(), LANGUAGES[DEFAULT_LANGUAGE])


def normalize(code: str | None) -> str:
    code = (code or "").lower()
    return code if code in LANGUAGES else DEFAULT_LANGUAGE
