import re

# Each rule returns True if it fires. Keep patterns narrow to protect precision.
RULES = {
    "doxxing_email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    "doxxing_phone": re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"),
    "spam_link": re.compile(r"(bit\.ly|tinyurl\.com|free-?money|click-?here-?now)", re.IGNORECASE),
    "all_caps_shout": re.compile(r"^[A-Z\s!?]{25,}$"),
}

def check_rules(text: str) -> list[str]:
    """Return the names of every rule that fires on this comment."""
    return [name for name, pattern in RULES.items() if pattern.search(text)]
