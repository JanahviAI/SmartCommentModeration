import os
import json
import hashlib
from pathlib import Path
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
MODEL = "claude-haiku-4-5"
PROMPT_VERSION = "v2"

# Budget guard: the most API calls allowed in one run. Default 0 means no API calls at all.
MAX_CALLS = int(os.getenv("LLM_MAX_CALLS", "0"))
CACHE_FILE = Path("llm/cache.json")
_calls_made = 0
_cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}

PROMPT = """You are a content moderation reviewer. Decide whether the comment below is toxic (insulting, hateful, threatening, or abusive toward a person or group).

Profanity or swearing alone, when it is not aimed at a person or group, is not toxic. Describing a file, product, or topic with a swear word is not toxic.

Reply with JSON only, in this exact form:
{{"label": "toxic" or "not_toxic" or "uncertain", "confidence": 0.0 to 1.0, "reason": "one short sentence"}}

Use "uncertain" when the comment is ambiguous, sarcastic, or depends on context you don't have.

Comment:
\"\"\"{comment}\"\"\""""


def _key(text: str) -> str:
    return hashlib.sha256((PROMPT_VERSION + "\n" + text).encode("utf-8")).hexdigest()

def review(text: str) -> dict:
    """Label one comment. Uses the cache first, then the API within the call limit."""
    global _calls_made
    key = _key(text)

    # Free: already reviewed in an earlier run
    if key in _cache:
        return _cache[key]

    # Free: limit reached, so a human decides
    if _calls_made >= MAX_CALLS:
        return {"label": "uncertain", "confidence": 0.0,
                "reason": "LLM call limit reached; sent to human review"}

    _calls_made += 1
    response = client.messages.create(
        model=MODEL,
        max_tokens=200,
        messages=[{"role": "user", "content": PROMPT.format(comment=text)}],
    )
    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        # Not cached, so a later run can try again
        return {"label": "uncertain", "confidence": 0.0, "reason": "unparseable output"}

    _cache[key] = result
    CACHE_FILE.parent.mkdir(exist_ok=True)
    CACHE_FILE.write_text(json.dumps(_cache, indent=2), encoding="utf-8")
    return result