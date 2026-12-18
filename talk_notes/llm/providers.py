"""OpenAI-compatible providers: the `openai` backend and any number of named ones.

`openai` takes its base URL from `--openai-url`, else OPENAI_BASE_URL, else OpenAI's, and its key from
OPENAI_API_KEY. More providers are listed in TALK_NOTES_OPENAI_PROVIDERS as comma-separated
`name=base URL`, e.g. `lemonade=http://localhost:13305/v1,openrouter=https://openrouter.ai/api/v1`; each
name is then a backend of its own (`--llm lemonade`) whose key comes from `<NAME>_API_KEY`
(`LEMONADE_API_KEY`), sent only if set, since local servers need none.
"""

import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from talk_notes.llm.base import LLMError

ENV = "TALK_NOTES_OPENAI_PROVIDERS"
DEFAULT_URL = "https://api.openai.com/v1"
NAME = re.compile(r"[a-z][a-z0-9_-]*")


@dataclass(frozen=True)
class Provider:
    name: str
    url: str
    key_env: str

    @property
    def key(self) -> str | None:
        return os.environ.get(self.key_env) or None

    @property
    def host(self) -> str:
        return urlsplit(self.url).hostname or self.url


def key_env(name: str) -> str:
    """The environment variable holding a provider's API key: `my-server` -> MY_SERVER_API_KEY."""
    return re.sub(r"\W", "_", name).upper() + "_API_KEY"


def openai_provider(url: str | None = None) -> Provider:
    """The `openai` backend's provider."""
    return Provider("openai", (url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_URL).rstrip("/"),
                    "OPENAI_API_KEY")


def named_providers(reserved: set[str] = frozenset()) -> dict[str, Provider]:
    """The providers in TALK_NOTES_OPENAI_PROVIDERS, by name. Raises LLMError for a malformed entry or
    a name that is taken by a built-in backend (`reserved`) or listed twice."""
    providers: dict[str, Provider] = {}
    for entry in re.split(r"[,\s]+", os.environ.get(ENV, "").strip()):
        if not entry:
            continue
        name, sep, url = entry.partition("=")
        name = name.strip().lower()
        if not sep or not NAME.fullmatch(name) or urlsplit(url).scheme not in ("http", "https"):
            raise LLMError(f"{ENV}: {entry!r} must be name=http(s)://base-url, with a name of lowercase "
                           "letters, digits, - or _")
        if name in reserved or name == "openai" or name in providers:
            raise LLMError(f"{ENV}: the name {name!r} is already taken; choose another")
        providers[name] = Provider(name, url.rstrip("/"), key_env(name))
    return providers
