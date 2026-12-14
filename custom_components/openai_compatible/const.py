"""Constants for the OpenAI Compatible API integration."""

import logging
from typing import TypedDict

from yarl import URL

from homeassistant.const import CONF_LLM_HASS_API, CONF_PROMPT
from homeassistant.helpers import llm

DOMAIN = "openai_compatible"
LOGGER = logging.getLogger(__package__)

# Some endpoints (local servers, proxies) run without authentication. The
# OpenAI client requires a non-empty API key, so send a placeholder instead.
PLACEHOLDER_API_KEY = "sk-no-key-required"

CONF_PROVIDER = "provider"
CONF_API_STYLE = "api_style"
CONF_APPEND_V1 = "append_v1"
CONF_IMAGE_MODEL = "image_model"
CONF_MAX_TOKENS = "max_tokens"
CONF_TEMPERATURE = "temperature"
CONF_TOP_P = "top_p"
CONF_REASONING_EFFORT = "reasoning_effort"
CONF_TTS_VOICE = "voice"
CONF_TTS_SPEED = "tts_speed"

# API styles. "auto" is resolved to a concrete style during setup by probing
# the provider (see __init__.py).
API_STYLE_AUTO = "auto"
API_STYLE_CHAT = "chat_completions"
API_STYLE_RESPONSES = "responses"
API_STYLE_OPTIONS = [API_STYLE_AUTO, API_STYLE_CHAT, API_STYLE_RESPONSES]

REASONING_EFFORT_OPTIONS = ["low", "medium", "high"]

DEFAULT_CONVERSATION_NAME = "Conversation"
DEFAULT_AI_TASK_NAME = "AI task"
DEFAULT_EVALUATION_NAME = "Evaluation"
DEFAULT_STT_NAME = "Speech-to-text"
DEFAULT_TTS_NAME = "Text-to-speech"

DEFAULT_TTS_VOICE = "alloy"
DEFAULT_TTS_SPEED = 1.0

DEFAULT_STT_PROMPT = (
    "The following conversation is a smart home user talking to Home Assistant."
)

RECOMMENDED_CONVERSATION_OPTIONS = {
    CONF_LLM_HASS_API: [llm.LLM_API_ASSIST],
    CONF_PROMPT: llm.DEFAULT_INSTRUCTIONS_PROMPT,
}

CUSTOM_PROVIDER_ID = "custom"


class Provider(TypedDict):
    """A known OpenAI-compatible provider preset."""

    id: str
    """Stable identifier used as the select option value."""

    name: str
    """Human-readable provider name."""

    base_url: str
    """Default base URL of the OpenAI-compatible API (may be empty for custom)."""

    append_v1: bool
    """Whether `/v1` should be appended to the base URL when missing."""

    docs: str
    """Link to the provider documentation."""


PROVIDERS: list[Provider] = [
    {
        "id": "openai",
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "append_v1": True,
        "docs": "https://platform.openai.com/docs/api-reference",
    },
    {
        "id": "openrouter",
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "append_v1": True,
        "docs": "https://openrouter.ai/docs/api-reference/overview",
    },
    {
        "id": "mistral",
        "name": "Mistral AI (La Plateforme)",
        "base_url": "https://api.mistral.ai/v1",
        "append_v1": True,
        "docs": "https://docs.mistral.ai",
    },
    {
        "id": "hetzner",
        "name": "Hetzner Inference API",
        "base_url": "https://inference.hetzner.com/v1",
        "append_v1": True,
        "docs": "https://docs.hetzner.com/ai/inference-api/",
    },
    {
        "id": "ovhcloud",
        "name": "OVHcloud AI Endpoints",
        "base_url": "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
        "append_v1": True,
        "docs": "https://docs.ovhcloud.com/en/ai-endpoints/",
    },
    {
        "id": "groq",
        "name": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "append_v1": True,
        "docs": "https://console.groq.com/docs/openai",
    },
    {
        "id": "cerebras",
        "name": "Cerebras",
        "base_url": "https://api.cerebras.ai/v1",
        "append_v1": True,
        "docs": "https://inference-docs.cerebras.ai",
    },
    {
        "id": "together",
        "name": "Together AI",
        "base_url": "https://api.together.xyz/v1",
        "append_v1": True,
        "docs": "https://docs.together.ai/docs/openai-api-compatibility",
    },
    {
        "id": "fireworks",
        "name": "Fireworks AI",
        "base_url": "https://api.fireworks.ai/inference/v1",
        "append_v1": True,
        "docs": "https://docs.fireworks.ai/tools-sdks/openai-compatibility",
    },
    {
        "id": "xai",
        "name": "xAI (Grok)",
        "base_url": "https://api.x.ai/v1",
        "append_v1": True,
        "docs": "https://docs.x.ai/docs/api-reference",
    },
    {
        "id": "deepseek",
        "name": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "append_v1": True,
        "docs": "https://api-docs.deepseek.com",
    },
    {
        "id": "perplexity",
        "name": "Perplexity",
        "base_url": "https://api.perplexity.ai",
        "append_v1": False,
        "docs": "https://docs.perplexity.ai",
    },
    {
        "id": "scaleway",
        "name": "Scaleway Generative APIs",
        "base_url": "https://api.scaleway.ai/v1",
        "append_v1": True,
        "docs": "https://www.scaleway.com/en/docs/generative-apis/",
    },
    {
        "id": "ollama",
        "name": "Ollama (local)",
        "base_url": "http://localhost:11434/v1",
        "append_v1": True,
        "docs": "https://docs.ollama.com/api/openai-compatibility",
    },
    {
        "id": "lmstudio",
        "name": "LM Studio (local)",
        "base_url": "http://localhost:1234/v1",
        "append_v1": True,
        "docs": "https://lmstudio.ai/docs/api-reference/openai-compatibility",
    },
    {
        "id": "vllm",
        "name": "vLLM (self-hosted)",
        "base_url": "http://localhost:8000/v1",
        "append_v1": True,
        "docs": "https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html",
    },
    {
        "id": "litellm",
        "name": "LiteLLM proxy",
        "base_url": "http://localhost:4000/v1",
        "append_v1": True,
        "docs": "https://docs.litellm.ai/docs/simple_proxy",
    },
    {
        "id": CUSTOM_PROVIDER_ID,
        "name": "Custom / other provider",
        "base_url": "",
        "append_v1": True,
        "docs": "",
    },
]

PROVIDERS_BY_ID: dict[str, Provider] = {
    provider["id"]: provider for provider in PROVIDERS
}


def normalize_base_url(url: str, append_v1: bool) -> str:
    """Normalize a user-provided base URL.

    Trims whitespace and trailing slashes and, unless the provider serves its
    API at the root (e.g. Perplexity), appends `/v1` when the path does not
    already end with it.
    """
    parsed = URL(url.strip().rstrip("/"))
    path = parsed.path.rstrip("/")
    if append_v1 and not path.endswith("/v1"):
        path = f"{path}/v1" if path else "/v1"
        parsed = parsed.with_path(path)
    return str(parsed)


# Speech models do not report their languages over the OpenAI-compatible
# `/models` endpoint, so advertise the usual OpenAI speech language list. The
# selected model may still reject a language.
SUPPORTED_LANGUAGES = [
    "af-ZA",  # Afrikaans
    "ar-SA",  # Arabic
    "hy-AM",  # Armenian
    "az-AZ",  # Azerbaijani
    "be-BY",  # Belarusian
    "bs-BA",  # Bosnian
    "bg-BG",  # Bulgarian
    "ca-ES",  # Catalan
    "zh-CN",  # Chinese (Mandarin)
    "hr-HR",  # Croatian
    "cs-CZ",  # Czech
    "da-DK",  # Danish
    "nl-NL",  # Dutch
    "en-US",  # English
    "et-EE",  # Estonian
    "fi-FI",  # Finnish
    "fr-FR",  # French
    "gl-ES",  # Galician
    "de-DE",  # German
    "el-GR",  # Greek
    "he-IL",  # Hebrew
    "hi-IN",  # Hindi
    "hu-HU",  # Hungarian
    "is-IS",  # Icelandic
    "id-ID",  # Indonesian
    "it-IT",  # Italian
    "ja-JP",  # Japanese
    "kn-IN",  # Kannada
    "kk-KZ",  # Kazakh
    "ko-KR",  # Korean
    "lv-LV",  # Latvian
    "lt-LT",  # Lithuanian
    "mk-MK",  # Macedonian
    "ms-MY",  # Malay
    "mr-IN",  # Marathi
    "mi-NZ",  # Maori
    "ne-NP",  # Nepali
    "no-NO",  # Norwegian
    "fa-IR",  # Persian
    "pl-PL",  # Polish
    "pt-PT",  # Portuguese
    "ro-RO",  # Romanian
    "ru-RU",  # Russian
    "sr-RS",  # Serbian
    "sk-SK",  # Slovak
    "sl-SI",  # Slovenian
    "es-ES",  # Spanish
    "sw-KE",  # Swahili
    "sv-SE",  # Swedish
    "fil-PH",  # Tagalog (Filipino)
    "ta-IN",  # Tamil
    "th-TH",  # Thai
    "tr-TR",  # Turkish
    "uk-UA",  # Ukrainian
    "ur-PK",  # Urdu
    "vi-VN",  # Vietnamese
    "cy-GB",  # Welsh
]
