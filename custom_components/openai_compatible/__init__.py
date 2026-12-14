"""The OpenAI Compatible API integration."""

from collections.abc import Mapping
from typing import Any

import openai

# The client imports its resources lazily on first use, which would happen
# inside the event loop. Import them with the integration instead.
from openai.resources.audio import AsyncAudio  # noqa: F401
from openai.resources.chat import AsyncChat  # noqa: F401
from openai.resources.images import AsyncImages  # noqa: F401
from openai.resources.responses import AsyncResponses  # noqa: F401

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY, CONF_URL, Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.helpers.httpx_client import get_async_client

from .const import (
    API_STYLE_AUTO,
    API_STYLE_CHAT,
    API_STYLE_RESPONSES,
    CONF_API_STYLE,
    PLACEHOLDER_API_KEY,
)

PLATFORMS = [Platform.AI_TASK, Platform.CONVERSATION, Platform.STT, Platform.TTS]

type OpenAICompatibleConfigEntry = ConfigEntry[openai.AsyncOpenAI]

# Model name used for capability probes. A request with an unknown model is
# rejected before any tokens are billed.
PROBE_MODEL = "__homeassistant_probe__"


def create_client(hass: HomeAssistant, data: Mapping[str, Any]) -> openai.AsyncOpenAI:
    """Create the AsyncOpenAI client used by this integration."""
    return openai.AsyncOpenAI(
        base_url=data[CONF_URL],
        api_key=data.get(CONF_API_KEY) or PLACEHOLDER_API_KEY,
        http_client=get_async_client(hass),
    )


async def async_get_models(client: openai.AsyncOpenAI) -> list[str]:
    """Fetch the available model ids from the `/models` endpoint.

    Raises `openai.NotFoundError` when the provider does not implement it.
    """
    return [model.id async for model in client.with_options(timeout=10.0).models.list()]


async def async_get_model_capabilities(
    client: openai.AsyncOpenAI,
) -> dict[str, set[str]]:
    """Fetch model ids mapped to their reported capabilities.

    The standard `/models` response only has ids; providers like Mistral add
    a `capabilities` object. Models without capability info map to an empty
    set. Raises `openai.NotFoundError` when the provider has no `/models`.
    """
    page = await client.with_options(timeout=10.0).models.list()
    result: dict[str, set[str]] = {}
    for model in page.data:
        caps = getattr(model, "capabilities", None)
        if isinstance(caps, dict):
            items = caps.items()
        elif caps is not None and hasattr(caps, "model_dump"):
            items = caps.model_dump().items()
        else:
            items = ()
        result[model.id] = {
            str(key).lower()
            for key, value in items
            if value is True or (value and not isinstance(value, (dict, list, tuple)))
        }
    return result


async def async_validate_client(client: openai.AsyncOpenAI) -> None:
    """Check that the endpoint is reachable and the credentials are accepted.

    Prefers `/models`; providers without it are probed with a chat completion
    for an unknown model, which is rejected with a client error (400/404/422)
    when the key is valid and with 401/403 when it is not.
    """
    try:
        await async_get_models(client)
    except openai.NotFoundError:
        pass
    else:
        return
    try:
        await client.with_options(timeout=10.0).chat.completions.create(
            model=PROBE_MODEL,
            messages=[{"role": "user", "content": "ping"}],
            extra_body={"__homeassistant_probe__": True},
        )
    except (
        openai.BadRequestError,
        openai.NotFoundError,
        openai.UnprocessableEntityError,
    ):
        # The chat completions route exists and rejected the probe model.
        return


async def async_detect_api_style(client: openai.AsyncOpenAI) -> str:
    """Detect whether the provider implements the Responses API.

    Probes `/responses` with an unknown model: a 404 means the route does not
    exist (Chat Completions only), a 400/422 means it does.
    """
    try:
        await client.with_options(timeout=10.0).responses.create(
            model=PROBE_MODEL,
            input="ping",
            max_output_tokens=1,
        )
    except openai.NotFoundError:
        return API_STYLE_CHAT
    except openai.BadRequestError, openai.UnprocessableEntityError:
        return API_STYLE_RESPONSES
    except openai.APIStatusError as err:
        if err.status_code == 404:
            return API_STYLE_CHAT
        if err.status_code in (400, 422):
            return API_STYLE_RESPONSES
        raise
    # A 200 with a probe model should not happen, but if it does the Responses
    # API is clearly implemented.
    return API_STYLE_RESPONSES


async def async_validate_responses_support(client: openai.AsyncOpenAI) -> None:
    """Raise `openai.NotFoundError` when the provider has no Responses API."""
    try:
        await client.with_options(timeout=10.0).responses.create(
            model=PROBE_MODEL,
            input="ping",
            max_output_tokens=1,
        )
    except openai.BadRequestError, openai.UnprocessableEntityError:
        return
    except openai.APIStatusError as err:
        if err.status_code in (400, 422):
            return
        raise


async def async_setup_entry(
    hass: HomeAssistant, entry: OpenAICompatibleConfigEntry
) -> None:
    """Set up an OpenAI-compatible endpoint from a config entry."""
    client = create_client(hass, entry.data)

    # Cache current platform data which gets added to each request
    # (caching done by library)
    _ = await hass.async_add_executor_job(client.platform_headers)

    try:
        await async_validate_client(client)
        if entry.data.get(CONF_API_STYLE, API_STYLE_AUTO) == API_STYLE_AUTO:
            # Persist the detected style so entities don't have to re-probe.
            style = await async_detect_api_style(client)
            hass.config_entries.async_update_entry(
                entry, data={**entry.data, CONF_API_STYLE: style}
            )
    except (openai.AuthenticationError, openai.PermissionDeniedError) as err:
        raise ConfigEntryAuthFailed(err) from err
    except openai.OpenAIError as err:
        raise ConfigEntryNotReady(err) from err

    entry.runtime_data = client

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    entry.async_on_unload(entry.add_update_listener(_async_update_listener))


async def _async_update_listener(
    hass: HomeAssistant, entry: OpenAICompatibleConfigEntry
) -> None:
    """Reload the entry when its data changes."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(
    hass: HomeAssistant, entry: OpenAICompatibleConfigEntry
) -> None:
    """Unload the integration."""
    await hass.config_entries.async_unload_platforms_or_raise(entry, PLATFORMS)
