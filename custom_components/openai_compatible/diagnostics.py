"""Diagnostics support for the OpenAI Compatible API integration."""

from typing import Any

from homeassistant.components.diagnostics import async_redact_data
from homeassistant.const import CONF_API_KEY, CONF_PROMPT
from homeassistant.core import HomeAssistant

from . import OpenAICompatibleConfigEntry

TO_REDACT = {CONF_API_KEY}
TO_OMIT = {CONF_PROMPT}


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: OpenAICompatibleConfigEntry
) -> dict[str, Any]:
    """Return diagnostics for a config entry."""
    return {
        "entry": {
            "title": entry.title,
            "data": async_redact_data(entry.data, TO_REDACT),
            "state": entry.state.value,
        },
        "subentries": [
            {
                "title": subentry.title,
                "subentry_type": subentry.subentry_type,
                "data": {
                    key: value
                    for key, value in subentry.data.items()
                    if key not in TO_OMIT
                },
            }
            for subentry in entry.subentries.values()
        ],
    }
