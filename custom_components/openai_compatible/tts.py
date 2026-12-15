"""Text-to-speech support for the OpenAI Compatible API integration."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, override

import openai
from propcache.api import cached_property

from homeassistant.components.tts import (
    TextToSpeechCommonOption,
    TextToSpeechEntity,
    TtsAudioType,
    Voice,
)
from homeassistant.const import CONF_MODEL, CONF_PROMPT
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import ConfigEntryAuthFailed, HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import (
    CONF_TTS_SPEED,
    CONF_TTS_VOICE,
    DEFAULT_TTS_SPEED,
    DEFAULT_TTS_VOICE,
    SUPPORTED_LANGUAGES,
)
from .entity import OpenAICompatibleEntity, parse_extra_params

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry

    from . import OpenAICompatibleConfigEntry

PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenAICompatibleConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up TTS entities."""
    for subentry in config_entry.get_subentries_of_type("tts"):
        async_add_entities(
            [OpenAICompatibleTTSEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class OpenAICompatibleTTSEntity(TextToSpeechEntity, OpenAICompatibleEntity):
    """OpenAI-compatible text-to-speech entity."""

    _attr_supported_options = [
        TextToSpeechCommonOption.VOICE,
        TextToSpeechCommonOption.PREFERRED_FORMAT,
    ]
    # The `/models` endpoint does not report per-model languages, so advertise
    # the usual speech model list; the model may speak other languages too.
    _attr_supported_languages = SUPPORTED_LANGUAGES
    # Unused, but required by the base class. The model detects the input language.
    _attr_default_language = "en-US"

    _supported_formats = ["mp3", "opus", "aac", "flac", "wav", "pcm"]

    _attr_has_entity_name = False

    def __init__(
        self, entry: OpenAICompatibleConfigEntry, subentry: ConfigSubentry
    ) -> None:
        """Initialize the entity."""
        super().__init__(entry, subentry)
        self._attr_name = subentry.title
        # The available voices differ per provider, so any voice id is allowed.
        self._supported_voices: list[Voice] = [
            Voice(subentry.data.get(CONF_TTS_VOICE, DEFAULT_TTS_VOICE), "default")
        ]

    @callback
    @override
    def async_get_supported_voices(self, language: str) -> list[Voice]:
        """Return the supported voices (any voice id, provider-specific)."""
        return self._supported_voices

    @cached_property
    @override
    def default_options(self) -> Mapping[str, Any]:
        """Return a mapping with the default options."""
        return {
            TextToSpeechCommonOption.VOICE: self.subentry.data.get(
                CONF_TTS_VOICE, DEFAULT_TTS_VOICE
            ),
            TextToSpeechCommonOption.PREFERRED_FORMAT: "mp3",
        }

    @override
    async def async_get_tts_audio(
        self, message: str, language: str, options: dict[str, Any]
    ) -> TtsAudioType:
        """Generate speech with the `/audio/speech` endpoint."""
        options = {**self.subentry.data, **options}
        model = options.get(CONF_MODEL, "tts-1")

        response_format = options.get(TextToSpeechCommonOption.PREFERRED_FORMAT, "mp3")
        if response_format in ("ogg", "oga"):
            codec: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "opus"
        elif response_format == "raw":
            response_format = codec = "pcm"
        elif response_format not in self._supported_formats:
            response_format = "mp3"
            codec = "mp3"
        else:
            codec = response_format  # type: ignore[assignment]

        try:
            async with self.client.audio.speech.with_streaming_response.create(
                model=model,
                voice=options.get(TextToSpeechCommonOption.VOICE, DEFAULT_TTS_VOICE),
                input=message,
                instructions=options.get(CONF_PROMPT) or None,
                speed=options.get(CONF_TTS_SPEED, DEFAULT_TTS_SPEED),
                response_format=codec,
                extra_body=parse_extra_params(self.subentry.data) or None,
            ) as response:
                response_data = bytearray()
                async for chunk in response.iter_bytes():
                    response_data.extend(chunk)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as err:
            raise ConfigEntryAuthFailed(err) from err
        except openai.OpenAIError as exc:
            raise HomeAssistantError(exc) from exc

        return response_format, bytes(response_data)
