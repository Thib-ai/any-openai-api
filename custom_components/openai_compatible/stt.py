"""Speech-to-text support for the OpenAI Compatible API integration."""

from collections.abc import AsyncIterable
import io
import logging
from typing import TYPE_CHECKING, override
import wave

import openai
from openai import omit

from homeassistant.components import stt
from homeassistant.const import CONF_MODEL, CONF_PROMPT
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import DEFAULT_STT_PROMPT, SUPPORTED_LANGUAGES
from .entity import OpenAICompatibleEntity, parse_extra_params

if TYPE_CHECKING:
    from . import OpenAICompatibleConfigEntry

_LOGGER = logging.getLogger(__name__)

PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenAICompatibleConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up STT entities."""
    for subentry in config_entry.get_subentries_of_type("stt"):
        async_add_entities(
            [OpenAICompatibleSTTEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class OpenAICompatibleSTTEntity(stt.SpeechToTextEntity, OpenAICompatibleEntity):
    """OpenAI-compatible speech-to-text entity."""

    @property
    @override
    def supported_languages(self) -> list[str]:
        """Return a list of supported languages."""
        # The `/models` endpoint does not report per-model languages, so
        # advertise the usual speech model list; the model may reject a language.
        return SUPPORTED_LANGUAGES

    @property
    @override
    def supported_formats(self) -> list[stt.AudioFormats]:
        """Return a list of supported formats."""
        return [stt.AudioFormats.WAV, stt.AudioFormats.OGG]

    @property
    @override
    def supported_codecs(self) -> list[stt.AudioCodecs]:
        """Return a list of supported codecs."""
        return [stt.AudioCodecs.PCM, stt.AudioCodecs.OPUS]

    @property
    @override
    def supported_bit_rates(self) -> list[stt.AudioBitRates]:
        """Return a list of supported bit rates."""
        return [
            stt.AudioBitRates.BITRATE_8,
            stt.AudioBitRates.BITRATE_16,
            stt.AudioBitRates.BITRATE_24,
            stt.AudioBitRates.BITRATE_32,
        ]

    @property
    @override
    def supported_sample_rates(self) -> list[stt.AudioSampleRates]:
        """Return a list of supported sample rates."""
        return [
            stt.AudioSampleRates.SAMPLERATE_8000,
            stt.AudioSampleRates.SAMPLERATE_11000,
            stt.AudioSampleRates.SAMPLERATE_16000,
            stt.AudioSampleRates.SAMPLERATE_18900,
            stt.AudioSampleRates.SAMPLERATE_22000,
            stt.AudioSampleRates.SAMPLERATE_32000,
            stt.AudioSampleRates.SAMPLERATE_37800,
            stt.AudioSampleRates.SAMPLERATE_44100,
            stt.AudioSampleRates.SAMPLERATE_48000,
        ]

    @property
    @override
    def supported_channels(self) -> list[stt.AudioChannels]:
        """Return a list of supported channels."""
        return [stt.AudioChannels.CHANNEL_MONO, stt.AudioChannels.CHANNEL_STEREO]

    @override
    async def async_process_audio_stream(
        self, metadata: stt.SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> stt.SpeechResult:
        """Process an audio stream with the `/audio/transcriptions` endpoint."""
        audio_bytes = bytearray()
        async for chunk in stream:
            audio_bytes.extend(chunk)
        audio_data = bytes(audio_bytes)
        if metadata.format == stt.AudioFormats.WAV:
            # Add missing wav header
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, "wb") as wf:
                wf.setnchannels(metadata.channel.value)
                wf.setsampwidth(metadata.bit_rate.value // 8)
                wf.setframerate(metadata.sample_rate.value)
                wf.writeframes(audio_data)
            audio_data = wav_buffer.getvalue()

        options = self.subentry.data
        model = options.get(CONF_MODEL, "whisper-1")
        language = metadata.language.split("-")[0]
        prompt = options.get(CONF_PROMPT) or DEFAULT_STT_PROMPT

        try:
            response = await self.client.audio.transcriptions.create(
                model=model,
                file=(f"audio.{metadata.format.value}", audio_data),
                response_format="json",
                language=language or omit,
                prompt=prompt or omit,
                extra_body=parse_extra_params(options) or None,
            )
        except (openai.AuthenticationError, openai.PermissionDeniedError) as err:
            raise ConfigEntryAuthFailed(err) from err
        except openai.OpenAIError:
            _LOGGER.exception("Error during STT")
        else:
            if response.text:
                return stt.SpeechResult(
                    response.text,
                    stt.SpeechResultState.SUCCESS,
                )

        return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
