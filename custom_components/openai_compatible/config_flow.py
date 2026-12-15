"""Config flow for the OpenAI Compatible API integration."""

from collections.abc import Mapping
from json import JSONDecodeError
import logging
from typing import Any, override

import openai
import probatio
from yarl import URL

from homeassistant.config_entries import (
    SOURCE_USER,
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_MODEL,
    CONF_NAME,
    CONF_PROMPT,
    CONF_URL,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.selector import (
    NumberSelector,
    NumberSelectorConfig,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)
from homeassistant.helpers.typing import VolDictType
from homeassistant.util.json import json_loads

from . import (
    OpenAICompatibleConfigEntry,
    async_detect_api_style,
    async_get_model_capabilities,
    async_validate_client,
    async_validate_responses_support,
    create_client,
)
from .const import (
    API_STYLE_AUTO,
    API_STYLE_OPTIONS,
    API_STYLE_RESPONSES,
    CONF_API_STYLE,
    CONF_APPEND_V1,
    CONF_EXTRA_PARAMS,
    CONF_IMAGE_MODEL,
    CONF_MAX_TOKENS,
    CONF_PROVIDER,
    CONF_REASONING_EFFORT,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_TTS_SPEED,
    CONF_TTS_VOICE,
    CUSTOM_PROVIDER_ID,
    DEFAULT_AI_TASK_NAME,
    DEFAULT_CONVERSATION_NAME,
    DEFAULT_EVALUATION_NAME,
    DEFAULT_STT_NAME,
    DEFAULT_TTS_NAME,
    DEFAULT_TTS_SPEED,
    DEFAULT_TTS_VOICE,
    PROVIDERS,
    PROVIDERS_BY_ID,
    REASONING_EFFORT_OPTIONS,
    RECOMMENDED_CONVERSATION_OPTIONS,
    normalize_base_url,
)

_LOGGER = logging.getLogger(__name__)


class CannotConnect(HomeAssistantError):
    """Error to indicate we cannot connect to the endpoint."""


class InvalidAuth(HomeAssistantError):
    """Error to indicate the API key is invalid."""


async def _async_validate(
    hass: HomeAssistant, data: dict[str, Any]
) -> tuple[dict[str, str], str | None]:
    """Validate the connection and resolve the API style.

    Returns a tuple of form errors and the detected/resolved API style (None
    when the style still needs to be resolved but validation failed).
    """
    client = create_client(hass, data)
    try:
        await async_validate_client(client)
    except (openai.AuthenticationError, openai.PermissionDeniedError) as err:
        raise InvalidAuth from err
    except openai.APIConnectionError as err:
        raise CannotConnect from err
    except openai.OpenAIError as err:
        raise CannotConnect from err

    style = data.get(CONF_API_STYLE, API_STYLE_AUTO)
    try:
        if style == API_STYLE_AUTO:
            detected = await async_detect_api_style(client)
        elif style == API_STYLE_RESPONSES:
            await async_validate_responses_support(client)
            detected = style
        else:
            detected = style
    except (openai.AuthenticationError, openai.PermissionDeniedError) as err:
        raise InvalidAuth from err
    except openai.NotFoundError:
        return {"base": "responses_not_supported"}, None
    except openai.APIConnectionError as err:
        raise CannotConnect from err
    except openai.OpenAIError as err:
        raise CannotConnect from err
    else:
        return {}, detected


def _req(key: str, options: Mapping[str, Any]) -> Any:
    """Required schema field, defaulting to the stored value when there is one.

    An explicit ``default=None`` would be validated against the field
    validator (e.g. NumberSelector raises "expected float"), so only pass a
    default when a value is actually stored.
    """
    value = options.get(key)
    if value is None:
        return probatio.Required(key)
    return probatio.Required(key, default=value)


def _opt(key: str, options: Mapping[str, Any]) -> Any:
    """Optional schema field without a default when the value is unset."""
    value = options.get(key)
    if value is None:
        return probatio.Optional(key)
    return probatio.Optional(key, default=value)


class OpenAICompatibleConfigFlow(ConfigFlow, domain="openai_compatible"):
    """Handle the config flow for an OpenAI-compatible endpoint."""

    VERSION = 1

    _provider_id: str = CUSTOM_PROVIDER_ID

    @classmethod
    @callback
    @override
    def async_get_supported_subentry_types(
        cls, config_entry: OpenAICompatibleConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return the subentry types supported by this integration."""
        return {
            "conversation": ConversationFlowHandler,
            "ai_task_data": AITaskFlowHandler,
            "ai_task_evaluate": EvaluationFlowHandler,
            "stt": STTFlowHandler,
            "tts": TTSFlowHandler,
        }

    @override
    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Ask which provider/endpoint to connect to."""
        if user_input is not None:
            self._provider_id = user_input[CONF_PROVIDER]
            return await self.async_step_connection()

        return self.async_show_form(
            step_id="user",
            data_schema=probatio.Schema(
                {
                    probatio.Required(
                        CONF_PROVIDER, default=CUSTOM_PROVIDER_ID
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=[
                                SelectOptionDict(
                                    value=provider["id"], label=provider["name"]
                                )
                                for provider in PROVIDERS
                            ],
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    ),
                }
            ),
        )

    async def _async_show_connection_form(
        self,
        step_id: str,
        user_input: dict[str, Any] | None,
        errors: dict[str, str],
    ) -> ConfigFlowResult:
        """Show the endpoint connection form."""
        provider = PROVIDERS_BY_ID[self._provider_id]
        return self.async_show_form(
            step_id=step_id,
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(
                    {
                        probatio.Required(
                            CONF_URL,
                            description={
                                "suggested_value": provider["base_url"]
                                if not user_input
                                else user_input.get(CONF_URL)
                            },
                        ): TextSelector(TextSelectorConfig(type=TextSelectorType.URL)),
                        probatio.Optional(probatio.Secret(CONF_API_KEY)): TextSelector(
                            TextSelectorConfig(type=TextSelectorType.PASSWORD)
                        ),
                        probatio.Required(
                            CONF_API_STYLE, default=API_STYLE_AUTO
                        ): SelectSelector(
                            SelectSelectorConfig(
                                options=API_STYLE_OPTIONS,
                                translation_key=CONF_API_STYLE,
                                mode=SelectSelectorMode.DROPDOWN,
                            )
                        ),
                        probatio.Required(
                            CONF_APPEND_V1, default=provider["append_v1"]
                        ): bool,
                    }
                ),
                user_input,
            ),
            errors=errors,
            description_placeholders={
                "provider": provider["name"],
                "docs_url": provider["docs"]
                or "https://platform.openai.com/docs/api-reference",
            },
        )

    async def async_step_connection(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Ask for the base URL, API key and API style, then validate them."""
        errors: dict[str, str] = {}
        if user_input is not None:
            url = normalize_base_url(user_input[CONF_URL], user_input[CONF_APPEND_V1])
            data = {
                CONF_URL: url,
                CONF_API_STYLE: user_input[CONF_API_STYLE],
                CONF_APPEND_V1: user_input[CONF_APPEND_V1],
            }
            if api_key := user_input.get(CONF_API_KEY):
                data[CONF_API_KEY] = api_key
            self._async_abort_entries_match({CONF_URL: url})
            try:
                errors, style = await _async_validate(self.hass, data)
            except InvalidAuth:
                errors = {"base": "invalid_auth"}
            except CannotConnect:
                errors = {"base": "cannot_connect"}
            except Exception:
                _LOGGER.exception("Unexpected exception")
                errors = {"base": "unknown"}
            else:
                if not errors and style is not None:
                    data[CONF_API_STYLE] = style
                    provider = PROVIDERS_BY_ID[self._provider_id]
                    title = (
                        provider["name"]
                        if self._provider_id != CUSTOM_PROVIDER_ID
                        else (URL(url).host or url)
                    )
                    return self.async_create_entry(title=title, data=data)

        return await self._async_show_connection_form("connection", user_input, errors)

    async def async_step_reauth(
        self, entry_data: Mapping[str, Any]
    ) -> ConfigFlowResult:
        """Perform reauth upon an API authentication error."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Dialog that informs the user that reauth is required."""
        errors: dict[str, str] = {}
        entry = self._get_reauth_entry()
        if user_input is not None:
            data = {**entry.data, CONF_API_KEY: user_input[CONF_API_KEY]}
            try:
                errors, _style = await _async_validate(self.hass, data)
            except InvalidAuth:
                errors = {"base": "invalid_auth"}
            except CannotConnect:
                errors = {"base": "cannot_connect"}
            except Exception:
                _LOGGER.exception("Unexpected exception")
                errors = {"base": "unknown"}
            else:
                if not errors:
                    return self.async_update_reload_and_abort(
                        entry, data_updates={CONF_API_KEY: user_input[CONF_API_KEY]}
                    )
        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=probatio.Schema(
                {probatio.Required(probatio.Secret(CONF_API_KEY)): str}
            ),
            errors=errors,
            description_placeholders={"url": entry.data[CONF_URL]},
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle reconfiguration of the endpoint."""
        entry = self._get_reconfigure_entry()
        errors: dict[str, str] = {}
        if user_input is not None:
            url = normalize_base_url(user_input[CONF_URL], user_input[CONF_APPEND_V1])
            data = {
                CONF_URL: url,
                CONF_API_STYLE: user_input[CONF_API_STYLE],
                CONF_APPEND_V1: user_input[CONF_APPEND_V1],
            }
            if api_key := user_input.get(CONF_API_KEY):
                data[CONF_API_KEY] = api_key
            self._async_abort_entries_match({CONF_URL: url})
            try:
                errors, style = await _async_validate(self.hass, data)
            except InvalidAuth:
                errors = {"base": "invalid_auth"}
            except CannotConnect:
                errors = {"base": "cannot_connect"}
            except Exception:
                _LOGGER.exception("Unexpected exception")
                errors = {"base": "unknown"}
            else:
                if not errors and style is not None:
                    data[CONF_API_STYLE] = style
                    return self.async_update_reload_and_abort(entry, data_updates=data)

        self._provider_id = CUSTOM_PROVIDER_ID
        return await self._async_show_connection_form(
            "reconfigure", user_input or dict(entry.data), errors
        )


# Capability keys (as reported in /models `capabilities` or LiteLLM's
# /model/info `mode`) used to filter the model dropdown per service type.
CHAT_CAPABILITY_HINTS = frozenset({"completion_chat", "chat", "text", "responses"})
STT_CAPABILITY_HINTS = frozenset({"audio_transcription", "transcription", "stt"})
TTS_CAPABILITY_HINTS = frozenset({"audio_speech", "speech", "tts"})
IMAGE_CAPABILITY_HINTS = frozenset({"image_generation", "image", "images"})


def _matches_capability(capabilities: set[str], hints: frozenset[str]) -> bool:
    """Return if a capability key set matches any hint (exact or substring)."""
    # Realtime/streaming models (e.g. audio_transcription_realtime) are for
    # live WebSocket APIs; Home Assistant transcribes batch audio, so they are
    # not useful for STT.
    if any("transcription" in hint for hint in hints) and any(
        "realtime" in cap for cap in capabilities
    ):
        return False
    return any(hint in capabilities for hint in hints) or any(
        hint in cap for cap in capabilities for hint in hints
    )


def filter_models_by_capability(
    entries: list[tuple[str, set[str]]], hints: frozenset[str]
) -> list[str]:
    """Filter model ids by capability hints.

    When the provider reports no capabilities at all, all models are kept;
    models with unknown (empty) capabilities are always kept.
    """
    if not any(caps for _model_id, caps in entries):
        return [model_id for model_id, _caps in entries]
    return [
        model_id
        for model_id, caps in entries
        if not caps or _matches_capability(caps, hints)
    ]


class SubentryFlowHandler(ConfigSubentryFlow):
    """Base flow for managing OpenAI-compatible service subentries."""

    options: dict[str, Any]
    models: list[str]
    capability_hints: frozenset[str] = frozenset()
    _raw_entries: list[tuple[str, set[str]]]

    def __init__(self) -> None:
        """Initialize the subentry flow."""
        self.models = []
        self._raw_entries = []

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == SOURCE_USER

    async def _fetch_models(self) -> None:
        """Fetch the model list from the endpoint, filtered by capability."""
        entry = self._get_entry()
        client = entry.runtime_data
        try:
            entries = list((await async_get_model_capabilities(client)).items())
        except openai.NotFoundError:
            # The provider does not implement /models; allow free-text models.
            self.models = []
            return
        except (openai.AuthenticationError, openai.PermissionDeniedError) as err:
            raise InvalidAuth from err
        except openai.OpenAIError as err:
            raise CannotConnect from err

        if not any(caps for _model_id, caps in entries):
            # LiteLLM-style proxies expose per-model modes via /model/info
            try:
                info = await client.with_options(timeout=10.0).get(
                    "/model/info", cast_to=dict[str, Any]
                )
            except openai.OpenAIError:
                info = None
            if info:
                modes: dict[str, set[str]] = {}
                for deployment in info.get("data", []):
                    mode = (deployment.get("model_info") or {}).get("mode")
                    modes.setdefault(deployment.get("model_name"), set()).add(
                        str(mode).lower() if mode else ""
                    )
                if any(modes.values()):
                    entries = [
                        (model_id, caps or modes.get(model_id, set()))
                        for model_id, caps in entries
                    ]

        self._raw_entries = entries
        self.models = filter_models_by_capability(entries, self.capability_hints)

    def _model_field(
        self, key: str = CONF_MODEL, hints: frozenset[str] | None = None
    ) -> Any:
        """Return a model selector, falling back to free text without /models."""
        models = self.models
        if hints is not None and hints is not self.capability_hints:
            # A different filter than the flow default (e.g. the image model
            # field of an AI task): re-filter from the unfiltered list.
            models = self._all_models_filtered(hints)
        if models:
            return SelectSelector(
                SelectSelectorConfig(
                    options=[
                        SelectOptionDict(value=model, label=model) for model in models
                    ],
                    custom_value=True,
                    mode=SelectSelectorMode.DROPDOWN,
                    sort=True,
                )
            )
        return TextSelector(TextSelectorConfig(type=TextSelectorType.TEXT))

    def _all_models_filtered(self, hints: frozenset[str]) -> list[str]:
        """Filter the raw model list with different hints (kept from fetch)."""
        return filter_models_by_capability(self._raw_entries, hints)

    async def _async_abort_on_fetch_error(self) -> SubentryFlowResult | None:
        """Fetch models and abort the flow on connection/auth errors."""
        try:
            await self._fetch_models()
        except InvalidAuth:
            return self.async_abort(reason="invalid_auth")
        except CannotConnect:
            return self.async_abort(reason="cannot_connect")
        except Exception:
            _LOGGER.exception("Unexpected exception")
            return self.async_abort(reason="unknown")
        return None

    def _hass_apis(self) -> list[SelectOptionDict]:
        """Return the available Home Assistant LLM APIs."""
        return [
            SelectOptionDict(label=api.name, value=api.id)
            for api in llm.async_get_apis(self.hass)
        ]

    def _clean_user_input(self, user_input: dict[str, Any]) -> dict[str, Any]:
        """Drop empty optional fields."""
        return {k: v for k, v in user_input.items() if v not in (None, "")}

    def _validate_extra_params(self, user_input: dict[str, Any]) -> dict[str, str]:
        """Validate the optional extra-params JSON object field."""
        raw = user_input.get(CONF_EXTRA_PARAMS)
        if not raw:
            return {}
        try:
            parsed = json_loads(raw)
        except JSONDecodeError:
            return {CONF_EXTRA_PARAMS: "invalid_json"}
        if not isinstance(parsed, dict):
            return {CONF_EXTRA_PARAMS: "invalid_json"}
        return {}

    @staticmethod
    def _extra_params_field(options: Mapping[str, Any]) -> Any:
        """Return the extra-params JSON field for a subentry form."""
        return TextSelector(
            TextSelectorConfig(multiline=True, type=TextSelectorType.TEXT)
        )

    def _finish(
        self, user_input: dict[str, Any], default_name: str
    ) -> SubentryFlowResult:
        """Create or update the subentry."""
        user_input = self._clean_user_input(user_input)
        if self._is_new:
            return self.async_create_entry(
                title=user_input.pop(CONF_NAME, default_name),
                data=user_input,
            )
        return self.async_update_and_abort(
            self._get_entry(),
            self._get_reconfigure_subentry(),
            data=user_input,
        )


class ConversationFlowHandler(SubentryFlowHandler):
    """Flow for managing conversation agent subentries."""

    capability_hints = CHAT_CAPABILITY_HINTS

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a conversation agent."""
        self.options = RECOMMENDED_CONVERSATION_OPTIONS.copy()
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure a conversation agent."""
        self.options = self._get_reconfigure_subentry().data.copy()
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage conversation agent options."""
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        errors: dict[str, str] = {}
        if user_input is not None:
            errors = self._validate_extra_params(user_input)
            if not errors:
                return self._finish(user_input, DEFAULT_CONVERSATION_NAME)

        if abort := await self._async_abort_on_fetch_error():
            return abort

        options = self.options
        hass_apis = self._hass_apis()
        if suggested := options.get(CONF_LLM_HASS_API):
            valid = {api["value"] for api in hass_apis}
            options[CONF_LLM_HASS_API] = [a for a in suggested if a in valid]

        step_schema: VolDictType = {}
        if self._is_new:
            step_schema[
                probatio.Required(CONF_NAME, default=DEFAULT_CONVERSATION_NAME)
            ] = str
        step_schema.update(
            {
                _req(CONF_MODEL, options): self._model_field(),
                probatio.Optional(
                    CONF_PROMPT,
                    description={
                        "suggested_value": options.get(
                            CONF_PROMPT, RECOMMENDED_CONVERSATION_OPTIONS[CONF_PROMPT]
                        )
                    },
                ): TemplateSelector(),
                probatio.Optional(
                    CONF_LLM_HASS_API,
                    default=options.get(
                        CONF_LLM_HASS_API,
                        RECOMMENDED_CONVERSATION_OPTIONS[CONF_LLM_HASS_API],
                    ),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=hass_apis, multiple=True, mode=SelectSelectorMode.LIST
                    )
                ),
                # int validator (not NumberSelector) so the value stays an int
                _opt(CONF_MAX_TOKENS, options): int,
                _opt(CONF_TEMPERATURE, options): NumberSelector(
                    NumberSelectorConfig(min=0, max=2, step=0.05)
                ),
                _opt(CONF_TOP_P, options): NumberSelector(
                    NumberSelectorConfig(min=0, max=1, step=0.05)
                ),
                _opt(CONF_REASONING_EFFORT, options): SelectSelector(
                    SelectSelectorConfig(
                        options=REASONING_EFFORT_OPTIONS,
                        translation_key=CONF_REASONING_EFFORT,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                _opt(CONF_EXTRA_PARAMS, options): self._extra_params_field(options),
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(step_schema), options
            ),
            errors=errors,
        )


class AITaskFlowHandler(SubentryFlowHandler):
    """Flow for managing AI task subentries (generate data / image)."""

    capability_hints = CHAT_CAPABILITY_HINTS

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add an AI task."""
        self.options = {}
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure an AI task."""
        self.options = self._get_reconfigure_subentry().data.copy()
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage AI task options."""
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        errors: dict[str, str] = {}
        if user_input is not None:
            errors = self._validate_extra_params(user_input)
            if not errors:
                return self._finish(user_input, DEFAULT_AI_TASK_NAME)

        if abort := await self._async_abort_on_fetch_error():
            return abort

        options = self.options
        step_schema: VolDictType = {}
        if self._is_new:
            step_schema[probatio.Required(CONF_NAME, default=DEFAULT_AI_TASK_NAME)] = (
                str
            )
        step_schema.update(
            {
                _req(CONF_MODEL, options): self._model_field(),
                _opt(CONF_IMAGE_MODEL, options): self._model_field(
                    CONF_IMAGE_MODEL, hints=IMAGE_CAPABILITY_HINTS
                ),
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(step_schema), options
            ),
            errors=errors,
        )


class EvaluationFlowHandler(SubentryFlowHandler):
    """Flow for managing evaluation subentries."""

    capability_hints = CHAT_CAPABILITY_HINTS

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add an evaluation service."""
        self.options = {}
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure an evaluation service."""
        self.options = self._get_reconfigure_subentry().data.copy()
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage evaluation options."""
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        errors: dict[str, str] = {}
        if user_input is not None:
            errors = self._validate_extra_params(user_input)
            if not errors:
                return self._finish(user_input, DEFAULT_EVALUATION_NAME)

        if abort := await self._async_abort_on_fetch_error():
            return abort

        options = self.options
        step_schema: VolDictType = {}
        if self._is_new:
            step_schema[
                probatio.Required(CONF_NAME, default=DEFAULT_EVALUATION_NAME)
            ] = str
        step_schema[_req(CONF_MODEL, options)] = self._model_field()

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(step_schema), options
            ),
            errors=errors,
        )


class STTFlowHandler(SubentryFlowHandler):
    """Flow for managing speech-to-text subentries."""

    capability_hints = STT_CAPABILITY_HINTS

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a speech-to-text service."""
        self.options = {}
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure a speech-to-text service."""
        self.options = self._get_reconfigure_subentry().data.copy()
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage STT options."""
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        errors: dict[str, str] = {}
        if user_input is not None:
            errors = self._validate_extra_params(user_input)
            if not errors:
                return self._finish(user_input, DEFAULT_STT_NAME)

        if abort := await self._async_abort_on_fetch_error():
            return abort

        options = self.options
        step_schema: VolDictType = {}
        if self._is_new:
            step_schema[probatio.Required(CONF_NAME, default=DEFAULT_STT_NAME)] = str
        step_schema.update(
            {
                _req(CONF_MODEL, options): self._model_field(),
                _opt(CONF_PROMPT, options): TextSelector(
                    TextSelectorConfig(multiline=True, type=TextSelectorType.TEXT)
                ),
                _opt(CONF_EXTRA_PARAMS, options): self._extra_params_field(options),
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(step_schema), options
            ),
            errors=errors,
        )


class TTSFlowHandler(SubentryFlowHandler):
    """Flow for managing text-to-speech subentries."""

    capability_hints = TTS_CAPABILITY_HINTS

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Add a text-to-speech service."""
        self.options = {CONF_TTS_VOICE: DEFAULT_TTS_VOICE}
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Reconfigure a text-to-speech service."""
        self.options = self._get_reconfigure_subentry().data.copy()
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage TTS options."""
        if self._get_entry().state is not ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        errors: dict[str, str] = {}
        if user_input is not None:
            errors = self._validate_extra_params(user_input)
            if not errors:
                return self._finish(user_input, DEFAULT_TTS_NAME)

        if abort := await self._async_abort_on_fetch_error():
            return abort

        options = self.options
        step_schema: VolDictType = {}
        if self._is_new:
            step_schema[probatio.Required(CONF_NAME, default=DEFAULT_TTS_NAME)] = str
        step_schema.update(
            {
                _req(CONF_MODEL, options): self._model_field(),
                probatio.Optional(
                    CONF_TTS_VOICE,
                    default=options.get(CONF_TTS_VOICE, DEFAULT_TTS_VOICE),
                ): TextSelector(TextSelectorConfig(type=TextSelectorType.TEXT)),
                probatio.Optional(
                    CONF_TTS_SPEED,
                    default=options.get(CONF_TTS_SPEED, DEFAULT_TTS_SPEED),
                ): NumberSelector(NumberSelectorConfig(min=0.25, max=4.0, step=0.01)),
                _opt(CONF_PROMPT, options): TextSelector(
                    TextSelectorConfig(multiline=True, type=TextSelectorType.TEXT)
                ),
                _opt(CONF_EXTRA_PARAMS, options): self._extra_params_field(options),
            }
        )

        return self.async_show_form(
            step_id="init",
            data_schema=self.add_suggested_values_to_schema(
                probatio.Schema(step_schema), options
            ),
            errors=errors,
        )
