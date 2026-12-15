"""Base entity and LLM engines for the OpenAI Compatible API integration."""

import base64
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
import json
from json import JSONDecodeError
from mimetypes import guess_file_type
from pathlib import Path
from typing import Any, Literal, cast

import openai
from openai._streaming import AsyncStream
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionChunk,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_message_function_tool_call_param import Function
from openai.types.responses import (
    EasyInputMessageParam,
    FunctionToolParam,
    ResponseCompletedEvent,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseFunctionToolCall,
    ResponseFunctionToolCallParam,
    ResponseIncompleteEvent,
    ResponseInputFileParam,
    ResponseInputImageParam,
    ResponseInputMessageContentListParam,
    ResponseInputParam,
    ResponseInputTextParam,
    ResponseOutputItemAddedEvent,
    ResponseOutputMessage,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseStreamEvent,
    ResponseTextDeltaEvent,
)
from openai.types.responses.response_input_param import FunctionCallOutput
from openai.types.shared_params import FunctionDefinition
from probatio import to_openapi
from yarl import URL

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_MODEL, CONF_URL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, HomeAssistantError
from homeassistant.helpers import device_registry as dr, llm
from homeassistant.helpers.entity import Entity
from homeassistant.helpers.json import json_dumps
from homeassistant.util import slugify
from homeassistant.util.json import json_loads

from . import OpenAICompatibleConfigEntry
from .const import (
    API_STYLE_CHAT,
    API_STYLE_RESPONSES,
    CONF_API_STYLE,
    CONF_EXTRA_PARAMS,
    CONF_MAX_TOKENS,
    CONF_REASONING_EFFORT,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    DOMAIN,
    LOGGER,
)

# Max number of back and forth with the LLM to generate a response
MAX_TOOL_ITERATIONS = 10

# Keys that many OpenAI-compatible providers reject in tool/JSON schemas.
UNSUPPORTED_SCHEMA_KEYS = {"oneOf", "anyOf", "allOf", "enum", "not"}


def parse_extra_params(options: Mapping[str, Any]) -> dict[str, Any]:
    """Parse the optional extra API parameters JSON object from subentry data.

    Providers accept extra top-level request fields (for example Mistral's
    ``expressiveness`` on /v1/audio/speech or ``diarize`` on transcriptions);
    they are forwarded to the SDK as ``extra_body``.
    """
    raw = options.get(CONF_EXTRA_PARAMS)
    if not raw:
        return {}
    try:
        parsed = json_loads(raw)
    except JSONDecodeError as err:
        raise HomeAssistantError("Invalid extra API parameters JSON") from err
    if not isinstance(parsed, dict):
        raise HomeAssistantError("Extra API parameters must be a JSON object")
    return parsed


def _strip_unsupported_schema_keys(schema: dict[str, Any]) -> dict[str, Any]:
    """Remove schema keywords that are not widely supported."""
    return {k: v for k, v in schema.items() if k not in UNSUPPORTED_SCHEMA_KEYS}


def _to_openapi(schema: Any, custom_serializer: Callable[[Any], Any] | None) -> Any:
    """Convert a probatio schema to OpenAPI, tolerating older probatio versions."""
    try:
        return to_openapi(
            schema, custom_serializer=custom_serializer, openapi_version="3.1.0"
        )
    except TypeError:
        return to_openapi(schema, custom_serializer=custom_serializer)


def _format_structured_output(
    schema: Any, llm_api: llm.APIInstance | None
) -> dict[str, Any]:
    """Convert a probatio schema to a JSON schema for structured output."""
    return _to_openapi(
        schema,
        llm_api.custom_serializer if llm_api else llm.selector_serializer,
    )


def _format_tool_chat(
    tool: llm.Tool, custom_serializer: Callable[[Any], Any] | None
) -> ChatCompletionFunctionToolParam:
    """Format a tool for the Chat Completions API."""
    schema = _to_openapi(tool.parameters, custom_serializer)
    schema = _strip_unsupported_schema_keys(schema)

    tool_spec = FunctionDefinition(name=tool.name, parameters=schema)
    if tool.description:
        tool_spec["description"] = tool.description
    return ChatCompletionFunctionToolParam(type="function", function=tool_spec)


def _format_tool_responses(
    tool: llm.Tool, custom_serializer: Callable[[Any], Any] | None
) -> FunctionToolParam:
    """Format a tool for the Responses API."""
    schema = _to_openapi(tool.parameters, custom_serializer)
    schema = _strip_unsupported_schema_keys(schema)
    return FunctionToolParam(
        type="function",
        name=tool.name,
        parameters=schema,
        description=tool.description,
        strict=False,
    )


def _convert_content_to_chat_message(
    content: conversation.Content,
) -> ChatCompletionMessageParam | None:
    """Convert HA chat content to a Chat Completions message."""
    if isinstance(content, conversation.ToolResultContent):
        return ChatCompletionToolMessageParam(
            role="tool",
            tool_call_id=content.tool_call_id,
            content=json_dumps(
                {"data": content.result.data, "error": content.result.error}
            ),
        )

    role: Literal["user", "assistant", "system"] = content.role
    if role == "system" and content.content:
        return ChatCompletionSystemMessageParam(role="system", content=content.content)

    if role == "user" and content.content:
        return ChatCompletionUserMessageParam(role="user", content=content.content)

    if role == "assistant":
        param = ChatCompletionAssistantMessageParam(
            role="assistant",
            content=content.content,
        )
        if isinstance(content, conversation.AssistantContent) and content.tool_calls:
            param["tool_calls"] = [
                ChatCompletionMessageFunctionToolCallParam(
                    type="function",
                    id=tool_call.id,
                    function=Function(
                        arguments=json_dumps(tool_call.tool_args),
                        name=tool_call.tool_name,
                    ),
                )
                for tool_call in content.tool_calls
            ]
        return param
    LOGGER.warning("Could not convert message to Chat Completions API: %s", content)
    return None


def _convert_content_to_param(
    chat_content: Iterable[conversation.Content],
) -> ResponseInputParam:
    """Convert HA chat content to Responses API input items."""
    messages: ResponseInputParam = []
    for content in chat_content:
        if isinstance(content, conversation.ToolResultContent):
            messages.append(
                FunctionCallOutput(
                    type="function_call_output",
                    call_id=content.tool_call_id,
                    output=json_dumps(
                        {
                            "data": content.result.data,
                            "error": content.result.error,
                        }
                    ),
                )
            )
            continue

        if content.content:
            role: Literal["user", "assistant", "developer"] = content.role  # type: ignore[assignment]
            if role == "system":
                role = "developer"
            messages.append(
                EasyInputMessageParam(
                    type="message", role=role, content=content.content
                )
            )

        if isinstance(content, conversation.AssistantContent) and content.tool_calls:
            for tool_call in content.tool_calls:
                messages.append(
                    ResponseFunctionToolCallParam(
                        type="function_call",
                        name=tool_call.tool_name,
                        arguments=json_dumps(tool_call.tool_args),
                        call_id=tool_call.id,
                    )
                )

    return messages


async def _transform_chat_stream(
    chat_log: conversation.ChatLog,
    stream: AsyncStream[ChatCompletionChunk],
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Transform a Chat Completions stream into HA chat log deltas."""
    # Tool call arguments arrive in fragments keyed by their index; they are
    # emitted once the stream ends so the chat log gets complete calls.
    tool_calls: dict[int, dict[str, str]] = {}

    async for chunk in stream:
        if chunk.usage is not None:
            chat_log.async_trace(
                {
                    "stats": {
                        "input_tokens": chunk.usage.prompt_tokens,
                        "output_tokens": chunk.usage.completion_tokens,
                    }
                }
            )
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta.role is not None:
            yield {"role": delta.role}
        if delta.content:
            yield {"content": delta.content}
        if reasoning := getattr(delta, "reasoning_content", None):
            yield {"thinking_content": reasoning}
        for tool_call in delta.tool_calls or []:
            entry = tool_calls.setdefault(
                tool_call.index, {"id": "", "name": "", "arguments": ""}
            )
            if tool_call.id:
                entry["id"] = tool_call.id
            if tool_call.function:
                if tool_call.function.name:
                    entry["name"] += tool_call.function.name
                if tool_call.function.arguments:
                    entry["arguments"] += tool_call.function.arguments

    if tool_calls:
        yield {
            "tool_calls": [
                llm.ToolInput(
                    id=call["id"],
                    tool_name=call["name"],
                    tool_args=json.loads(call["arguments"] or "{}"),
                )
                for call in tool_calls.values()
                if call["id"] and call["name"]
            ]
        }


async def _transform_responses_stream(
    chat_log: conversation.ChatLog,
    stream: AsyncStream[ResponseStreamEvent],
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Transform a Responses API stream into HA chat log deltas."""
    current_tool_call: ResponseFunctionToolCall | None = None

    async for event in stream:
        LOGGER.debug("Received event: %s", event)
        if isinstance(event, ResponseOutputItemAddedEvent):
            if isinstance(event.item, ResponseFunctionToolCall):
                # HA puts tool calls inside the assistant message, so start a
                # new assistant message for them.
                yield {"role": "assistant"}
                current_tool_call = event.item
            elif isinstance(event.item, ResponseOutputMessage):
                yield {"role": "assistant"}
        elif isinstance(event, ResponseTextDeltaEvent):
            if event.delta:
                yield {"content": event.delta}
        elif isinstance(event, ResponseReasoningSummaryTextDeltaEvent):
            yield {"thinking_content": event.delta}
        elif isinstance(event, ResponseFunctionCallArgumentsDeltaEvent):
            if current_tool_call is not None:
                current_tool_call.arguments += event.delta
        elif isinstance(event, ResponseFunctionCallArgumentsDoneEvent):
            if current_tool_call is not None:
                current_tool_call.status = "completed"
                yield {
                    "tool_calls": [
                        llm.ToolInput(
                            id=current_tool_call.call_id,
                            tool_name=current_tool_call.name,
                            tool_args=json.loads(current_tool_call.arguments),
                        )
                    ]
                }
        elif isinstance(event, ResponseCompletedEvent):
            if event.response.usage is not None:
                chat_log.async_trace(
                    {
                        "stats": {
                            "input_tokens": event.response.usage.input_tokens,
                            "output_tokens": event.response.usage.output_tokens,
                        }
                    }
                )
        elif isinstance(event, ResponseIncompleteEvent):
            reason = "unknown reason"
            if (
                event.response.incomplete_details
                and event.response.incomplete_details.reason
            ):
                reason = event.response.incomplete_details.reason
            if reason == "max_output_tokens":
                reason = "max output tokens reached"
            elif reason == "content_filter":
                reason = "content filter triggered"
            raise HomeAssistantError(f"Response incomplete: {reason}")
        elif isinstance(event, ResponseFailedEvent):
            reason = "unknown reason"
            if event.response.error is not None:
                reason = event.response.error.message
            raise HomeAssistantError(f"Response failed: {reason}")
        elif isinstance(event, ResponseErrorEvent):
            raise HomeAssistantError(f"Response error: {event.message}")


def _downgrade_structured_output(model_args: dict[str, Any], key: str) -> bool:
    """Downgrade a structured-output format the provider rejected.

    Returns True when the request should be retried: json_schema becomes
    json_object, json_object is dropped (the prompt already asks for JSON).
    """
    value = model_args.get(key)
    if key == "text":
        fmt = (value or {}).get("format") or {}
    else:
        fmt = value or {}
    if fmt.get("type") == "json_schema":
        if key == "text":
            model_args[key] = {"format": {"type": "json_object"}}
        else:
            model_args[key] = {"type": "json_object"}
        return True
    if fmt.get("type") == "json_object":
        del model_args[key]
        return True
    return False


def _prepare_image_parts(
    files: list[tuple[Path, str | None]],
) -> list[dict[str, Any]]:
    """Encode files as Chat Completions image content parts (images only)."""
    parts: list[dict[str, Any]] = []
    for file_path, mime_type in files:
        if not file_path.exists():
            raise HomeAssistantError(f"`{file_path}` does not exist")
        if mime_type is None:
            mime_type = guess_file_type(file_path)[0]
        if not mime_type or not mime_type.startswith("image/"):
            raise HomeAssistantError(
                "Only image attachments are supported with the Chat Completions "
                f"API, `{file_path}` is not an image"
            )
        base64_file = base64.b64encode(file_path.read_bytes()).decode("utf-8")
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{base64_file}"},
            }
        )
    return parts


async def async_prepare_files_for_prompt(
    hass: HomeAssistant, files: list[tuple[Path, str | None]]
) -> ResponseInputMessageContentListParam:
    """Append image/PDF files to a prompt for the Responses API.

    Caller needs to ensure that the files are allowed.
    """

    def append_files_to_content() -> ResponseInputMessageContentListParam:
        content: ResponseInputMessageContentListParam = []

        for file_path, mime_type in files:
            if not file_path.exists():
                raise HomeAssistantError(f"`{file_path}` does not exist")

            if mime_type is None:
                mime_type = guess_file_type(file_path)[0]

            if not mime_type or not mime_type.startswith(("image/", "application/pdf")):
                raise HomeAssistantError(
                    "Only images and PDF are supported by the Responses API,"
                    f"`{file_path}` is not an image file or PDF"
                )

            base64_file = base64.b64encode(file_path.read_bytes()).decode("utf-8")

            if mime_type.startswith("image/"):
                content.append(
                    ResponseInputImageParam(
                        type="input_image",
                        image_url=f"data:{mime_type};base64,{base64_file}",
                        detail="auto",
                    )
                )
            elif mime_type.startswith("application/pdf"):
                content.append(
                    ResponseInputFileParam(
                        type="input_file",
                        filename=str(file_path),
                        file_data=f"data:{mime_type};base64,{base64_file}",
                    )
                )

        return content

    return await hass.async_add_executor_job(append_files_to_content)


class OpenAICompatibleEntity(Entity):
    """Base entity for the OpenAI Compatible API integration."""

    _attr_has_entity_name = True
    _attr_name: str | None = None

    def __init__(
        self, entry: OpenAICompatibleConfigEntry, subentry: ConfigSubentry
    ) -> None:
        """Initialize the entity."""
        self.entry = entry
        self.subentry = subentry
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer=URL(entry.data[CONF_URL]).host or entry.title,
            model=subentry.data.get(CONF_MODEL),
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    @property
    def client(self) -> openai.AsyncOpenAI:
        """Return the OpenAI client of the config entry."""
        return self.entry.runtime_data

    @property
    def api_style(self) -> str:
        """Return the resolved API style of the config entry."""
        return self.entry.data.get(CONF_API_STYLE, API_STYLE_CHAT)

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        structure_name: str | None = None,
        structure: Any | None = None,
        max_iterations: int = MAX_TOOL_ITERATIONS,
    ) -> None:
        """Generate an answer for the chat log using the configured API style."""
        if self.api_style == API_STYLE_RESPONSES:
            await self._async_handle_chat_log_responses(
                chat_log, structure_name, structure, max_iterations
            )
        else:
            await self._async_handle_chat_log_chat(
                chat_log, structure_name, structure, max_iterations
            )

    def _base_model_args(self) -> dict[str, Any]:
        """Return model arguments shared by both API styles."""
        options = self.subentry.data
        args: dict[str, Any] = {"model": options[CONF_MODEL]}
        if (max_tokens := options.get(CONF_MAX_TOKENS)) is not None:
            args[
                "max_tokens"
                if self.api_style == API_STYLE_CHAT
                else "max_output_tokens"
            ] = int(max_tokens)
        if (temperature := options.get(CONF_TEMPERATURE)) is not None:
            args["temperature"] = temperature
        if (top_p := options.get(CONF_TOP_P)) is not None:
            args["top_p"] = top_p
        if (
            self.api_style == API_STYLE_RESPONSES
            and (effort := options.get(CONF_REASONING_EFFORT)) is not None
        ):
            args["reasoning"] = {"effort": effort}
        if extra := parse_extra_params(options):
            args["extra_body"] = extra
        return args

    def _structured_output_format(
        self, structure_name: str, structure: Any, llm_api: llm.APIInstance | None
    ) -> dict[str, Any]:
        """Build a JSON-schema response format that providers widely accept."""
        return {
            "type": "json_schema",
            "json_schema": {
                "name": slugify(structure_name),
                "schema": _format_structured_output(structure, llm_api),
                # strict=False keeps the schema compatible with providers that
                # do not implement OpenAI's strict structured output subset.
                "strict": False,
            },
        }

    async def _async_handle_chat_log_chat(
        self,
        chat_log: conversation.ChatLog,
        structure_name: str | None,
        structure: Any | None,
        max_iterations: int,
    ) -> None:
        """Generate an answer with the Chat Completions API (streaming)."""
        model_args: dict[str, Any] = {
            **self._base_model_args(),
            "messages": [
                m
                for content in chat_log.content
                if (m := _convert_content_to_chat_message(content))
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "user": chat_log.conversation_id,
        }

        tools: list[ChatCompletionFunctionToolParam] | None = None
        if chat_log.llm_api:
            tools = [
                _format_tool_chat(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ]
        if tools:
            model_args["tools"] = tools

        # Handle attachments by adding them to the last user message
        last_content = chat_log.content[-1]
        if last_content.role == "user" and last_content.attachments:
            files = await self.hass.async_add_executor_job(
                _prepare_image_parts,
                [(a.path, a.mime_type) for a in last_content.attachments],
            )
            last_message = model_args["messages"][-1]
            text = last_message.get("content")
            last_message["content"] = [
                {"type": "text", "text": text if isinstance(text, str) else ""},
                *files,
            ]

        if structure and structure_name:
            model_args["response_format"] = self._structured_output_format(
                structure_name, structure, chat_log.llm_api
            )

        client = self.client

        # To prevent infinite loops, we limit the number of iterations
        for _iteration in range(max_iterations):
            try:
                stream = await client.chat.completions.create(**model_args)
                content_stream = chat_log.async_add_delta_content_stream(
                    self.entity_id,
                    _transform_chat_stream(chat_log, stream),
                )
                model_args["messages"].extend(
                    m
                    for content in [c async for c in content_stream]
                    if (m := _convert_content_to_chat_message(content))
                )
            except (openai.AuthenticationError, openai.PermissionDeniedError) as err:
                raise ConfigEntryAuthFailed(err) from err
            except openai.BadRequestError as err:
                if _downgrade_structured_output(model_args, "response_format"):
                    continue  # retry with a simpler response format
                LOGGER.error("Bad request to the API: %s", err)
                raise HomeAssistantError("Error talking to the API") from err
            except openai.RateLimitError as err:
                LOGGER.error("Rate limited by the API: %s", err)
                raise HomeAssistantError("Rate limited or insufficient funds") from err
            except openai.OpenAIError as err:
                LOGGER.error("Error talking to the API: %s", err)
                raise HomeAssistantError("Error talking to the API") from err

            if not chat_log.unresponded_tool_results:
                break
        else:
            LOGGER.warning(
                "Stopped after %s tool iterations with unresolved tool calls",
                max_iterations,
            )

    async def _async_handle_chat_log_responses(
        self,
        chat_log: conversation.ChatLog,
        structure_name: str | None,
        structure: Any | None,
        max_iterations: int,
    ) -> None:
        """Generate an answer with the Responses API (streaming)."""
        model_args: dict[str, Any] = {
            **self._base_model_args(),
            "input": _convert_content_to_param(chat_log.content),
            "stream": True,
        }

        tools: list[FunctionToolParam] | None = None
        if chat_log.llm_api:
            tools = [
                _format_tool_responses(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ]
        if tools:
            model_args["tools"] = tools

        # Handle attachments by adding them to the last user message
        last_content = chat_log.content[-1]
        if last_content.role == "user" and last_content.attachments:
            files = await async_prepare_files_for_prompt(
                self.hass,
                [(a.path, a.mime_type) for a in last_content.attachments],
            )
            last_message = model_args["input"][-1]
            assert (
                last_message["type"] == "message"
                and last_message["role"] == "user"
                and isinstance(last_message["content"], str)
            )
            last_message["content"] = cast(
                Any,
                [
                    ResponseInputTextParam(
                        type="input_text", text=last_message["content"]
                    ),
                    *files,
                ],
            )

        if structure and structure_name:
            model_args["text"] = {
                "format": self._structured_output_format(
                    structure_name, structure, chat_log.llm_api
                )
            }

        client = self.client

        # To prevent infinite loops, we limit the number of iterations
        for _iteration in range(max_iterations):
            try:
                stream = await client.responses.create(**model_args)
                content_stream = chat_log.async_add_delta_content_stream(
                    self.entity_id,
                    _transform_responses_stream(chat_log, stream),
                )
                model_args["input"].extend(
                    _convert_content_to_param(
                        [content async for content in content_stream]
                    )
                )
            except (openai.AuthenticationError, openai.PermissionDeniedError) as err:
                raise ConfigEntryAuthFailed(err) from err
            except openai.BadRequestError as err:
                if _downgrade_structured_output(model_args, "text"):
                    continue  # retry with a simpler text format
                LOGGER.error("Bad request to the API: %s", err)
                raise HomeAssistantError("Error talking to the API") from err
            except openai.RateLimitError as err:
                LOGGER.error("Rate limited by the API: %s", err)
                raise HomeAssistantError("Rate limited or insufficient funds") from err
            except openai.OpenAIError as err:
                LOGGER.error("Error talking to the API: %s", err)
                raise HomeAssistantError("Error talking to the API") from err

            if not chat_log.unresponded_tool_results:
                break
        else:
            LOGGER.warning(
                "Stopped after %s tool iterations with unresolved tool calls",
                max_iterations,
            )
