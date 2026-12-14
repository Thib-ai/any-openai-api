"""AI task support for the OpenAI Compatible API integration."""

import base64
from collections.abc import Mapping
from json import JSONDecodeError
from typing import TYPE_CHECKING, Any, override

import openai

from homeassistant.components import ai_task, conversation
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.helpers.json import json_dumps
from homeassistant.util.json import json_loads

from .const import API_STYLE_RESPONSES, CONF_API_STYLE, CONF_IMAGE_MODEL, LOGGER
from .entity import OpenAICompatibleEntity

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry

    from . import OpenAICompatibleConfigEntry

PARALLEL_UPDATES = 0

IMAGE_MIME_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")

EVALUATION_SYSTEM_PROMPT = """You are an evaluation engine for Home Assistant.
You are given shared state, optional image attachments, and a set of questions.
Answer every question exactly once.
Respond with a single JSON object of the form {"answers": {<question id>: <answer>, ...}},
no markdown, no explanation. When a JSON schema is provided, follow it exactly."""


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenAICompatibleConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up AI task entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type == "ai_task_data":
            entity: ai_task.AITaskEntity = OpenAICompatibleTaskEntity(
                config_entry, subentry
            )
        elif subentry.subentry_type == "ai_task_evaluate":
            entity = OpenAICompatibleEvaluationEntity(config_entry, subentry)
        else:
            continue
        async_add_entities([entity], config_subentry_id=subentry.subentry_id)


class OpenAICompatibleTaskEntity(ai_task.AITaskEntity, OpenAICompatibleEntity):
    """AI task entity generating data and images."""

    def __init__(
        self, entry: OpenAICompatibleConfigEntry, subentry: ConfigSubentry
    ) -> None:
        """Initialize the entity."""
        super().__init__(entry, subentry)
        self._attr_supported_features = (
            ai_task.AITaskEntityFeature.GENERATE_DATA
            | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
        )
        if subentry.data.get(CONF_IMAGE_MODEL):
            self._attr_supported_features |= ai_task.AITaskEntityFeature.GENERATE_IMAGE

    @override
    async def _async_generate_data(
        self,
        task: ai_task.GenDataTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenDataTaskResult:
        """Handle a generate data task."""
        await self._async_handle_chat_log(
            chat_log, task.name, task.structure, max_iterations=1000
        )

        if not isinstance(chat_log.content[-1], conversation.AssistantContent):
            raise HomeAssistantError(
                "Last content in chat log is not an AssistantContent"
            )

        text = chat_log.content[-1].content or ""

        if not task.structure:
            return ai_task.GenDataTaskResult(
                conversation_id=chat_log.conversation_id,
                data=text,
            )
        try:
            data = json_loads(text)
        except JSONDecodeError as err:
            LOGGER.error(
                "Failed to parse JSON response: %s. Response: %s",
                err,
                text,
            )
            raise HomeAssistantError("Error with structured response") from err

        return ai_task.GenDataTaskResult(
            conversation_id=chat_log.conversation_id,
            data=data,
        )

    @override
    async def _async_generate_image(
        self,
        task: ai_task.GenImageTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenImageTaskResult:
        """Handle a generate image task with the `/images` endpoints."""
        image_model = self.subentry.data.get(CONF_IMAGE_MODEL)
        if not image_model:
            raise HomeAssistantError("No image model configured for this AI task")

        files: list[tuple[str, bytes]] | None = None
        if task.attachments:
            files = await self.hass.async_add_executor_job(
                _read_image_attachments, task.attachments
            )

        client = self.client
        try:
            try:
                response = (
                    await client.images.edit(
                        model=image_model,
                        image=files or [],
                        prompt=task.instructions,
                        response_format="b64_json",
                    )
                    if files
                    else await client.images.generate(
                        model=image_model,
                        prompt=task.instructions,
                        n=1,
                        response_format="b64_json",
                    )
                )
            except openai.BadRequestError:
                # Some providers only return an URL instead of base64 data.
                response = (
                    await client.images.edit(
                        model=image_model, image=files or [], prompt=task.instructions
                    )
                    if files
                    else await client.images.generate(
                        model=image_model, prompt=task.instructions, n=1
                    )
                )
        except (openai.AuthenticationError, openai.PermissionDeniedError) as err:
            raise ConfigEntryAuthFailed(err) from err
        except openai.OpenAIError as err:
            LOGGER.error("Error generating image: %s", err)
            raise HomeAssistantError("Error generating image") from err

        if not response.data:
            raise HomeAssistantError("No image returned")
        image = response.data[0]

        mime_type = "image/png"
        if image.b64_json:
            try:
                image_data = base64.b64decode(image.b64_json)
            except ValueError as err:
                raise HomeAssistantError("Invalid image data returned") from err
        elif image.url:
            async with get_async_client(self.hass).get(image.url) as resp:
                resp.raise_for_status()
                image_data = await resp.aread()
                if content_type := resp.headers.get("content-type"):
                    mime_type = content_type.partition(";")[0].strip()
        else:
            raise HomeAssistantError("No image returned")

        return ai_task.GenImageTaskResult(
            image_data=image_data,
            conversation_id=chat_log.conversation_id,
            mime_type=mime_type,
            model=image_model,
            revised_prompt=image.revised_prompt,
        )


def _read_image_attachments(
    attachments: list[conversation.Attachment],
) -> list[tuple[str, bytes]]:
    """Read image attachments as (filename, bytes) for the images API."""
    files: list[tuple[str, bytes]] = []
    for attachment in attachments:
        mime_type = attachment.mime_type.partition(";")[0].strip().lower()
        if mime_type == "image/jpg":
            mime_type = "image/jpeg"
        if mime_type not in IMAGE_MIME_TYPES:
            raise HomeAssistantError(
                "Only JPEG, PNG, WebP, and GIF image attachments are supported; "
                f"received {attachment.mime_type}"
            )
        if not attachment.path.exists():
            raise HomeAssistantError(f"`{attachment.path}` does not exist")
        files.append((attachment.path.name, attachment.path.read_bytes()))
    return files


def build_evaluation_schema(questions: Mapping[str, Any]) -> dict[str, Any]:
    """Build the JSON schema the model must follow to answer the questions."""
    answer_schemas: dict[str, Any] = {}
    for question_id, question in questions.items():
        if question["type"] == "noul":
            answer_schemas[question_id] = {
                "type": "object",
                "properties": {
                    "type": {"const": "noul"},
                    "noul": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["type", "noul"],
                "additionalProperties": False,
            }
        elif question["type"] == "choice":
            criteria = list(question["criteria"])
            answer_schemas[question_id] = {
                "type": "object",
                "properties": {
                    "type": {"const": "choice"},
                    "choice": {"type": "string", "enum": criteria},
                    "probabilities": {
                        "type": "object",
                        "properties": {
                            option: {"type": "number", "minimum": 0, "maximum": 1}
                            for option in criteria
                        },
                        "required": criteria,
                        "additionalProperties": False,
                    },
                },
                "required": ["type", "choice", "probabilities"],
                "additionalProperties": False,
            }
        else:  # score
            levels = len(question["criteria"])
            answer_schemas[question_id] = {
                "type": "object",
                "properties": {
                    "type": {"const": "score"},
                    "score": {"type": "number", "minimum": 0, "maximum": levels - 1},
                    "probabilities": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0, "maximum": 1},
                        "minItems": levels,
                        "maxItems": levels,
                    },
                },
                "required": ["type", "score", "probabilities"],
                "additionalProperties": False,
            }
    return {
        "type": "object",
        "properties": {
            "answers": {
                "type": "object",
                "properties": answer_schemas,
                "required": list(questions),
                "additionalProperties": False,
            }
        },
        "required": ["answers"],
        "additionalProperties": False,
    }


def build_evaluation_prompt(questions: Mapping[str, Any]) -> str:
    """Build the text describing the questions to the model."""
    lines = ["Answer the following questions.", "", "Questions:"]
    for question_id, question in questions.items():
        lines.append(
            f"- {question_id} ({question['type']}): {question['instructions']}"
        )
        if question["type"] == "choice":
            lines.append("  Options: " + ", ".join(question["criteria"]))
        elif question["type"] == "score":
            lines.append(
                "  Levels (index = score): "
                + ", ".join(f"{i}={d}" for i, d in enumerate(question["criteria"]))
            )
    lines.append(
        'For a \'noul\' question return {"type": "noul", "noul": <probability 0-1>}.'
    )
    lines.append(
        'For a \'choice\' question return {"type": "choice", "choice": <option>, '
        '"probabilities": {<option>: <probability>, ...}} with a probability for '
        "every option."
    )
    lines.append(
        'For a \'score\' question return {"type": "score", "score": <level index>, '
        '"probabilities": [<probability per level>]} with one probability per level, '
        "in level order."
    )
    return "\n".join(lines)


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences some providers wrap around JSON output."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def parse_evaluation_answers(
    payload: Any, questions: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Validate the model's JSON answers against the questions.

    Returns {question_id: answer dict} in the same shape as the schema.
    Raises ValueError/TypeError when the payload does not match the questions.
    """
    if not isinstance(payload, dict):
        raise TypeError("Response is not a JSON object")
    # Some providers ignore the schema and answer with the map directly.
    if isinstance(payload.get("answers"), dict):
        raw_answers = payload["answers"]
    elif set(payload) == set(questions) and all(
        isinstance(v, dict) for v in payload.values()
    ):
        raw_answers = payload
    else:
        raise ValueError("Response does not contain an 'answers' object")
    if not isinstance(raw_answers, dict):
        raise TypeError("Response does not contain an 'answers' object")
    if set(raw_answers) != set(questions):
        raise ValueError("Response answers do not match the questions")

    answers: dict[str, dict[str, Any]] = {}
    for question_id, question in questions.items():
        answer = raw_answers[question_id]
        if not isinstance(answer, dict):
            raise TypeError(f"Answer for {question_id} is not an object")
        qtype = question["type"]
        if qtype == "noul":
            if answer.get("type") != "noul" or not isinstance(
                answer.get("noul"), (int, float)
            ):
                raise ValueError(f"Invalid noul answer for {question_id}")
            noul = float(answer["noul"])
            if not 0 <= noul <= 1:
                raise ValueError(f"Noul probability out of range for {question_id}")
            answers[question_id] = {"type": "noul", "noul": noul}
        elif qtype == "choice":
            choice = answer.get("choice")
            probabilities = answer.get("probabilities")
            if (
                answer.get("type") != "choice"
                or choice not in question["criteria"]
                or not isinstance(probabilities, dict)
                or set(probabilities) != set(question["criteria"])
                or not all(
                    isinstance(p, (int, float)) and 0 <= p <= 1
                    for p in probabilities.values()
                )
            ):
                raise ValueError(f"Invalid choice answer for {question_id}")
            answers[question_id] = {
                "type": "choice",
                "choice": choice,
                "probabilities": {k: float(v) for k, v in probabilities.items()},
            }
        else:  # score
            score = answer.get("score")
            probabilities = answer.get("probabilities")
            levels = len(question["criteria"])
            if (
                answer.get("type") != "score"
                or not isinstance(score, (int, float))
                or not isinstance(probabilities, list)
                or len(probabilities) != levels
                or not all(
                    isinstance(p, (int, float)) and 0 <= p <= 1 for p in probabilities
                )
            ):
                raise ValueError(f"Invalid score answer for {question_id}")
            answers[question_id] = {
                "type": "score",
                "score": float(score),
                "probabilities": [float(p) for p in probabilities],
            }
    return answers


def _read_evaluation_images(
    attachments: list[conversation.Attachment],
) -> list[tuple[str, str]]:
    """Read image attachments as (mime_type, base64) pairs."""
    images: list[tuple[str, str]] = []
    for attachment in attachments:
        mime_type = attachment.mime_type.partition(";")[0].strip().lower()
        if mime_type == "image/jpg":
            mime_type = "image/jpeg"
        if mime_type not in IMAGE_MIME_TYPES:
            raise HomeAssistantError(
                "Only JPEG, PNG, WebP, and GIF image attachments are supported; "
                f"received {attachment.mime_type}"
            )
        if not attachment.path.exists():
            raise HomeAssistantError(f"`{attachment.path}` does not exist")
        encoded = base64.b64encode(attachment.path.read_bytes()).decode("ascii")
        images.append((mime_type, encoded))
    return images


class OpenAICompatibleEvaluationEntity(ai_task.AITaskEntity, OpenAICompatibleEntity):
    """Evaluation entity answering questions with structured output."""

    _attr_supported_features = (
        ai_task.AITaskEntityFeature.EVALUATE
        | ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
    )

    @override
    async def _async_evaluate(
        self, task: ai_task.EvaluationTask
    ) -> ai_task.EvaluationTaskResult:
        """Evaluate the questions with a single structured-output request."""
        model = self.subentry.data[CONF_MODEL]
        schema = build_evaluation_schema(task.questions)
        prompt = build_evaluation_prompt(task.questions)

        state = task.state
        state_text = state if isinstance(state, str) else json_dumps(state)

        images: list[tuple[str, str]] = []
        if task.attachments:
            images = await self.hass.async_add_executor_job(
                _read_evaluation_images, task.attachments
            )

        client = self.client
        use_responses = self.entry.data.get(CONF_API_STYLE) == API_STYLE_RESPONSES

        user_content: Any = prompt
        if state is not None:
            user_content = f"State:\n{state_text}\n\n{user_content}"
        if images:
            if use_responses:
                user_content = [
                    {"type": "input_text", "text": user_content},
                    *[
                        {
                            "type": "input_image",
                            "image_url": f"data:{mime};base64,{encoded}",
                        }
                        for mime, encoded in images
                    ],
                ]
            else:
                user_content = [
                    {"type": "text", "text": user_content},
                    *[
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{encoded}"},
                        }
                        for mime, encoded in images
                    ],
                ]

        json_schema_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "evaluation_answers",
                "schema": schema,
                "strict": False,
            },
        }

        if use_responses:
            input_items: Any = [
                {"role": "system", "content": EVALUATION_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
            # Not every provider implements json_schema on /responses; fall
            # back to json_object and finally to plain prompting.
            for text_format in (
                {"format": json_schema_format},
                {"format": {"type": "json_object"}},
                {},
            ):
                try:
                    response = await client.responses.create(
                        model=model,
                        input=input_items,
                        text=text_format,
                        max_output_tokens=2000,
                    )
                except openai.BadRequestError:
                    continue
                text = response.output_text
                break
            else:
                raise HomeAssistantError("The endpoint rejected the evaluation request")
        else:
            messages: Any = [
                {"role": "system", "content": EVALUATION_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
            for response_format in (json_schema_format, {"type": "json_object"}, None):
                try:
                    kwargs: dict[str, Any] = {
                        "model": model,
                        "messages": messages,
                        "max_tokens": 2000,
                    }
                    if response_format is not None:
                        kwargs["response_format"] = response_format
                    completion = await client.chat.completions.create(**kwargs)
                except openai.BadRequestError:
                    continue
                text = completion.choices[0].message.content or ""
                break
            else:
                raise HomeAssistantError("The endpoint rejected the evaluation request")

        try:
            parsed = parse_evaluation_answers(
                json_loads(_strip_code_fences(text)), task.questions
            )
        except (JSONDecodeError, ValueError, TypeError) as err:
            LOGGER.error(
                "Failed to parse evaluation response: %s. Response: %s", err, text
            )
            raise HomeAssistantError("Error parsing evaluation response") from err

        answers: dict[str, ai_task.EvaluationAnswer] = {}
        for question_id, answer in parsed.items():
            if answer["type"] == "noul":
                answers[question_id] = ai_task.NoulAnswer(noul=answer["noul"])
            elif answer["type"] == "choice":
                answers[question_id] = ai_task.ChoiceAnswer(
                    choice=answer["choice"], probabilities=answer["probabilities"]
                )
            else:
                answers[question_id] = ai_task.ScoreAnswer(
                    score=answer["score"], probabilities=answer["probabilities"]
                )
        return ai_task.EvaluationTaskResult(answers=answers)
