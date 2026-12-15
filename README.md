# OpenAI Compatible API

A generic [Home Assistant](https://www.home-assistant.io/) integration for **any API that is compatible with the OpenAI API** — hosted providers, but also local and self-hosted servers.

Instead of a hardcoded endpoint, you choose the **base URL** when you set the integration up, so one integration covers OpenAI, OpenRouter, Mistral, Hetzner, OVHcloud, Groq, DeepSeek, Perplexity, and local servers like Ollama, LM Studio, vLLM, or a LiteLLM proxy.

It supports everything the built-in OpenAI integration supports:

| Feature | Platform | API endpoint used |
| --- | --- | --- |
| Conversation agents (Assist, LLM API, tool calling) | `conversation` | `/chat/completions` or `/responses` |
| AI tasks: generate structured data | `ai_task` | `/chat/completions` or `/responses` |
| AI tasks: generate images | `ai_task` | `/images/generations` (or `/images/edits`) |
| Evaluation tasks (decision questions) | `ai_task` | structured output over `/chat/completions` or `/responses` |
| Speech-to-text (Assist microphone) | `stt` | `/audio/transcriptions` |
| Text-to-speech | `tts` | `/audio/speech` |

Both the **Chat Completions API** (`/v1/chat/completions`) and the **Responses API** (`/v1/responses`) are supported. During setup you can pick a style explicitly, or leave it on *Automatic*, which probes the endpoint once and remembers the result.

<!-- ha-marketplace:exclude-start -->
## Installation

### Marketplace (Home Assistant 2026.11+)

Open **Settings > Marketplace**, search for **OpenAI Compatible API**, and install it.

### HACS

1. Add this repository as a *custom repository* (category **Integration**) in HACS: `https://github.com/Thib-ai/any-openai-api`
2. Install **OpenAI Compatible API** and restart Home Assistant.

### Manual

Copy `custom_components/openai_compatible/` into your `custom_components/` folder and restart Home Assistant.

### Start the setup

[![Open your Home Assistant instance and start setting up a new integration.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=openai_compatible)

Or go to **Settings > Devices & Services > Add Integration** and search for *OpenAI Compatible API*.
<!-- ha-marketplace:exclude-end -->

## Configuration

1. **Pick a provider** — known providers fill in their base URL automatically; choose *Custom / other provider* for anything else.
2. **Enter the base URL** of the OpenAI-compatible API (for example `https://api.mistral.ai/v1`), an **API key** (optional for local servers), and the **API style** (*Automatic*, *Chat Completions API*, or *Responses API*).
   - *Append /v1* is enabled by default; most providers serve their API under `/v1`. Disable it for providers that serve at the root of the host (for example Perplexity).
3. The integration validates the connection (and detects the API style) before the entry is created.

Each config entry is one endpoint (base URL + credentials). You can add several entries to use different providers at the same time, and you can reconfigure the base URL later from the entry's *Configure* dialog.

### Adding services

After the entry is created, add the services you need on the integration's page (each service is a "subentry" with its own model):

- **Conversation agent** — used by Assist and the `conversation.process` service. Optionally set a prompt, expose Home Assistant APIs (tools), and tune max tokens / temperature / top_p / reasoning effort.
- **AI task** — used by `ai_task.generate_data` and `ai_task.generate_image`. Set an *image model* to enable image generation.
- **Evaluation** — used by `ai_task.evaluate`. Answers questions with structured JSON output.
- **Speech-to-text** — used as the STT provider of an Assist pipeline.
- **Text-to-speech** — used by the `tts.speak` service and Assist responses. Set the provider's voice id, speed, and optional style instructions.

Conversation, STT and TTS subentries also have an **Extra API parameters (JSON)** field: a JSON object of additional top-level request fields that is forwarded to the API as-is (via the SDK's `extra_body`). Use it for provider-specific options, for example Mistral TTS `{"expressiveness": 2}` (accepted range 1.0–5.0) or STT `{"diarize": true, "timestamp_granularities": ["segment"]}`. Unsupported fields may make the provider reject the request.

The model dropdowns are filled from the endpoint's `/models` list, filtered by the capabilities the provider reports (for example Mistral marks `audio_speech` / `audio_transcription` / `completion_chat` per model, so the TTS dropdown only shows speech models). LiteLLM-style proxies are filtered via `/model/info` modes. Providers that report no capabilities show the full list — and you can always enter a custom model id.

## Supported providers

Presets are included for these providers (base URL shown; all except Perplexity are served under `/v1`):

| Provider | Base URL | Chat Completions | Responses API | Audio (STT/TTS) | Images |
| --- | --- | --- | --- | --- | --- |
| OpenAI | `https://api.openai.com/v1` | yes | yes | yes | yes |
| OpenRouter | `https://openrouter.ai/api/v1` | yes | yes | yes | yes (`/api/v1/images`) |
| Mistral La Plateforme | `https://api.mistral.ai/v1` | yes | yes (preview) | yes (Voxtral) | yes |
| Hetzner Inference API | `https://inference.hetzner.com/v1` | yes | yes | no | no |
| OVHcloud AI Endpoints | `https://oai.endpoints.kepler.ai.cloud.ovh.net/v1` | yes | yes (no built-in tools) | catalog | catalog |
| Groq | `https://api.groq.com/openai/v1` | yes | yes | yes | no |
| Cerebras | `https://api.cerebras.ai/v1` | yes | — | no | no |
| Together AI | `https://api.together.xyz/v1` | yes | — | some | yes |
| Fireworks AI | `https://api.fireworks.ai/inference/v1` | yes | — | yes | yes |
| DeepSeek | `https://api.deepseek.com/v1` | yes | no | no | no |
| Perplexity | `https://api.perplexity.ai` (no `/v1`) | yes | no | no | no |
| Scaleway Generative APIs | `https://api.scaleway.ai/v1` | yes | — | some | yes |
| Ollama (local) | `http://localhost:11434/v1` | yes | no | no | yes |
| LM Studio (local) | `http://localhost:1234/v1` | yes | no | no | yes |
| vLLM (self-hosted) | `http://localhost:8000/v1` | yes | no | depends | depends |
| LiteLLM proxy | `http://localhost:4000/v1` | yes | yes | proxied | proxied |

Any other OpenAI-compatible endpoint works too — pick *Custom / other provider* and enter its base URL. What works depends on which of the standard OpenAI endpoints (`/models`, `/chat/completions`, `/responses`, `/images/*`, `/audio/*`) the endpoint implements.

### API styles

- **Chat Completions API** (`/chat/completions`) is the most widely implemented; it is used for conversation, structured data, evaluation, and is the fallback when the Responses API is not available.
- **Responses API** (`/responses`) supports reasoning models, richer input (images and PDF files as attachments), and is used by OpenAI, OpenRouter, Mistral, Hetzner, OVHcloud, and Groq. Image generation still uses the dedicated `/images` endpoints, and evaluation uses structured output, because not every provider implements the Responses built-in tools or the Decisions API.

## Examples

Use a conversation agent in an automation:

```yaml
action: conversation.process
response_variable: answer
data:
  agent_id: conversation.openai_compatible_conversation
  text: "Summarize the energy usage of today"
```

Generate an image with an AI task:

```yaml
action: ai_task.generate_image
data:
  entity_id: ai_task.openai_compatible_ai_task
  prompt: "A cozy living room in watercolor style"
```

Use the TTS entity:

```yaml
action: tts.speak
data:
  entity_id: media_player.living_room
  media_player_entity_id: media_player.living_room
  message: "Dinner is ready"
  options:
    voice: alloy
```

Use the STT entity in an Assist pipeline via **Settings > Voice assistants > Pipelines**.

## Notes and limitations

- **Only Mistral has been properly live-tested end-to-end** (against a real `api.mistral.ai` key: model listing, API-style detection, chat + responses streaming, tool calling, structured-output evaluation, TTS and STT routes). All other providers are covered by presets and the generic code paths, but their exact behavior (which optional parameters they accept, error shapes, capability fields) was not verified against live APIs — treat the table above as documentation-based, not test-verified.

- The API key is optional: local servers (Ollama, LM Studio, vLLM, LiteLLM) usually need none.
- Conversation agents support streaming, tool calling, and image/PDF attachments (PDF only with the Responses API).
- Token usage is traced in the conversation transcript when the provider reports it.
- If a provider rejects an optional parameter (for example `temperature` or `reasoning`), clear that field in the service settings.
- This integration is not affiliated with OpenAI; "OpenAI" refers to the API format.

## Development

- The HACS action and hassfest validate the repository on every push (`.github/workflows/`).
- Requirements: `openai>=2.45.0` — a floor only, so it always resolves against the `openai` version Home Assistant itself pins (HA 2026.9 through current).
- Minimum Home Assistant version: 2026.12.
