import type {
  ResponsesInputContentPart,
  ResponsesInputItem,
  ResponsesPayload,
  ResponsesResult,
  ResponsesStreamEvent,
  ResponsesTool,
  ResponsesToolChoice,
  ResponsesUsage,
} from "~/services/copilot/create-responses"

import type {
  AnthropicAssistantContentBlock,
  AnthropicAssistantMessage,
  AnthropicContentBlockStartEvent,
  AnthropicMessagesPayload,
  AnthropicResponse,
  AnthropicStreamEventData,
  AnthropicTool,
  AnthropicToolResultBlock,
  AnthropicUserMessage,
} from "./anthropic-types"

// GitHub Copilot serves the GPT-5.x "responses-only" family exclusively via
// the /responses endpoint. /chat/completions returns unsupported_api_for_model
// for these. Match that family (but not gpt-5, gpt-5-mini, gpt-4*, etc.).
export function isResponsesOnlyModel(model: string): boolean {
  return /^gpt-5\.\d/.test(model)
}

// Copilot exposes GPT models with dotted minor versions already, but Anthropic
// clients may send dashed IDs. Normalize a trailing "-N" minor version to ".N"
// to mirror the chat-completions translateModelName behavior.
function translateModelName(model: string): string {
  return model.replace(/^(gpt-5)-(\d+)/, "$1.$2")
}

// Request translation: Anthropic -> Responses

export function translateAnthropicToResponses(
  payload: AnthropicMessagesPayload,
): ResponsesPayload {
  return {
    model: translateModelName(payload.model),
    instructions: translateSystemPrompt(payload.system),
    input: payload.messages.flatMap((message) =>
      message.role === "user" ?
        translateUserMessage(message)
      : translateAssistantMessage(message),
    ),
    tools: translateTools(payload.tools),
    tool_choice: translateToolChoice(payload.tool_choice),
    max_output_tokens: payload.max_tokens,
    temperature: payload.temperature,
    top_p: payload.top_p,
    stream: payload.stream,
  }
}

function translateSystemPrompt(
  system: AnthropicMessagesPayload["system"],
): string | undefined {
  if (!system) return undefined
  if (typeof system === "string") return system
  return system.map((block) => block.text).join("\n\n")
}

function translateUserMessage(
  message: AnthropicUserMessage,
): Array<ResponsesInputItem> {
  if (typeof message.content === "string") {
    return [
      {
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: message.content }],
      },
    ]
  }

  const items: Array<ResponsesInputItem> = []
  const contentParts: Array<ResponsesInputContentPart> = []

  for (const block of message.content) {
    switch (block.type) {
      case "tool_result": {
        items.push({
          type: "function_call_output",
          call_id: block.tool_use_id,
          output: stringifyToolResult(block),
        })

        break
      }
      case "text": {
        contentParts.push({ type: "input_text", text: block.text })

        break
      }
      case "image": {
        contentParts.push({
          type: "input_image",
          image_url: `data:${block.source.media_type};base64,${block.source.data}`,
        })

        break
      }
      // No default
    }
  }

  if (contentParts.length > 0) {
    items.push({ type: "message", role: "user", content: contentParts })
  }

  return items
}

function stringifyToolResult(block: AnthropicToolResultBlock): string {
  if (typeof block.content === "string") return block.content
  return JSON.stringify(block.content)
}

function translateAssistantMessage(
  message: AnthropicAssistantMessage,
): Array<ResponsesInputItem> {
  if (typeof message.content === "string") {
    return [
      {
        type: "message",
        role: "assistant",
        content: [{ type: "output_text", text: message.content }],
      },
    ]
  }

  const items: Array<ResponsesInputItem> = []
  const contentParts: Array<ResponsesInputContentPart> = []

  for (const block of message.content) {
    switch (block.type) {
      case "text": {
        contentParts.push({ type: "output_text", text: block.text })

        break
      }
      case "thinking": {
        contentParts.push({ type: "output_text", text: block.thinking })

        break
      }
      case "tool_use": {
        items.push({
          type: "function_call",
          call_id: block.id,
          name: block.name,
          arguments: JSON.stringify(block.input),
        })

        break
      }
      // No default
    }
  }

  if (contentParts.length > 0) {
    items.unshift({
      type: "message",
      role: "assistant",
      content: contentParts,
    })
  }

  return items
}

function translateTools(
  tools: Array<AnthropicTool> | undefined,
): Array<ResponsesTool> | undefined {
  if (!tools) return undefined
  return tools.map((tool) => ({
    type: "function",
    name: tool.name,
    description: tool.description,
    parameters: tool.input_schema,
  }))
}

function translateToolChoice(
  toolChoice: AnthropicMessagesPayload["tool_choice"],
): ResponsesToolChoice | undefined {
  if (!toolChoice) return undefined
  switch (toolChoice.type) {
    case "auto": {
      return "auto"
    }
    case "any": {
      return "required"
    }
    case "none": {
      return "none"
    }
    case "tool": {
      return toolChoice.name ?
          { type: "function", name: toolChoice.name }
        : undefined
    }
    default: {
      return undefined
    }
  }
}

// Response translation: Responses -> Anthropic (non-streaming)

export function translateResponsesResultToAnthropic(
  result: ResponsesResult,
): AnthropicResponse {
  const content: Array<AnthropicAssistantContentBlock> = []
  let hasToolCall = false

  for (const item of result.output) {
    if (item.type === "message") {
      for (const part of item.content) {
        content.push({ type: "text", text: part.text })
      }
    } else if (item.type === "function_call") {
      hasToolCall = true
      content.push({
        type: "tool_use",
        id: item.call_id,
        name: item.name,
        input: parseToolArguments(item.arguments),
      })
    }
    // reasoning items are skipped (encrypted, no usable text)
  }

  return {
    id: result.id,
    type: "message",
    role: "assistant",
    model: result.model,
    content,
    stop_reason: mapResponsesStopReason(result.status, hasToolCall),
    stop_sequence: null,
    usage: mapUsage(result.usage),
  }
}

function parseToolArguments(args: string): Record<string, unknown> {
  try {
    return JSON.parse(args) as Record<string, unknown>
  } catch {
    return {}
  }
}

function mapResponsesStopReason(
  status: string | undefined,
  hasToolCall: boolean,
): AnthropicResponse["stop_reason"] {
  if (status === "incomplete") return "max_tokens"
  if (hasToolCall) return "tool_use"
  return "end_turn"
}

function mapUsage(
  usage: ResponsesUsage | undefined,
): AnthropicResponse["usage"] {
  const cached = usage?.input_tokens_details?.cached_tokens
  return {
    input_tokens: (usage?.input_tokens ?? 0) - (cached ?? 0),
    output_tokens: usage?.output_tokens ?? 0,
    ...(cached !== undefined && { cache_read_input_tokens: cached }),
  }
}

// Streaming translation: Responses SSE -> Anthropic events

export interface ResponsesStreamState {
  messageStartSent: boolean
  contentBlockIndex: number
  contentBlockOpen: boolean
  currentBlockType: "text" | "tool_use" | null
  hasToolCall: boolean
}

function openTextBlock(
  state: ResponsesStreamState,
  events: Array<AnthropicStreamEventData>,
): void {
  if (state.contentBlockOpen && state.currentBlockType === "text") return
  if (state.contentBlockOpen) {
    events.push({ type: "content_block_stop", index: state.contentBlockIndex })
    state.contentBlockIndex++
    state.contentBlockOpen = false
  }
  events.push({
    type: "content_block_start",
    index: state.contentBlockIndex,
    content_block: { type: "text", text: "" },
  })
  state.contentBlockOpen = true
  state.currentBlockType = "text"
}

function openToolBlock(
  state: ResponsesStreamState,
  events: Array<AnthropicStreamEventData>,
  block: AnthropicContentBlockStartEvent["content_block"],
): void {
  if (state.contentBlockOpen) {
    events.push({ type: "content_block_stop", index: state.contentBlockIndex })
    state.contentBlockIndex++
    state.contentBlockOpen = false
  }
  events.push({
    type: "content_block_start",
    index: state.contentBlockIndex,
    content_block: block,
  })
  state.contentBlockOpen = true
  state.currentBlockType = "tool_use"
}

function mapStreamStopReason(
  eventType: string,
  hasToolCall: boolean,
): AnthropicResponse["stop_reason"] {
  if (eventType === "response.incomplete") return "max_tokens"
  if (hasToolCall) return "tool_use"
  return "end_turn"
}

// eslint-disable-next-line complexity
export function translateResponsesStreamEvent(
  event: ResponsesStreamEvent,
  state: ResponsesStreamState,
): Array<AnthropicStreamEventData> {
  const events: Array<AnthropicStreamEventData> = []

  switch (event.type) {
    case "response.created":
    case "response.in_progress": {
      if (!state.messageStartSent) {
        events.push({
          type: "message_start",
          message: {
            id: event.response?.id ?? "resp_stream",
            type: "message",
            role: "assistant",
            content: [],
            model: event.response?.model ?? "",
            stop_reason: null,
            stop_sequence: null,
            usage: { input_tokens: 0, output_tokens: 0 },
          },
        })
        state.messageStartSent = true
      }
      break
    }

    case "response.output_item.added": {
      const item = event.item
      if (item?.type === "function_call") {
        state.hasToolCall = true
        openToolBlock(state, events, {
          type: "tool_use",
          id: item.call_id,
          name: item.name,
          input: {},
        })
      }
      // message items open their text block lazily on first delta;
      // reasoning items are ignored.
      break
    }

    case "response.output_text.delta": {
      if (event.delta) {
        openTextBlock(state, events)
        events.push({
          type: "content_block_delta",
          index: state.contentBlockIndex,
          delta: { type: "text_delta", text: event.delta },
        })
      }
      break
    }

    case "response.function_call_arguments.delta": {
      if (event.delta && state.contentBlockOpen) {
        events.push({
          type: "content_block_delta",
          index: state.contentBlockIndex,
          delta: { type: "input_json_delta", partial_json: event.delta },
        })
      }
      break
    }

    case "response.completed":
    case "response.incomplete": {
      if (state.contentBlockOpen) {
        events.push({
          type: "content_block_stop",
          index: state.contentBlockIndex,
        })
        state.contentBlockOpen = false
      }
      const usage = event.response?.usage
      const cached = usage?.input_tokens_details?.cached_tokens
      const stopReason = mapStreamStopReason(event.type, state.hasToolCall)
      events.push(
        {
          type: "message_delta",
          delta: {
            stop_reason: stopReason,
            stop_sequence: null,
          },
          usage: {
            input_tokens: (usage?.input_tokens ?? 0) - (cached ?? 0),
            output_tokens: usage?.output_tokens ?? 0,
            ...(cached !== undefined && { cache_read_input_tokens: cached }),
          },
        },
        { type: "message_stop" },
      )
      break
    }

    default: {
      // Unknown/ignored event types (reasoning items, content_part.*,
      // *.done markers) produce no Anthropic events.
      break
    }
  }

  return events
}
