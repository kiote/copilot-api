import type { Context } from "hono"

import consola from "consola"
import { streamSSE } from "hono/streaming"

import { awaitApproval } from "~/lib/approval"
import { checkRateLimit } from "~/lib/rate-limit"
import { state } from "~/lib/state"
import {
  createChatCompletions,
  type ChatCompletionChunk,
  type ChatCompletionResponse,
} from "~/services/copilot/create-chat-completions"
import {
  createResponses,
  type ResponsesResult,
  type ResponsesStreamEvent,
} from "~/services/copilot/create-responses"

import {
  type AnthropicMessagesPayload,
  type AnthropicStreamState,
} from "./anthropic-types"
import {
  translateToAnthropic,
  translateToOpenAI,
} from "./non-stream-translation"
import {
  isResponsesOnlyModel,
  translateAnthropicToResponses,
  translateResponsesResultToAnthropic,
  translateResponsesStreamEvent,
  type ResponsesStreamState,
} from "./responses-translation"
import { translateChunkToAnthropicEvents } from "./stream-translation"

export async function handleCompletion(c: Context) {
  await checkRateLimit(state)

  const anthropicPayload = await c.req.json<AnthropicMessagesPayload>()
  consola.debug("Anthropic request payload:", JSON.stringify(anthropicPayload))

  if (isResponsesOnlyModel(anthropicPayload.model)) {
    return await handleResponsesCompletion(c, anthropicPayload)
  }

  const openAIPayload = translateToOpenAI(anthropicPayload)
  consola.debug(
    "Translated OpenAI request payload:",
    JSON.stringify(openAIPayload),
  )

  if (state.manualApprove) {
    await awaitApproval()
  }

  const response = await createChatCompletions(openAIPayload)

  if (isNonStreaming(response)) {
    consola.debug(
      "Non-streaming response from Copilot:",
      JSON.stringify(response).slice(-400),
    )
    const anthropicResponse = translateToAnthropic(response)
    consola.debug(
      "Translated Anthropic response:",
      JSON.stringify(anthropicResponse),
    )
    return c.json(anthropicResponse)
  }

  consola.debug("Streaming response from Copilot")
  return streamSSE(c, async (stream) => {
    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
    }

    for await (const rawEvent of response) {
      consola.debug("Copilot raw stream event:", JSON.stringify(rawEvent))
      if (rawEvent.data === "[DONE]") {
        break
      }

      if (!rawEvent.data) {
        continue
      }

      const chunk = JSON.parse(rawEvent.data) as ChatCompletionChunk
      const events = translateChunkToAnthropicEvents(chunk, streamState)

      for (const event of events) {
        consola.debug("Translated Anthropic event:", JSON.stringify(event))
        await stream.writeSSE({
          event: event.type,
          data: JSON.stringify(event),
        })
      }
    }
  })
}

const isNonStreaming = (
  response: Awaited<ReturnType<typeof createChatCompletions>>,
): response is ChatCompletionResponse => Object.hasOwn(response, "choices")

const isNonStreamingResponses = (
  response: Awaited<ReturnType<typeof createResponses>>,
): response is ResponsesResult => Object.hasOwn(response, "output")

async function handleResponsesCompletion(
  c: Context,
  anthropicPayload: AnthropicMessagesPayload,
) {
  const responsesPayload = translateAnthropicToResponses(anthropicPayload)
  consola.debug(
    "Translated Responses request payload:",
    JSON.stringify(responsesPayload),
  )

  if (state.manualApprove) {
    await awaitApproval()
  }

  const response = await createResponses(responsesPayload)

  if (isNonStreamingResponses(response)) {
    consola.debug(
      "Non-streaming Responses from Copilot:",
      JSON.stringify(response).slice(-400),
    )
    const anthropicResponse = translateResponsesResultToAnthropic(response)
    consola.debug(
      "Translated Anthropic response:",
      JSON.stringify(anthropicResponse),
    )
    return c.json(anthropicResponse)
  }

  consola.debug("Streaming Responses from Copilot")
  return streamSSE(c, async (stream) => {
    const streamState: ResponsesStreamState = {
      messageStartSent: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      currentBlockType: null,
      hasToolCall: false,
    }

    for await (const rawEvent of response) {
      consola.debug("Copilot raw Responses event:", JSON.stringify(rawEvent))
      if (rawEvent.data === "[DONE]" || !rawEvent.data) {
        continue
      }

      const parsed = JSON.parse(rawEvent.data) as ResponsesStreamEvent
      const events = translateResponsesStreamEvent(parsed, streamState)

      for (const event of events) {
        consola.debug("Translated Anthropic event:", JSON.stringify(event))
        await stream.writeSSE({
          event: event.type,
          data: JSON.stringify(event),
        })
      }
    }
  })
}
