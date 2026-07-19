import consola from "consola"
import { events } from "fetch-event-stream"

import { copilotHeaders, copilotBaseUrl } from "~/lib/api-config"
import { HTTPError } from "~/lib/error"
import { state } from "~/lib/state"

export const createResponses = async (payload: ResponsesPayload) => {
  if (!state.copilotToken) throw new Error("Copilot token not found")

  // Agent/user check for X-Initiator header. Any non-user input item
  // (assistant messages, function calls/outputs) marks this as an agent call.
  const isAgentCall = payload.input.some(
    (item) => item.type !== "message" || item.role !== "user",
  )

  const headers: Record<string, string> = {
    ...copilotHeaders(state),
    "X-Initiator": isAgentCall ? "agent" : "user",
  }

  const response = await fetch(`${copilotBaseUrl(state)}/responses`, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
  })

  if (!response.ok) {
    consola.error("Failed to create responses", response)
    throw new HTTPError("Failed to create responses", response)
  }

  if (payload.stream) {
    return events(response)
  }

  return (await response.json()) as ResponsesResult
}

// Request payload types

export interface ResponsesPayload {
  model: string
  input: Array<ResponsesInputItem>
  instructions?: string
  tools?: Array<ResponsesTool>
  tool_choice?: ResponsesToolChoice
  max_output_tokens?: number | null
  temperature?: number | null
  top_p?: number | null
  stream?: boolean | null
}

export type ResponsesInputItem =
  | ResponsesMessageInput
  | ResponsesFunctionCallInput
  | ResponsesFunctionCallOutputInput

export interface ResponsesMessageInput {
  type: "message"
  role: "user" | "assistant" | "system"
  content: string | Array<ResponsesInputContentPart>
}

export type ResponsesInputContentPart =
  | { type: "input_text"; text: string }
  | { type: "output_text"; text: string }
  | {
      type: "input_image"
      image_url: string
      detail?: "low" | "high" | "auto"
    }

export interface ResponsesFunctionCallInput {
  type: "function_call"
  call_id: string
  name: string
  arguments: string
}

export interface ResponsesFunctionCallOutputInput {
  type: "function_call_output"
  call_id: string
  output: string
}

export interface ResponsesTool {
  type: "function"
  name: string
  description?: string
  parameters: Record<string, unknown>
}

export type ResponsesToolChoice =
  | "auto"
  | "required"
  | "none"
  | { type: "function"; name: string }

// Non-streaming response types

export interface ResponsesResult {
  id: string
  object: "response"
  model: string
  status?: string
  output: Array<ResponsesOutputItem>
  usage?: ResponsesUsage
}

export type ResponsesOutputItem =
  | ResponsesReasoningItem
  | ResponsesMessageOutputItem
  | ResponsesFunctionCallOutputItem

export interface ResponsesReasoningItem {
  type: "reasoning"
  id?: string
  encrypted_content?: string
  summary?: Array<unknown>
}

export interface ResponsesMessageOutputItem {
  type: "message"
  id?: string
  role: "assistant"
  status?: string
  content: Array<ResponsesOutputContentPart>
}

export interface ResponsesOutputContentPart {
  type: "output_text"
  text: string
  annotations?: Array<unknown>
}

export interface ResponsesFunctionCallOutputItem {
  type: "function_call"
  id?: string
  call_id: string
  name: string
  arguments: string
  status?: string
}

export interface ResponsesUsage {
  input_tokens: number
  output_tokens: number
  input_tokens_details?: {
    cached_tokens?: number
  }
  output_tokens_details?: {
    reasoning_tokens?: number
  }
}

// Streaming event types

export interface ResponsesStreamEvent {
  type: string
  response?: ResponsesResult
  item?: ResponsesOutputItem
  output_index?: number
  item_id?: string
  content_index?: number
  delta?: string
  text?: string
  arguments?: string
}
