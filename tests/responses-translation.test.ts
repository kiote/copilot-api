import { describe, test, expect } from "bun:test"

import type { AnthropicMessagesPayload } from "~/routes/messages/anthropic-types"
import type {
  ResponsesResult,
  ResponsesStreamEvent,
} from "~/services/copilot/create-responses"

import {
  isResponsesOnlyModel,
  translateAnthropicToResponses,
  translateResponsesResultToAnthropic,
  translateResponsesStreamEvent,
  type ResponsesStreamState,
} from "../src/routes/messages/responses-translation"

function newState(): ResponsesStreamState {
  return {
    messageStartSent: false,
    contentBlockIndex: 0,
    contentBlockOpen: false,
    currentBlockType: null,
    hasToolCall: false,
  }
}

describe("isResponsesOnlyModel", () => {
  test("matches GPT-5.x responses-only family", () => {
    expect(isResponsesOnlyModel("gpt-5.6-sol")).toBe(true)
    expect(isResponsesOnlyModel("gpt-5.5")).toBe(true)
    expect(isResponsesOnlyModel("gpt-5.6-luna")).toBe(true)
    expect(isResponsesOnlyModel("gpt-5.6-terra")).toBe(true)
    expect(isResponsesOnlyModel("gpt-5.3-codex")).toBe(true)
    expect(isResponsesOnlyModel("gpt-5.4")).toBe(true)
    expect(isResponsesOnlyModel("gpt-5.4-mini")).toBe(true)
  })

  test("does not match other models", () => {
    expect(isResponsesOnlyModel("claude-opus-4.8")).toBe(false)
    expect(isResponsesOnlyModel("gpt-4o")).toBe(false)
    expect(isResponsesOnlyModel("gpt-5-mini")).toBe(false)
    expect(isResponsesOnlyModel("gpt-5")).toBe(false)
  })
})

describe("translateAnthropicToResponses", () => {
  test("maps system, messages, tool_use, tool_result, and tools", () => {
    const payload: AnthropicMessagesPayload = {
      model: "gpt-5.6-sol",
      max_tokens: 1024,
      temperature: 0.5,
      top_p: 0.9,
      system: "You are helpful.",
      messages: [
        { role: "user", content: "What is the weather?" },
        {
          role: "assistant",
          content: [
            { type: "text", text: "Let me check." },
            {
              type: "tool_use",
              id: "call_1",
              name: "get_weather",
              input: { city: "Tallinn" },
            },
          ],
        },
        {
          role: "user",
          content: [
            {
              type: "tool_result",
              tool_use_id: "call_1",
              content: "Sunny, 20C",
            },
          ],
        },
      ],
      tools: [
        {
          name: "get_weather",
          description: "Get weather",
          input_schema: {
            type: "object",
            properties: { city: { type: "string" } },
          },
        },
      ],
      tool_choice: { type: "auto" },
    }

    const result = translateAnthropicToResponses(payload)

    expect(result.model).toBe("gpt-5.6-sol")
    expect(result.instructions).toBe("You are helpful.")
    expect(result.max_output_tokens).toBe(1024)
    expect(result.temperature).toBe(0.5)
    expect(result.top_p).toBe(0.9)
    expect(result.tool_choice).toBe("auto")

    // tools are flat (no nested function object)
    expect(result.tools).toEqual([
      {
        type: "function",
        name: "get_weather",
        description: "Get weather",
        parameters: {
          type: "object",
          properties: { city: { type: "string" } },
        },
      },
    ])

    // input items
    expect(result.input[0]).toEqual({
      type: "message",
      role: "user",
      content: [{ type: "input_text", text: "What is the weather?" }],
    })
    expect(result.input[1]).toEqual({
      type: "message",
      role: "assistant",
      content: [{ type: "output_text", text: "Let me check." }],
    })
    expect(result.input[2]).toEqual({
      type: "function_call",
      call_id: "call_1",
      name: "get_weather",
      arguments: JSON.stringify({ city: "Tallinn" }),
    })
    expect(result.input[3]).toEqual({
      type: "function_call_output",
      call_id: "call_1",
      output: "Sunny, 20C",
    })
  })

  test("maps tool_choice variants", () => {
    const base: AnthropicMessagesPayload = {
      model: "gpt-5.5",
      max_tokens: 10,
      messages: [{ role: "user", content: "hi" }],
    }
    expect(
      translateAnthropicToResponses({
        ...base,
        tool_choice: { type: "any" },
      }).tool_choice,
    ).toBe("required")
    expect(
      translateAnthropicToResponses({
        ...base,
        tool_choice: { type: "none" },
      }).tool_choice,
    ).toBe("none")
    expect(
      translateAnthropicToResponses({
        ...base,
        tool_choice: { type: "tool", name: "foo" },
      }).tool_choice,
    ).toEqual({ type: "function", name: "foo" })
  })
})

describe("translateResponsesResultToAnthropic", () => {
  test("skips reasoning, maps message + function_call, usage, stop_reason", () => {
    const result: ResponsesResult = {
      id: "resp_1",
      object: "response",
      model: "gpt-5.6-sol",
      status: "completed",
      output: [
        { type: "reasoning", encrypted_content: "xxx", summary: [] },
        {
          type: "message",
          role: "assistant",
          status: "completed",
          content: [
            { type: "output_text", text: "Hello there", annotations: [] },
          ],
        },
        {
          type: "function_call",
          call_id: "call_9",
          name: "get_weather",
          arguments: JSON.stringify({ city: "Tartu" }),
        },
      ],
      usage: {
        input_tokens: 100,
        output_tokens: 20,
        input_tokens_details: { cached_tokens: 15 },
      },
    }

    const anthropic = translateResponsesResultToAnthropic(result)

    expect(anthropic.id).toBe("resp_1")
    expect(anthropic.model).toBe("gpt-5.6-sol")
    expect(anthropic.content).toEqual([
      { type: "text", text: "Hello there" },
      {
        type: "tool_use",
        id: "call_9",
        name: "get_weather",
        input: { city: "Tartu" },
      },
    ])
    expect(anthropic.stop_reason).toBe("tool_use")
    expect(anthropic.usage.input_tokens).toBe(85)
    expect(anthropic.usage.output_tokens).toBe(20)
    expect(anthropic.usage.cache_read_input_tokens).toBe(15)
  })

  test("end_turn when no tool calls", () => {
    const result: ResponsesResult = {
      id: "resp_2",
      object: "response",
      model: "gpt-5.5",
      status: "completed",
      output: [
        {
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: "Done" }],
        },
      ],
      usage: { input_tokens: 5, output_tokens: 2 },
    }
    expect(translateResponsesResultToAnthropic(result).stop_reason).toBe(
      "end_turn",
    )
  })

  test("max_tokens when incomplete", () => {
    const result: ResponsesResult = {
      id: "resp_3",
      object: "response",
      model: "gpt-5.5",
      status: "incomplete",
      output: [
        {
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text: "Trunc" }],
        },
      ],
    }
    expect(translateResponsesResultToAnthropic(result).stop_reason).toBe(
      "max_tokens",
    )
  })
})

describe("translateResponsesStreamEvent", () => {
  test("emits full anthropic event sequence for a text stream", () => {
    const state = newState()
    const feed = (e: ResponsesStreamEvent) =>
      translateResponsesStreamEvent(e, state)

    const created = feed({
      type: "response.created",
      response: {
        id: "resp_s",
        object: "response",
        model: "gpt-5.6-sol",
        output: [],
      },
    })
    expect(created[0]?.type).toBe("message_start")

    // reasoning item added -> ignored
    expect(
      feed({
        type: "response.output_item.added",
        item: { type: "reasoning" },
      }),
    ).toEqual([])

    // message item added
    feed({
      type: "response.output_item.added",
      item: { type: "message", role: "assistant", content: [] },
    })

    const delta = feed({
      type: "response.output_text.delta",
      delta: "Hi",
    })
    // opens a text block then delta
    expect(delta.some((e) => e.type === "content_block_start")).toBe(true)
    expect(
      delta.some(
        (e) =>
          e.type === "content_block_delta" && e.delta.type === "text_delta",
      ),
    ).toBe(true)

    const completed = feed({
      type: "response.completed",
      response: {
        id: "resp_s",
        object: "response",
        model: "gpt-5.6-sol",
        output: [],
        usage: { input_tokens: 3, output_tokens: 4 },
      },
    })
    expect(completed.some((e) => e.type === "content_block_stop")).toBe(true)
    expect(completed.some((e) => e.type === "message_delta")).toBe(true)
    expect(completed.some((e) => e.type === "message_stop")).toBe(true)
  })

  test("handles streamed function call arguments", () => {
    const state = newState()
    const feed = (e: ResponsesStreamEvent) =>
      translateResponsesStreamEvent(e, state)

    feed({
      type: "response.created",
      response: {
        id: "r",
        object: "response",
        model: "gpt-5.6-sol",
        output: [],
      },
    })
    const added = feed({
      type: "response.output_item.added",
      item: {
        type: "function_call",
        call_id: "call_x",
        name: "do_it",
        arguments: "",
      },
    })
    expect(
      added.some(
        (e) =>
          e.type === "content_block_start"
          && e.content_block.type === "tool_use",
      ),
    ).toBe(true)

    const argDelta = feed({
      type: "response.function_call_arguments.delta",
      delta: '{"a":1}',
    })
    expect(
      argDelta.some(
        (e) =>
          e.type === "content_block_delta"
          && e.delta.type === "input_json_delta",
      ),
    ).toBe(true)

    const completed = feed({
      type: "response.completed",
      response: {
        id: "r",
        object: "response",
        model: "gpt-5.6-sol",
        output: [],
        usage: { input_tokens: 1, output_tokens: 1 },
      },
    })
    const msgDelta = completed.find((e) => e.type === "message_delta")
    expect(msgDelta?.type).toBe("message_delta")
    if (msgDelta?.type === "message_delta") {
      expect(msgDelta.delta.stop_reason).toBe("tool_use")
    }
  })
})
