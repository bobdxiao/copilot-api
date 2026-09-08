import { describe, test, expect } from "bun:test"
import { z } from "zod"

import type {
  ChatCompletionChunk,
  ChatCompletionResponse,
} from "~/lib/types/chat-completions"

import { type AnthropicStreamState } from "~/lib/types/anthropic"
import { translateToAnthropic } from "~/routes/messages/non-stream-translation"
import {
  finalizeAnthropicStreamGracefully,
  flushPendingAnthropicStreamEvents,
  translateChunkToAnthropicEvents,
} from "~/routes/messages/stream-translation"

const anthropicUsageSchema = z.object({
  input_tokens: z.number().int(),
  output_tokens: z.number().int(),
})

const anthropicContentBlockTextSchema = z.object({
  type: z.literal("text"),
  text: z.string(),
})

const anthropicContentBlockToolUseSchema = z.object({
  type: z.literal("tool_use"),
  id: z.string(),
  name: z.string(),
  input: z.record(z.string(), z.any()),
})

const anthropicMessageResponseSchema = z.object({
  id: z.string(),
  type: z.literal("message"),
  role: z.literal("assistant"),
  content: z.array(
    z.union([
      anthropicContentBlockTextSchema,
      anthropicContentBlockToolUseSchema,
    ]),
  ),
  model: z.string(),
  stop_reason: z.enum(["end_turn", "max_tokens", "stop_sequence", "tool_use"]),
  stop_sequence: z.string().nullable(),
  usage: anthropicUsageSchema,
})

/**
 * Validates if a response payload conforms to the Anthropic Message shape.
 * @param payload The response payload to validate.
 * @returns True if the payload is valid, false otherwise.
 */
function isValidAnthropicResponse(payload: unknown): boolean {
  return anthropicMessageResponseSchema.safeParse(payload).success
}

const anthropicStreamEventSchema = z.looseObject({
  type: z.enum([
    "message_start",
    "content_block_start",
    "content_block_delta",
    "content_block_stop",
    "message_delta",
    "message_stop",
  ]),
})

function isValidAnthropicStreamEvent(payload: unknown): boolean {
  return anthropicStreamEventSchema.safeParse(payload).success
}

describe("OpenAI to Anthropic Non-Streaming Response Translation", () => {
  test("should translate a simple text response correctly", () => {
    const openAIResponse: ChatCompletionResponse = {
      id: "chatcmpl-123",
      object: "chat.completion",
      created: 1677652288,
      model: "gpt-4o-2024-05-13",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: "Hello! How can I help you today?",
          },
          finish_reason: "stop",
          logprobs: null,
        },
      ],
      usage: {
        prompt_tokens: 9,
        completion_tokens: 12,
        total_tokens: 21,
      },
    }

    const anthropicResponse = translateToAnthropic(openAIResponse)

    expect(isValidAnthropicResponse(anthropicResponse)).toBe(true)

    expect(anthropicResponse.id).toBe("chatcmpl-123")
    expect(anthropicResponse.stop_reason).toBe("end_turn")
    expect(anthropicResponse.usage.input_tokens).toBe(9)
    expect(anthropicResponse.content[0].type).toBe("text")
    if (anthropicResponse.content[0].type === "text") {
      expect(anthropicResponse.content[0].text).toBe(
        "Hello! How can I help you today?",
      )
    } else {
      throw new Error("Expected text block")
    }
  })

  test("should translate a response with tool calls", () => {
    const openAIResponse: ChatCompletionResponse = {
      id: "chatcmpl-456",
      object: "chat.completion",
      created: 1677652288,
      model: "gpt-4o-2024-05-13",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_abc",
                type: "function",
                function: {
                  name: "get_current_weather",
                  arguments: '{"location": "Boston, MA"}',
                },
              },
            ],
          },
          finish_reason: "tool_calls",
          logprobs: null,
        },
      ],
      usage: {
        prompt_tokens: 30,
        completion_tokens: 20,
        total_tokens: 50,
      },
    }

    const anthropicResponse = translateToAnthropic(openAIResponse)

    expect(isValidAnthropicResponse(anthropicResponse)).toBe(true)

    expect(anthropicResponse.stop_reason).toBe("tool_use")
    expect(anthropicResponse.content[0].type).toBe("tool_use")
    if (anthropicResponse.content[0].type === "tool_use") {
      expect(anthropicResponse.content[0].id).toBe("call_abc")
      expect(anthropicResponse.content[0].name).toBe("get_current_weather")
      expect(anthropicResponse.content[0].input).toEqual({
        location: "Boston, MA",
      })
    } else {
      throw new Error("Expected tool_use block")
    }
  })

  test("should translate a response stopped due to length", () => {
    const openAIResponse: ChatCompletionResponse = {
      id: "chatcmpl-789",
      object: "chat.completion",
      created: 1677652288,
      model: "gpt-4o-2024-05-13",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: "This is a very long response that was cut off...",
          },
          finish_reason: "length",
          logprobs: null,
        },
      ],
      usage: {
        prompt_tokens: 10,
        completion_tokens: 2048,
        total_tokens: 2058,
      },
    }

    const anthropicResponse = translateToAnthropic(openAIResponse)

    expect(isValidAnthropicResponse(anthropicResponse)).toBe(true)
    expect(anthropicResponse.stop_reason).toBe("max_tokens")
  })

  test("should translate OpenAI cache creation usage details", () => {
    const openAIResponse: ChatCompletionResponse = {
      id: "chatcmpl-cache",
      object: "chat.completion",
      created: 1677652288,
      model: "qwen-plus",
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: "cached answer",
          },
          finish_reason: "stop",
          logprobs: null,
        },
      ],
      usage: {
        prompt_tokens: 100,
        completion_tokens: 10,
        total_tokens: 110,
        prompt_tokens_details: {
          cache_creation_input_tokens: 20,
          cached_tokens: 12,
        },
      },
    }

    const anthropicResponse = translateToAnthropic(openAIResponse)

    expect(anthropicResponse.usage).toEqual({
      cache_creation_input_tokens: 20,
      cache_read_input_tokens: 12,
      input_tokens: 68,
      output_tokens: 10,
    })
  })
})

describe("OpenAI to Anthropic Streaming Response Translation", () => {
  test("should translate a simple text stream correctly", () => {
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-1",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: { role: "assistant" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-1",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: { content: "Hello" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-1",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: { content: " there" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-1",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          { index: 0, delta: {}, finish_reason: "stop", logprobs: null },
        ],
      },
    ]

    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    const translatedStream = openAIStream.flatMap((chunk) =>
      translateChunkToAnthropicEvents(chunk, streamState),
    )

    for (const event of translatedStream) {
      expect(isValidAnthropicStreamEvent(event)).toBe(true)
    }
  })

  test("should translate a stream with tool calls", () => {
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-2",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: { role: "assistant" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-2",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: "call_xyz",
                  type: "function",
                  function: { name: "get_weather", arguments: "" },
                },
              ],
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-2",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [{ index: 0, function: { arguments: '{"loc' } }],
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-2",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                { index: 0, function: { arguments: 'ation": "Paris"}' } },
              ],
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-2",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          { index: 0, delta: {}, finish_reason: "tool_calls", logprobs: null },
        ],
      },
    ]

    // Streaming translation requires state
    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    const translatedStream = openAIStream.flatMap((chunk) =>
      translateChunkToAnthropicEvents(chunk, streamState),
    )

    // These tests will fail until the stub is implemented
    for (const event of translatedStream) {
      expect(isValidAnthropicStreamEvent(event)).toBe(true)
    }
  })
})

describe("OpenAI stream interleaved tool/content translation", () => {
  test("should emit narration in real time while a tool call is streaming", () => {
    // A model that narrates between tool calls produces content deltas while a
    // tool_use block is still open. That narration must be emitted immediately
    // (as its own text block, in order) rather than buffered until stream end,
    // so the client sees it as it happens.
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: { role: "assistant" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: "call_weather",
                  type: "function",
                  function: { name: "get_weather", arguments: "" },
                },
              ],
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                { index: 0, function: { arguments: '{"location":"Paris"}' } },
              ],
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              content: "Done with the first search; now checking Toronto.",
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                {
                  index: 1,
                  id: "call_weather",
                  type: "function",
                  function: { name: "get_weather", arguments: "" },
                },
              ],
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                { index: 1, function: { arguments: '{"location":"Toronto"}' } },
              ],
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          { index: 0, delta: {}, finish_reason: "tool_calls", logprobs: null },
        ],
      },
    ]

    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    const translatedStream = openAIStream.flatMap((chunk) =>
      translateChunkToAnthropicEvents(chunk, streamState),
    )

    // The narration must be its own text block emitted before the second tool
    // call resumes, i.e. it is no longer deferred to the end of the stream.
    const firstToolDeltaIndex = translatedStream.findIndex(
      (event) =>
        event.type === "content_block_delta"
        && event.index === 0
        && event.delta.type === "input_json_delta"
        && event.delta.partial_json === '{"location":"Paris"}',
    )
    const firstToolStopIndex = translatedStream.findIndex(
      (event) => event.type === "content_block_stop" && event.index === 0,
    )
    const narrationStartIndex = translatedStream.findIndex(
      (event) =>
        event.type === "content_block_start"
        && event.index === 1
        && event.content_block.type === "text",
    )
    const narrationDeltaIndex = translatedStream.findIndex(
      (event) =>
        event.type === "content_block_delta"
        && event.index === 1
        && event.delta.type === "text_delta"
        && event.delta.text
          === "Done with the first search; now checking Toronto.",
    )
    const narrationStopIndex = translatedStream.findIndex(
      (event) => event.type === "content_block_stop" && event.index === 1,
    )
    const secondToolDeltaIndex = translatedStream.findIndex(
      (event) =>
        event.type === "content_block_delta"
        && event.index === 2
        && event.delta.type === "input_json_delta"
        && event.delta.partial_json === '{"location":"Toronto"}',
    )

    // Narration is delivered in real time between the two tool calls, not
    // buffered until after the final message_delta.
    expect(firstToolDeltaIndex).toBeGreaterThan(-1)
    expect(firstToolStopIndex).toBeGreaterThan(firstToolDeltaIndex)
    expect(narrationStartIndex).toBeGreaterThan(firstToolStopIndex)
    expect(narrationDeltaIndex).toBeGreaterThan(narrationStartIndex)
    expect(narrationStopIndex).toBeGreaterThan(narrationDeltaIndex)
    expect(secondToolDeltaIndex).toBeGreaterThan(narrationStopIndex)
    expect(translatedStream).toContainEqual({
      type: "content_block_delta",
      index: 1,
      delta: {
        type: "text_delta",
        text: "Done with the first search; now checking Toronto.",
      },
    })
  })

  test("should emit each complete tool call as its own block without splitting arguments", () => {
    // When narration arrives between two complete tool calls, each tool call
    // must remain a single block with its full arguments; the narration becomes
    // a distinct text block between them.
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: "call_weather",
                  type: "function",
                  function: { name: "get_weather", arguments: "" },
                },
              ],
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                { index: 0, function: { arguments: '{"location":"Paris"}' } },
              ],
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              content: "Done with the first search; now checking Toronto.",
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                {
                  index: 1,
                  id: "call_weather",
                  type: "function",
                  function: { name: "get_weather", arguments: "" },
                },
              ],
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                { index: 1, function: { arguments: '{"location":"Toronto"}' } },
              ],
            },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-tool-content",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "gpt-4o-2024-05-13",
        choices: [
          { index: 0, delta: {}, finish_reason: "tool_calls", logprobs: null },
        ],
      },
    ]

    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    const translatedStream = openAIStream.flatMap((chunk) =>
      translateChunkToAnthropicEvents(chunk, streamState),
    )

    // Two tool_use starts (one per tool call) plus the narration text block.
    const toolUseStarts = translatedStream.filter(
      (event) =>
        event.type === "content_block_start"
        && event.content_block.type === "tool_use",
    )
    expect(toolUseStarts).toHaveLength(2)

    // First tool call's arguments stay contiguous in a single block.
    const firstToolDeltas = translatedStream.filter(
      (event) =>
        event.type === "content_block_delta"
        && event.index === 0
        && event.delta.type === "input_json_delta",
    )
    expect(firstToolDeltas).toHaveLength(1)
    expect(translatedStream).toContainEqual({
      type: "content_block_delta",
      index: 0,
      delta: { type: "input_json_delta", partial_json: '{"location":"Paris"}' },
    })

    // The narration block sits between the two tool blocks and is closed in
    // real time.
    const narrationStopIndex = translatedStream.findIndex(
      (event) => event.type === "content_block_stop" && event.index === 1,
    )
    const secondToolStartIndex = translatedStream.findIndex(
      (event) =>
        event.type === "content_block_start"
        && event.index === 2
        && event.content_block.type === "tool_use",
    )
    expect(narrationStopIndex).toBeGreaterThan(-1)
    expect(secondToolStartIndex).toBeGreaterThan(narrationStopIndex)
  })
})

describe("OpenAI usage-only stream translation", () => {
  test("should emit final Anthropic usage from an OpenAI usage-only chunk", () => {
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-usage",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "qwen-plus",
        choices: [
          {
            index: 0,
            delta: { role: "assistant" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-usage",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "qwen-plus",
        choices: [
          {
            index: 0,
            delta: { content: "Hello" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-usage",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "qwen-plus",
        choices: [
          { index: 0, delta: {}, finish_reason: "stop", logprobs: null },
        ],
      },
      {
        id: "cmpl-usage",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "qwen-plus",
        choices: [],
        usage: {
          prompt_tokens: 100,
          completion_tokens: 20,
          total_tokens: 120,
          prompt_tokens_details: {
            cache_creation_input_tokens: 3,
            cached_tokens: 12,
          },
        },
      },
    ]

    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    const translatedStream = openAIStream.flatMap((chunk) =>
      translateChunkToAnthropicEvents(chunk, streamState),
    )
    translatedStream.push(...flushPendingAnthropicStreamEvents(streamState))

    const messageDeltaEvents = translatedStream.filter(
      (event) => event.type === "message_delta",
    )
    expect(messageDeltaEvents).toHaveLength(1)
    expect(messageDeltaEvents[0]).toEqual({
      type: "message_delta",
      delta: {
        stop_reason: "end_turn",
        stop_sequence: null,
      },
      usage: {
        input_tokens: 85,
        output_tokens: 20,
        cache_creation_input_tokens: 3,
        cache_read_input_tokens: 12,
      },
    })
    expect(translatedStream.at(-1)).toEqual({ type: "message_stop" })
  })

  test("should not complete message on empty-choices metadata chunk without usage", () => {
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-metadata",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: { role: "assistant" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-metadata",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: { content: "Hello" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-metadata",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          { index: 0, delta: {}, finish_reason: "stop", logprobs: null },
        ],
      },
      // Metadata-only event (e.g. inference cost) arriving before the
      // final usage chunk. It must not complete the pending message.
      {
        id: "cmpl-metadata",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [],
      },
      {
        id: "cmpl-metadata",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [],
        usage: {
          prompt_tokens: 8544,
          completion_tokens: 174,
          total_tokens: 8718,
        },
      },
    ]

    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    const translatedStream: Array<unknown> = []
    const metadataChunkEvents: Array<unknown> = []
    for (const [index, chunk] of openAIStream.entries()) {
      const events = translateChunkToAnthropicEvents(chunk, streamState)
      if (index === 3) {
        metadataChunkEvents.push(...events)
      }
      translatedStream.push(...events)
    }
    translatedStream.push(...flushPendingAnthropicStreamEvents(streamState))

    // The metadata-only chunk must not emit any event.
    expect(metadataChunkEvents).toHaveLength(0)

    const messageDeltaEvents = translatedStream.filter(
      (event) => (event as { type: string }).type === "message_delta",
    )
    expect(messageDeltaEvents).toHaveLength(1)
    expect(messageDeltaEvents[0]).toEqual({
      type: "message_delta",
      delta: {
        stop_reason: "end_turn",
        stop_sequence: null,
      },
      usage: {
        input_tokens: 8544,
        output_tokens: 174,
      },
    })
    expect(translatedStream.at(-1)).toEqual({ type: "message_stop" })
  })

  test("should complete pending message at flush when no usage chunk arrives", () => {
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-no-usage",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: { role: "assistant" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-no-usage",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          { index: 0, delta: {}, finish_reason: "stop", logprobs: null },
        ],
      },
      // Metadata-only event without usage; stream ends afterwards.
      {
        id: "cmpl-no-usage",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [],
      },
    ]

    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    const translatedStream = openAIStream.flatMap((chunk) =>
      translateChunkToAnthropicEvents(chunk, streamState),
    )
    translatedStream.push(...flushPendingAnthropicStreamEvents(streamState))

    const messageDeltaEvents = translatedStream.filter(
      (event) => event.type === "message_delta",
    )
    expect(messageDeltaEvents).toHaveLength(1)
    expect(messageDeltaEvents[0]).toEqual({
      type: "message_delta",
      delta: {
        stop_reason: "end_turn",
        stop_sequence: null,
      },
      usage: {
        input_tokens: 0,
        output_tokens: 0,
      },
    })
    expect(translatedStream.at(-1)).toEqual({ type: "message_stop" })
  })

  test("should mark the stream completed after finish_reason and flush", () => {
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-complete",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: { content: "hi" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-complete",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          { index: 0, delta: {}, finish_reason: "stop", logprobs: null },
        ],
        usage: {
          prompt_tokens: 3,
          completion_tokens: 1,
          total_tokens: 4,
        },
      },
    ]

    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    const translatedStream = openAIStream.flatMap((chunk) =>
      translateChunkToAnthropicEvents(chunk, streamState),
    )
    translatedStream.push(...flushPendingAnthropicStreamEvents(streamState))

    expect(streamState.messageCompleted).toBe(true)
    expect(translatedStream.at(-1)).toEqual({ type: "message_stop" })
  })

  test("should keep the stream incomplete when interrupted during thinking output", () => {
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-thinking-cut",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: { reasoning_text: "partial thought" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      // The stream ends here: no finish_reason and no usage chunk arrive.
    ]

    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    const translatedStream = openAIStream.flatMap((chunk) =>
      translateChunkToAnthropicEvents(chunk, streamState),
    )
    const flushedEvents = flushPendingAnthropicStreamEvents(streamState)

    // The thinking block was opened but the stream never finished.
    expect(streamState.thinkingBlockOpen).toBe(true)
    expect(streamState.messageCompleted).toBe(false)
    expect(flushedEvents).toHaveLength(0)
    expect(
      translatedStream.some((event) => event.type === "message_stop"),
    ).toBe(false)
  })
})

describe("OpenAI stream thinking-block translation fixes", () => {
  test("should close a thinking block without emitting an empty signature_delta", () => {
    // Bug #3: the empty signature appended on thinking-block cleanup is rejected
    // by Anthropic clients that validate signatures.
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-thinking-close",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: { reasoning_text: "initial thought" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-thinking-close",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: { content: "Answer text" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-thinking-close",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: {},
            finish_reason: "stop",
            logprobs: null,
          },
        ],
      },
    ]

    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    const translatedStream = openAIStream.flatMap((chunk) =>
      translateChunkToAnthropicEvents(chunk, streamState),
    )

    // The thinking block is opened and then closed by the answer text.
    expect(
      translatedStream.some(
        (event) =>
          event.type === "content_block_start"
          && event.content_block.type === "thinking",
      ),
    ).toBe(true)
    expect(
      translatedStream.some(
        (event) => event.type === "content_block_stop" && event.index === 0,
      ),
    ).toBe(true)

    // But it must be closed WITHOUT an (empty) signature_delta.
    expect(
      translatedStream.some(
        (event) =>
          event.type === "content_block_delta"
          && event.delta.type === "signature_delta",
      ),
    ).toBe(false)
  })

  test("should emit late reasoning as its own text block instead of folding into open text", () => {
    // Bug #2: reasoning deltas that arrive after assistant text has started must
    // not be merged into the answer (thinking must precede text per Anthropic).
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-late-reason",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: { content: "Hello" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-late-reason",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: { reasoning_text: "thinking now" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-late-reason",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: { content: " world" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      {
        id: "cmpl-late-reason",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: {},
            finish_reason: "stop",
            logprobs: null,
          },
        ],
      },
    ]

    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    const translatedStream = openAIStream.flatMap((chunk) =>
      translateChunkToAnthropicEvents(chunk, streamState),
    )

    // No thinking block may be opened after text has streamed.
    expect(
      translatedStream.some(
        (event) =>
          event.type === "content_block_start"
          && event.content_block.type === "thinking",
      ),
    ).toBe(false)

    // The late reasoning is emitted as its own self-contained text block.
    expect(
      translatedStream.some(
        (event) =>
          event.type === "content_block_start"
          && event.index === 1
          && event.content_block.type === "text",
      ),
    ).toBe(true)
    expect(translatedStream).toContainEqual({
      type: "content_block_delta",
      index: 1,
      delta: { type: "text_delta", text: "thinking now" },
    })

    // Continuing answer text opens yet another text block (index 2).
    expect(
      translatedStream.some(
        (event) =>
          event.type === "content_block_start"
          && event.index === 2
          && event.content_block.type === "text",
      ),
    ).toBe(true)
  })

  test("should finalize a clean EOF gracefully by closing open blocks and emitting message_stop", () => {
    // Bug #4 (translator level): a clean upstream close with an open thinking
    // block should produce a well-formed end-of-turn, not a dangling stream.
    const openAIStream: Array<ChatCompletionChunk> = [
      {
        id: "cmpl-clean-eof",
        object: "chat.completion.chunk",
        created: 1677652288,
        model: "kimi-k3",
        choices: [
          {
            index: 0,
            delta: { reasoning_text: "partial thought" },
            finish_reason: null,
            logprobs: null,
          },
        ],
      },
      // The stream ends here: no finish_reason and no usage chunk arrive.
    ]

    const streamState: AnthropicStreamState = {
      messageStartSent: false,
      messageCompleted: false,
      contentBlockIndex: 0,
      contentBlockOpen: false,
      toolCalls: {},
      thinkingBlockOpen: false,
    }
    translateChunkToAnthropicEvents(openAIStream[0], streamState)

    // The thinking block is still open and the message is not complete.
    expect(streamState.thinkingBlockOpen).toBe(true)
    expect(streamState.messageCompleted).toBe(false)

    const finalized = finalizeAnthropicStreamGracefully(streamState)

    // The open thinking block is closed, then a normal end_turn is emitted.
    expect(finalized).toContainEqual({
      type: "content_block_stop",
      index: 0,
    })
    expect(
      finalized.some(
        (event) =>
          event.type === "message_delta"
          && event.delta.stop_reason === "end_turn",
      ),
    ).toBe(true)
    expect(finalized.at(-1)).toEqual({ type: "message_stop" })
    expect(streamState.messageCompleted).toBe(true)
    expect(streamState.thinkingBlockOpen).toBe(false)
  })
})
