import type { Context } from "hono"

import consola from "consola"
import { events } from "fetch-event-stream"
import { streamSSE, type SSEMessage } from "hono/streaming"

import { copilotHeaders, copilotBaseUrl } from "~/lib/api-config"
import { HTTPError } from "~/lib/error"
import { state } from "~/lib/state"

// Step 0 passthrough probe: forward the raw body to Copilot's /responses
// endpoint using existing Copilot auth headers. No translation yet — this
// only exists to confirm the endpoint + model entitlement work.
export async function handleResponses(c: Context) {
  if (!state.copilotToken) throw new Error("Copilot token not found")

  const payload = await c.req.json<{ model?: string; stream?: boolean }>()
  consola.debug("Responses passthrough payload:", JSON.stringify(payload))

  const response = await fetch(`${copilotBaseUrl(state)}/responses`, {
    method: "POST",
    headers: copilotHeaders(state),
    body: JSON.stringify(payload),
  })

  if (!response.ok) {
    consola.error("Failed to create responses", response)
    throw new HTTPError("Failed to create responses", response)
  }

  if (payload.stream) {
    return streamSSE(c, async (stream) => {
      for await (const event of events(response)) {
        await stream.writeSSE(event as SSEMessage)
      }
    })
  }

  return c.json(await response.json())
}
