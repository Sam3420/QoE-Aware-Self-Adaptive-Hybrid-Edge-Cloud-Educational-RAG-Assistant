// Calls to the Python server. Every failure becomes an ApiError with the server's own words; nothing is substituted.
import type { Health, Step } from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    public status?: number,
    public interactionId?: string,
  ) {
    super(message);
  }
}

export const errorText = (error: unknown): string => (error instanceof Error ? error.message : String(error));

const UNREACHABLE = "Backend unavailable: cannot reach the server. Is it running?";

// Called when the server says the sign-in is missing or expired (HTTP 401), so the app can show the sign-in screen.
let signedOut: () => void = () => {};
export const onSignedOut = (handler: () => void) => {
  signedOut = handler;
};

async function send(path: string, init: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, { credentials: "same-origin", ...init });
  } catch {
    throw new ApiError(UNREACHABLE);
  }
  if (response.ok) return response;
  if (response.status === 401 && !path.startsWith("/auth/")) signedOut();
  let detail: unknown;
  try {
    detail = (await response.json()).detail;
  } catch {
    detail = response.statusText;
  }
  let message = `HTTP ${response.status}`;
  let interactionId: string | undefined;
  if (typeof detail === "string") {
    message = detail;
  } else if (Array.isArray(detail)) {
    message = detail.map((d) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`).join("; ");
  } else if (detail && typeof detail === "object") {
    const d = detail as { message?: string; interaction_id?: string };
    message = d.message ?? message;
    interactionId = d.interaction_id;
  }
  throw new ApiError(message, response.status, interactionId);
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body ?? {}),
});

export const api = {
  get: async <T>(path: string): Promise<T> => (await send(path, { method: "GET" })).json(),
  post: async <T>(path: string, body?: unknown): Promise<T> => (await send(path, json("POST", body))).json(),
  put: async <T>(path: string, body: unknown): Promise<T> => (await send(path, json("PUT", body))).json(),
};

export async function checkHealth(): Promise<Health> {
  const started = performance.now();
  try {
    await api.get("/health");
    return { ok: true, latency_ms: performance.now() - started };
  } catch (error) {
    return { ok: false, latency_ms: null, error: errorText(error) };
  }
}

/** Answer an interrupt and receive the answer text while the model writes it (JSON lines). */
export async function streamStep(
  threadId: string,
  body: unknown,
  onText: (token: string | null) => void, // null: that model route failed, discard what was shown
): Promise<Step> {
  const response = await send(`/agent-sessions/${threadId}/resume-stream`, json("POST", body));
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffered = "";
  for (;;) {
    const { done, value } = await reader.read();
    buffered += decoder.decode(value, { stream: !done });
    const lines = buffered.split("\n");
    buffered = lines.pop() ?? "";
    for (const line of lines) {
      if (!line) continue;
      const event = JSON.parse(line);
      if (event.step) return event.step as Step;
      onText(event.reset ? null : event.token);
    }
    if (done) throw new ApiError("The connection closed before the answer finished. Reload to see where it is.");
  }
}

export interface Heard {
  text: string;
  duration_s: number;
  latency_ms: number;
}

export async function transcribe(wav: Blob, learner: string | null, session: string | null): Promise<Heard> {
  const query = new URLSearchParams();
  if (learner) query.set("learner", learner);
  if (session) query.set("session", session);
  const init = { method: "POST", headers: { "Content-Type": "audio/wav" }, body: wav };
  return (await send(`/speech/stt?${query}`, init)).json();
}

export async function synthesize(body: unknown): Promise<Blob> {
  return (await send("/speech/tts", json("POST", body))).blob();
}
