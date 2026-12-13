// Lovable / Supabase edge function: the hosted demo's only server-side piece. The agent loop,
// memory store and tools run in the browser; this forwards their chat-completions calls to the
// HF Inference Endpoint with the HF token, which never reaches the browser.
//
// Secrets (set in Lovable, never in the repo): HF_TOKEN, ENDPOINT_URL (the endpoint's URL, with
// or without /v1). Optional: ALLOWED_ORIGINS, comma-separated, to accept only the demo's own site.
//
// The function is public (verify_jwt = false in supabase/config.toml): it serves only the demo's
// model, caps output tokens and request size, and the endpoint itself scales to zero under a
// budget cap (memory-agent/serving/hf_endpoint).

const MODEL = "memory-agent"; // vLLM --served-model-name
const MAX_TOKENS = 1024; // as in the eval
const MAX_BODY_BYTES = 256_000;

const allowed = (Deno.env.get("ALLOWED_ORIGINS") ?? "")
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);

function cors(origin: string | null): Record<string, string> {
  const ok = !allowed.length || (origin !== null && allowed.includes(origin));
  return {
    "Access-Control-Allow-Origin": ok ? (origin ?? "*") : "null",
    "Access-Control-Allow-Headers": "authorization, apikey, content-type, x-client-info",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    Vary: "Origin",
  };
}

function json(status: number, body: unknown, headers: Record<string, string>): Response {
  return new Response(JSON.stringify(body), { status, headers: { ...headers, "Content-Type": "application/json" } });
}

Deno.serve(async (req) => {
  const origin = req.headers.get("Origin");
  const headers = cors(origin);
  if (req.method === "OPTIONS") return new Response(null, { headers });
  if (req.method !== "POST") return json(405, { error: "POST only" }, headers);
  if (allowed.length && (origin === null || !allowed.includes(origin))) return json(403, { error: "origin not allowed" }, headers);

  const token = Deno.env.get("HF_TOKEN");
  const endpoint = (Deno.env.get("ENDPOINT_URL") ?? "").replace(/\/+$/, "").replace(/\/v1$/, "");
  if (!token || !endpoint) return json(500, { error: "HF_TOKEN or ENDPOINT_URL is not set" }, headers);

  const raw = await req.text();
  if (raw.length > MAX_BODY_BYTES) return json(413, { error: "request too large" }, headers);
  let body: Record<string, unknown>;
  try {
    body = JSON.parse(raw);
  } catch {
    return json(400, { error: "body is not JSON" }, headers);
  }
  const forwarded = {
    model: MODEL,
    messages: body.messages,
    tools: body.tools,
    tool_choice: body.tools ? (body.tool_choice ?? "auto") : undefined,
    temperature: typeof body.temperature === "number" ? body.temperature : 0,
    max_tokens: Math.min(Number(body.max_tokens) || MAX_TOKENS, MAX_TOKENS),
  };

  // A scaled-to-zero endpoint answers 503 while it starts (a few minutes); the app shows the error
  // and the user retries.
  const upstream = await fetch(`${endpoint}/v1/chat/completions`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
    body: JSON.stringify(forwarded),
  });
  return new Response(await upstream.text(), {
    status: upstream.status,
    headers: { ...headers, "Content-Type": upstream.headers.get("Content-Type") ?? "application/json" },
  });
});
