# Hosting the demo on Lovable

The app is plain Vite + React + shadcn/ui, so Lovable can host it as is. The agent loop, the memory
store and the tools all run in the browser. The memory stays in the visitor's localStorage. The
one server-side piece is `supabase/functions/llm-proxy`, an edge function that forwards
chat-completions calls to the trained model on an HF Inference Endpoint. It holds the HF token, so
the token never reaches the browser.

```
browser (agent loop, store, tools) ──► llm-proxy (Lovable / Supabase) ──► HF Inference Endpoint (vLLM)
                                        holds HF_TOKEN                      memory-agent-qwen3-4b-rl300
```

Search is the app's original keyword search. The memory search's embedder isn't in the browser.

## 1. Put this folder in the Lovable-synced repo

`rahmansunny071/memory-agent-demo` doesn't exist yet (checked Dec 6), so create the project first.
In Lovable, choose **New project → Import from GitHub**, or create an empty project and use
**GitHub → Connect**, letting Lovable create `memory-agent-demo`. Then push this folder's contents
to the root of that repo, on a branch:

```bash
cd memory-agent/demo-app
git init -b lovable-hosted && git add . && git commit -m "memory agent demo: hosted model via llm-proxy"
git remote add origin https://github.com/rahmansunny071/memory-agent-demo.git
git fetch origin && git push origin lovable-hosted
```

Merge `lovable-hosted` into the branch Lovable tracks (usually `main`) once it builds. Don't push
`node_modules` (the `.gitignore` here excludes it) or any `.env*` file.

## 2. Turn on Supabase and set the secrets

In the Lovable project, connect Supabase (Lovable Cloud). Lovable then sets `VITE_SUPABASE_URL` for
the build, and the "Hosted (HF)" preset uses it. Deploy the `llm-proxy` function. Lovable deploys
`supabase/functions/*` and reads `supabase/config.toml`, which makes this function public
(`verify_jwt = false`).

Set these as Supabase **secrets** (Lovable: Cloud → Secrets). You enter them yourself. They never
go in the repo, the chat or a `VITE_` variable:

| Secret | Value |
| --- | --- |
| `HF_TOKEN` | an HF token that can call the endpoint (read access to the account is enough for a protected endpoint) |
| `ENDPOINT_URL` | the endpoint URL that `serving/hf_endpoint/endpoint.py status` prints, with or without `/v1` |
| `ALLOWED_ORIGINS` | optional: the demo's own URL(s), comma-separated, so other sites can't use the proxy |

## 3. Use it

Open the published app, then go to **Settings → Model endpoint → Hosted (HF): trained model**,
and leave the API key empty. The endpoint scales to zero after 15 idle minutes. The first request
after that waits through a cold start of a few minutes and may return a 503 meanwhile, so send it
again.

## Cost and limits

The endpoint is one L4 at $0.80/h, billed per minute while it runs, with a `serving` cap at HF in
`budget.py` ($3 test cap for now, refused at 80%). Run `endpoint.py meter` during a demo. It logs the spend and
pauses the endpoint at the cap, and `endpoint.py pause` stops it outright. The proxy serves only
the demo model, caps replies at 1,024 tokens and rejects bodies over 256 KB. With
`verify_jwt = false`, anyone who finds the function URL can call it until `ALLOWED_ORIGINS` is set.
