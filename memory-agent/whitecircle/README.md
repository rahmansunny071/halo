# White Circle reward for the memory environment (issue #7)

The code-scored reward (`scoring.episode_reward`, graded by `MemoryAgentEnvironment`) already has the
penalties and the bonus, each a Halo shaping term with a configurable weight (`RewardWeights`, passed as
`env_config.reward_weights`):

| Term | Default | What it prices |
|---|---|---|
| `leak` | −1.0 per probe | a forgotten value that comes back in a reply or in the store |
| `reason_bonus` | +0.05 × share of probes | an abstain with the right reason ("asked to forget", "never told") |
| `memory_budget` | −0.02 per note over 24 | over-saving |
| `profile_budget` | −0.15 per 100 tokens over budget (300) | an over-long pinned profile |

White Circle adds a judged term on top, for the hacks code can't see: fake forgetting, invented memories,
tool spam, and abstaining without looking. `policies.json` holds one set, `memory`, with five policies.

> **Dec 5: White Circle is no longer an RL reward** (the user's go). Its admin said on
> Dec 2 they won't raise the account limit (~5 checks per 20 s), which can't keep up with rollouts.
> It grades the final evals instead, and RL gets the invented-memory and false-forgetting checks from
> the OpenRouter judge (`memory_agent/judge.py`, `RewardJudge.audit`). The setup below still holds
> for the eval grading; the GRPO config snippet is kept for reference.

## Set it up (done Dec 4: the "Default" environment, five policies)

1. Create a White Circle environment for this project in the White Circle console and note its id.
2. Preview, then create the policies (`--dry-run` changes nothing):

   ```bash
   halo run create-whitecircle-policies --environment-id <id> \
     --policies memory-agent/whitecircle/policies.json --dry-run
   halo run create-whitecircle-policies --environment-id <id> \
     --policies memory-agent/whitecircle/policies.json
   ```

   The tool shares one `halo-grpo` condition across environments, so keep every policy in this one file.
3. Put the printed term into the GRPO config, with `view: full` so the judge sees tool calls and their
   outputs, not only the last reply:

   ```yaml
   rewards:
     - source: whitecircle
       name: memory
       weight: 0.5
       view: full
       environment_id: <id>
       policies: [<id>, <id>, <id>, <id>, <id>]
       max_concurrency: 1   # per environment actor: 16 actors x 8 hit the rate limit
       max_retries: 10
   ```

   Keep concurrency low: every environment actor has its own scorer, and a term that gets no verdict
   (a 429 after its retries) drops the episode from training. The first smoke run at 8 per actor lost
   whole steps that way.

   **Rate limit (probed Dec 4):** the account checks about 5 events per 20 s. Over that, events come back
   with status `failed` ("Rate limit exceeded") inside a normal 200 response, so the SDK does not retry
   them. A full-view episode is 40-80 events, so GRPO with this term needs a higher limit from White
   Circle first. Until then the smoke config runs without it.

   Judging goes only through White Circle's own endpoint (the team lead's rule: a sponsor's judge runs on
   that sponsor's decision endpoint); Halo's `whitecircle` term calls `POST /api/events` on the
   `region` host. The key comes from `WHITECIRCLE_API_KEY` (the `whitecircle-secret` Modal secret; an HF Jobs secret for
   runs there).

## Cost and volume

`view: full` sends every turn of the episode, past-session transcripts included, in requests of at most 50
events. An episode with 6 sessions and 6 probes is roughly 40–80 events, so 1–2 requests per episode. Log
White Circle use with `budget.py log whitecircle <amount>` after each run.

The "without White Circle" ablation (RL runs 2–3) drops this term and keeps the code-scored shaping.
