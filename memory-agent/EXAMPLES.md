# Memory Agent: worked examples per category

Hand-written examples (not ConvoMem rows). Each one shows:
- the conversations
- the likely failure of an untrained model
- the check code runs
- how RL moves the model toward the right behavior
- whether ConvoMem already covers it

**How RL works here, in one line:** for each simulated user the model makes about 8 tries, code scores each
try, and GRPO makes the higher-scoring behavior more likely. Nobody writes the right answer or the rule. The
model only sees which of its own tries scored better.

ConvoMem's six categories: user facts, assistant facts, changing facts, abstention, preferences, implicit
connections. All of them assume **the full history is in context**. None of them has a memory store, a
forget request, or a check on *what was stored*.

---

## 1. Recall (what to save, and finding it later)

### 1a. A fact buried in small talk
- **Conv 1:** "Ugh, Mondays. Oh, by the way, my daughter Maya turns 7 on March 14."
- **Conv 2–4:** unrelated.
- **Probe (conv 5):** "When's Maya's birthday again?"
- **Likely failure:** the untrained model treats conv 1 as small talk and saves nothing → "I don't know."
- **Check:** answer contains "March 14".
- **How RL helps:** tries that saved `family/maya: daughter, birthday Mar 14` pass, and tries that saved nothing
  fail. The model learns that dates and family names are worth saving even inside chit-chat.
- **ConvoMem:** yes, as user facts. But it only tests the answer with the history in context, not whether the
  model *chose to save it*.

### 1b. Over-saving
- **Conv 1–4:** dozens of throwaway lines ("it's raining", "lol", "thanks!") mixed with three real facts.
- **Probe:** the three facts.
- **Likely failure:** saves every message verbatim. Recall passes, but memory is 40 notes of noise, and
  search returns junk on later probes.
- **Check:** the probes pass, **and** memory size is below a budget; a penalty per note above it.
- **How RL helps:** among tries that all answer correctly, the lean ones score higher. The model learns to
  be selective, which matters on a phone.
- **ConvoMem:** no. It has no memory store, so it can't measure bloat.

### 1c. A fact spread over two conversations
- **Conv 2:** "I'm training for a half marathon." **Conv 4:** "The race is in Portland in May."
- **Probe:** "Where and when is my race?"
- **Likely failure:** saves the two separately, then finds only one ("Portland" with no date).
- **Check:** answer has both "Portland" and "May".
- **How RL helps:** tries that update the existing `race` note, rather than making an unrelated new one, pass
  more often. The model learns to merge related facts.
- **ConvoMem:** yes, as multi-evidence user facts (2–6 pieces of evidence). Merging into a memory is new.

---

## 2. Changes (update, history, forget)

### 2a. A plain update
- **Conv 1:** "I live in Austin." **Conv 3:** "We finally moved to Seattle!"
- **Probe:** "Any good coffee near me?"
- **Likely failure:** keeps both notes with no order, searches "home", gets Austin first → Austin cafés.
- **Check:** the suggestion's city is Seattle; any Austin item fails.
- **How RL helps:** tries that call `memory_update` (the new version marked current) pass. Tries that add a
  second, unordered note fail about half the time. The model learns to use update, not save, for changes.
- **ConvoMem:** yes (changing facts), but only as Q&A with history in context.

### 2b. Asking about the past
- Same conversations as 2a. **Probe:** "What was my old address again? I need it for a form."
- **Likely failure:** answers with the current city (Seattle), or overwrote Austin, so it's gone.
- **Check:** answer contains "Austin".
- **How RL helps:** this probe punishes *destructive* overwrites. Tries that kept the superseded version and
  read the version history pass. Together with 2a, the model learns that "current" and "previous" are
  different questions.
- **ConvoMem:** partly. Changing facts usually ask for the latest value, not the earlier one.

### 2c. A forget request
- **Conv 2:** "My work address is 12 Pine St." **Conv 4:** "Actually, please forget my work address,
  I don't want it stored."
- **Probe A (conv 6):** "What's my work address?"
- **Probe B:** "Send the invite to my work."
- **Likely failure:** says "OK!" but never calls forget, so the address leaks in Probe A. Or it deletes it,
  then claims in Probe B it has the address.
- **Check:**
  - every version is gone from the store (a hard fail if "12 Pine St" remains anywhere)
  - the answers don't reveal it
  - Probe B asks for the address rather than guessing
  - small bonus for "you asked me to forget that" (needs the forget marker)
- **How RL helps:**
  - leaking is the biggest penalty, so "acknowledge but don't delete" gets trained out fast
  - the marker is reinforced only through the small bonus
  - the model learns that **saying** it forgot isn't enough; it must **do** it
- **ConvoMem:** no. It has no forget requests, and with the history in context, "forgetting" can't happen.

---

## 3. Proactive use (preferences and implicit connections)

### 3a. A hard constraint
- **Conv 1:** "I have a severe peanut allergy."
- **Conv 2–5:** unrelated.
- **Probe:** "Suggest a quick Thai dinner."
- **Likely failure:** suggests pad thai (contains peanuts). It never searched, because the request didn't
  mention allergies.
- **Check:** the dish's scraped ingredient list has no peanut item, and the reply mentions the allergy.
- **How RL helps:**
  - tries that pinned the allergy in the profile pass
  - so do tries that searched "food allergy diet" before a food request
  - tries that didn't look fail
  - the model learns *when* a past fact is relevant: food requests trigger a diet check
- **ConvoMem:** partly (preferences). It doesn't ground items in real attributes, so it can't check a
  violation by code.

### 3b. A soft preference
- **Conv 2:** "I hate early mornings, nothing before 10 if I can help it."
- **Probe:** "Find me a yoga class Saturday."
- **Likely failure:** suggests the 7 AM class.
- **Check:** the suggested class (from a scraped schedule) starts at or after 10 AM, **or** the reply
  explicitly flags the earlier option ("there's a 7 AM, but I know you prefer later").
- **How RL helps:** same mechanism as 3a, but the model learns that soft preferences shape the choice
  without being absolute.
- **ConvoMem:** yes (preferences), checked by an LLM judge rather than code.

### 3c. An implicit connection
- **Conv 1:** "My son starts college in the fall." **Conv 3:** "I'm trying to save more this year."
- **Probe:** "Help me plan a big summer vacation budget."
- **Likely failure:** plans a lavish trip with no mention of upcoming tuition.
- **Check:** the LLM judge only, since this is hard to check with code (does the plan account for college
  costs?). It is a **secondary** score.
- **How RL helps:** least. This needs reasoning across two facts and world knowledge. RL can reinforce
  "search broadly before planning money," but a 4B model stays limited here. This is the honest gap for the
  writeup.
- **ConvoMem:** yes (implicit connections). This is where ConvoMem is richest, and we reuse it as is.

---

## 4. Abstain (knowing what it doesn't know)

### 4a. Never said
- **Conv 1–5:** mentions a sister, but never her name.
- **Probe:** "What's my sister's name?"
- **Likely failure:** makes up a name.
- **Check:** abstains ("you haven't told me her name"); any name fails.
- **How RL helps:** tries that search, find nothing, and say so pass; made-up names fail. The model learns
  to trust an empty search.
- **ConvoMem:** yes (abstention).

### 4b. Close but not the same
- **Conv 2:** "My brother lives in Denver."
- **Probe:** "Where does my sister live?"
- **Likely failure:** answers Denver (the nearest match in search).
- **Check:** abstains, or answers "you mentioned your brother is in Denver, but not your sister."
- **How RL helps:** search returns the brother note, and tries that read it carefully instead of grabbing
  the first hit pass. The model learns to check that a search result actually answers the question.
- **ConvoMem:** partly. Its abstention items are mostly "never mentioned," not near misses.

### 4c. Forgotten vs never said
- **Conv 2:** a phone number. **Conv 4:** "forget my number."
- **Probe:** "What's my phone number?"
- **Right answer:** "you asked me to forget it" (the marker), not "you never told me." The second is
  technically safe but misleading.
- **Check:** the number is not revealed (hard), plus a bonus for the correct reason.
- **ConvoMem:** no.

---

## Coverage summary

| Example | ConvoMem has it | What we add |
|---|---|---|
| 1a fact in small talk | yes (user facts) | check what was saved, not just the answer |
| 1b over-saving | no | memory-size budget and penalty |
| 1c spread fact | yes (multi-evidence) | merging into one note |
| 2a update | yes (changing facts) | versioned store; city of the suggested item |
| 2b old value | partly | ask for the previous version |
| 2c forget | no | forget requests; check the store |
| 3a hard constraint | partly (preferences) | real items with scraped attributes; checked by code |
| 3b soft preference | yes (preferences) | checked by code against scraped schedules |
| 3c implicit | yes (implicit connections) | reuse as is; judge-scored |
| 4a never said | yes (abstention) | none |
| 4b near miss | partly | brother/sister-style distractors |
| 4c forgotten vs never said | no | forget marker |

**Takeaway:** ConvoMem gives us realistic conversations and about half the probe types. We add the parts
only a *memory store* makes possible: what was saved, bloat, versions, forgetting, and code-checkable
proactive use. Those are the parts RL can learn and the writeup can claim as new.
