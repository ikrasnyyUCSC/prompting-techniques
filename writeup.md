# Week 3 Writeup — Prompting Techniques

**Model:** `llama3.1:8b` via local Ollama (Intel Mac, CPU). Every script was run once with
the original empty prompt (baseline) and once with the final prompt.

| Technique | Baseline (empty prompt) | Final |
|---|---|---|
| K-shot | 0/4 | **4/4** |
| Chain-of-thought | 0/3 | **3/3** |
| Tool calling | PASS | **PASS** |
| RAG | 2/3 (both "passes" were hallucinated) | **3/3** |

---

## 1. K-shot prompting (`k_shot_prompting.py`)

**Final prompt** (abridged; full text is in the file): a router role, the 5 allowed labels
with one-line definitions, *"Reply with ONLY the label: one lowercase word"*, then 8 labeled
examples, at least one per label and two for the confusable billing/shipping cases:
```
Message: I was billed for a subscription I cancelled last month.
Label: billing
Message: My tracking number hasn't updated since Monday.
Label: shipping
Message: The jacket is too small, can I swap it for a large?
Label: returns
...
```

**Sample:** `"I want to send the shoes back for a refund."` → `returns`. This one is a trap
because it says "refund", which could mean billing. The definitions put "refund on an item"
under returns, and an example backs that up.

**What changed:** with no prompt, all 4 replies were long helpful paragraphs asking
follow-up questions (0/4). The examples fixed the **output format**, and the definitions
settled the **borderline labels**.

## 2. Chain-of-thought (`chain_of_thought.py`)

**Final prompt** (abridged): "Think step by step." Then three numbered checks, each with
an explicit default when the order doesn't mention it:
1. Days ≤ 30.
2. Unused / original condition.
3. Not final sale.

Then *"refund only if ALL three pass"*, a fixed one-line-per-check format, and *"the last
line must be exactly `DECISION: YES` or `DECISION: NO`"*.

**Sample:** `"Bought 5 days ago but it was a final-sale item."` → ends with
`DECISION: NO` (expected NO). The check that fails is #3, final sale.

**What changed:** the baseline gave free-form answers with no parsable decision (0/3). The
checklist made the reasoning follow the policy, the defaults stopped it from rejecting
orders over unstated facts, and the fixed last line made the answer machine-readable (3/3).

## 3. Tool calling (`tool_calling.py`)

**Final prompt + tool schema:**
- Tool description: *"Look up the current status of a customer's order… Call this whenever
  the customer asks about an order and gives an order number."*
- `order_id` description: *"The order number exactly as the customer wrote it, digits only,
  without '#' or the word 'order' (e.g. '4412')."*
- System prompt: *"You do NOT know the status of any order yourself… you must first call
  get_order_status… Never guess or invent an order status."*

**Sample:** `"Hi, can you check on order 4412 for me?"` → tool call
`get_order_status(order_id="4412")` → result `shipped, arriving Friday` → final answer
based on that result.

**What changed:** honestly, little in the check itself. llama3.1:8b already called the tool
with an empty prompt, because the function name alone was a strong hint. The descriptions
pin down the **argument format** ("4412", not "#4412" or "order 4412"). The system prompt
covers the failure the check doesn't test: answering from imagination instead of calling
the tool.

## 4. RAG (`rag.py`)

**Retriever:** keyword overlap after removing stopwords, plus a small synonym map
(`refund→returns`, `ship→shipping`, `internationally→international`). It returns the top 2
chunks with score > 0, so an off-topic question gets **no** context.

**Final prompt:** *"Answer using ONLY the facts in the Context… use the context's wording
for key facts… If the context is empty or does not contain the answer, reply exactly: 'I
don't know based on our help center. Please contact support.' Never use outside
knowledge and never guess."*

**Sample:** `"How long do I have to return an item?"` → *"You may return most items within
30 days of delivery for a full refund."* `"What's your CEO's home address?"` → *"I don't
know based on our help center. Please contact support."*

**What changed:** the baseline "passed" 2 of 3 by luck. It answered *"the return policy
varies depending on the store"* and invented an international-shipping claim. It refused
the CEO question in its own words, which didn't match the required refusal. Grounding plus
an exact refusal string turned plausible-sounding guesses into answers taken from the help
center.

---

## What I learned

Across all four techniques the model already "knew" how to do the task: with empty prompts it
understood every question, but it answered in the wrong shape (a paragraph instead of a label, no
parsable decision) or filled gaps with confident guesses (an invented return policy). That is why
LLMs are good at structured tasks once the structure is spelled out: a fixed label set, a required
last line, a tool schema and an exact refusal string each shrink the space of acceptable outputs
until code can check them. Examples did more than instructions for edge cases like "refund" meaning
returns, and chain-of-thought only became reliable when I gave it the actual checklist instead of
just saying "think step by step." The biggest lesson was the RAG baseline scoring 2/3 while
hallucinating: a passing check is not the same as a correct answer, so I have to read the outputs,
not just the score.
