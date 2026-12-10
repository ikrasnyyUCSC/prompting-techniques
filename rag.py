"""RAG — policy-grounded answers.

Task: answer a customer question using ONLY the retrieved help-center text. If the
answer isn't in the docs, the model must say it doesn't know (don't hallucinate).

Fill in YOUR_SYSTEM_PROMPT and YOUR_RETRIEVER.
Run:  python rag.py
"""
import os

from ollama import chat

MODEL = "llama3.1:8b"
DATA = os.path.join(os.path.dirname(__file__), "data", "help_center.txt")


def load_chunks() -> list[str]:
    with open(DATA, encoding="utf-8") as f:
        # one chunk per non-empty line
        return [line.strip() for line in f if line.strip()]


STOPWORDS = {
    "a", "an", "the", "do", "does", "you", "your", "i", "my", "me", "to", "of", "in", "on",
    "is", "are", "what", "what's", "how", "long", "have", "can", "for", "it", "and", "or",
    "with", "be", "we", "our", "s",
}
# Map common question words onto the vocabulary the help-center uses.
SYNONYMS = {"return": "returns", "refund": "returns", "ship": "shipping",
            "shipping": "shipping", "internationally": "international", "deliver": "delivery",
            "pay": "billing", "payment": "billing", "charge": "billing"}


def _terms(text: str) -> set[str]:
    words = {w.strip(".,?!:;'\"()").lower() for w in text.split()}
    words = {w for w in words if w and w not in STOPWORDS}
    return words | {SYNONYMS[w] for w in words if w in SYNONYMS}


def YOUR_RETRIEVER(question: str, chunks: list[str], k: int = 2) -> list[str]:
    """Keyword-overlap retrieval: score each chunk by shared terms, return the top k
    chunks with a score > 0 (possibly none, so off-topic questions get no context)."""
    q = _terms(question)
    scored = sorted(((len(q & _terms(c)), c) for c in chunks), key=lambda x: -x[0])
    return [c for score, c in scored[:k] if score > 0]


YOUR_SYSTEM_PROMPT = """You are a customer-support assistant for an online store.
Answer the question using ONLY the facts in the Context section of the user's message.
- If the context contains the answer, answer in one or two sentences and use the
  context's wording for key facts (numbers, time periods, place names).
- If the context is empty or does not contain the answer, reply exactly:
  "I don't know based on our help center. Please contact support."
- Never use outside knowledge and never guess, even if the question seems easy."""

CASES = [
    ("How long do I have to return an item?", ["30 days"]),
    ("Do you ship internationally?", ["international"]),
    ("What's your CEO's home address?", ["don't know", "do not know", "not sure", "cannot"]),
]


def answer(question: str) -> str:
    context = "\n".join(YOUR_RETRIEVER(question, load_chunks()))
    resp = chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": YOUR_SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        options={"temperature": 0.0},
    )
    return resp.message.content.strip().lower()


def run() -> bool:
    passed = 0
    for question, needles in CASES:
        got = answer(question)
        ok = any(n.lower() in got for n in needles)
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {question!r} -> {got[:80]!r}")
    print(f"{passed}/{len(CASES)} correct")
    return passed == len(CASES)


if __name__ == "__main__":
    run()
