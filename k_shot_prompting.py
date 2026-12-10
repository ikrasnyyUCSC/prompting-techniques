"""K-shot prompting — ticket classification.

Task: classify a customer message into one of: billing, shipping, returns,
technical, other. Use in-context EXAMPLES (k-shot) so the model outputs exactly the
label, lowercase, with no extra text.

Only edit YOUR_SYSTEM_PROMPT.
Run:  python k_shot_prompting.py
"""
from ollama import chat

MODEL = "llama3.1:8b"
NUM_RUNS = 5

YOUR_SYSTEM_PROMPT = """You are a ticket router for an online store's support desk.
Classify the customer's message into exactly one label:
billing, shipping, returns, technical, other

Definitions:
- billing: charges, payments, invoices, refunds already issued, promo codes
- shipping: delivery status, tracking, delays, addresses, lost packages
- returns: sending an item back, exchanges, asking for a refund on an item
- technical: the website or app not working, errors, login problems
- other: anything else

Reply with ONLY the label: one lowercase word, no punctuation, no explanation.

Examples:
Message: I was billed for a subscription I cancelled last month.
Label: billing
Message: My tracking number hasn't updated since Monday.
Label: shipping
Message: The jacket is too small, can I swap it for a large?
Label: returns
Message: I get a 500 error when I try to log in.
Label: technical
Message: Do you have a physical store in Chicago?
Label: other
Message: The coupon code didn't apply and I paid full price.
Label: billing
Message: The package says delivered but it's not at my door.
Label: shipping
Message: How do I print a return label for my blender?
Label: returns"""

CASES = [
    ("My card was charged twice for order 4412.", "billing"),
    ("Where is my package? It's been two weeks.", "shipping"),
    ("I want to send the shoes back for a refund.", "returns"),
    ("The app crashes every time I open my cart.", "technical"),
]


def classify(system_prompt: str, message: str) -> str:
    resp = chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ],
        options={"temperature": 0.0},
    )
    return resp.message.content.strip().lower()


def run() -> bool:
    passed = 0
    for message, expected in CASES:
        got = classify(YOUR_SYSTEM_PROMPT, message)
        ok = got == expected
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {message!r} -> got {got!r}, expected {expected!r}")
    print(f"{passed}/{len(CASES)} correct")
    return passed == len(CASES)


if __name__ == "__main__":
    run()
