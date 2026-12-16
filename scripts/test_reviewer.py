from llm.reviewer import review

examples = [
    "Thanks for the detailed explanation, this fixed my bug.",
    "Nobody asked for your stupid opinion, go away.",
    "Honestly that's just what I'd expect from people like you.",
]

for text in examples:
    print(review(text), "<-", text)