from router import route

examples = [
    "Thank you, this was really helpful!",
    "You are an idiot and everyone knows it.",
    "Email me at someone@example.com",
    "I DISAGREE WITH THIS COMPLETELY",
]

for text in examples:
    print(route(text), "<-", text)