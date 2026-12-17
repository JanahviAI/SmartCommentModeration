import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

name = "distilroberta-base"
device = "cuda"

tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(device)

batch = tok(["You are great.", "You are an idiot."], padding=True, truncation=True,
            max_length=128, return_tensors="pt").to(device)

with torch.no_grad():
    out = model(**batch)

print("Logits shape:", tuple(out.logits.shape))
print("Device:", next(model.parameters()).device)
print("GPU memory used (MB):", round(torch.cuda.memory_allocated() / 1e6))