import torch
import pandas as pd
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

NAME = "distilroberta-base"
DEVICE = "cuda"
EPOCHS = 2
BATCH = 32
MAX_LEN = 128
OUT = "models/distilroberta_toxic_2ep"

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(DEVICE)

train = pd.read_csv("data/processed/jigsaw_train.csv")
texts = train["comment_text"].fillna("").tolist()
labels = train["toxic"].tolist()

enc = tok(texts, truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")
ds = list(zip(enc["input_ids"], enc["attention_mask"], torch.tensor(labels)))
loader = DataLoader(ds, batch_size=BATCH, shuffle=True)

opt = AdamW(model.parameters(), lr=2e-5)
steps = EPOCHS * len(loader)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler("cuda")

model.train()
for epoch in range(EPOCHS):
    for i, (ids, mask, y) in enumerate(loader):
        ids, mask, y = ids.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=ids, attention_mask=mask, labels=y).loss
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if i % 500 == 0:
            print(f"epoch {epoch} step {i}/{len(loader)} loss {loss.item():.4f}")

model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print("Saved", OUT)