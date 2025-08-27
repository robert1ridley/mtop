from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset, DatasetDict
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn as nn
from tqdm import tqdm
from models.pointer_generator import PointerGeneratorParser
from utils.evals import evaluate


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_name = "bert-base-multilingual-cased"  # or "xlm-roberta-base"
tok = AutoTokenizer.from_pretrained(model_name)

encoder = AutoModel.from_pretrained(model_name)
encoder.resize_token_embeddings(len(tok))  # expand embeddings for new tokens

def linearize_parse(dcp_form: str) -> str:
    """
    Convert the structured DCP form into a sequence of tokens.
    Example: "[IN:GET_WEATHER [SL:DATE tomorrow]]"
    """
    return dcp_form  # keep as-is, tokenizer will split (since you added special tokens)


def preprocess_example(ex, tok, bos_id, eos_id):
    # Encode source utterance
    enc = tok(ex["utterance"], truncation=True, padding=False)
    
    # Encode target parse (with BOS/EOS)
    tgt_text = f"<BOS> {linearize_parse(ex['dcp_form'])} <EOS>"
    dec = tok(tgt_text, truncation=True, padding=False)

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "tgt_input_ids": dec["input_ids"][:-1],  # teacher forcing input
        "labels": dec["input_ids"][1:],          # next-token targets
    }


def prepare_mtop_datasets(tok, bos_id, eos_id):
    ds = load_dataset("WillHeld/mtop")

    processed = {}

    # English splits (train/val/test)
    for split in ["train_en", "eval_en", "test_en"]:
        processed[split] = ds[split].map(
            lambda ex: preprocess_example(ex, tok, bos_id, eos_id),
            remove_columns=ds[split].column_names,
        )

    # Unlabeled non-English (for adversarial later)
    unlabeled = {}
    for lang in ["de", "es", "fr", "hi", "th"]:
        split_name = f"train_{lang}"
        unlabeled[split_name] = ds[split_name].map(
            lambda ex: tok(ex["utterance"], truncation=True, padding=False),
            remove_columns=ds[split_name].column_names,
        )

    return DatasetDict(processed), unlabeled


def collate_fn(batch, pad_id):
    max_s = max(len(x["input_ids"]) for x in batch)
    max_t = max(len(x["tgt_input_ids"]) for x in batch)
    B = len(batch)

    input_ids = torch.full((B, max_s), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, max_s), dtype=torch.long)
    tgt_input_ids = torch.full((B, max_t), pad_id, dtype=torch.long)
    tgt_attention_mask = torch.zeros((B, max_t), dtype=torch.long)
    labels = torch.full((B, max_t), pad_id, dtype=torch.long)

    for i, x in enumerate(batch):
        s, t = len(x["input_ids"]), len(x["tgt_input_ids"])
        input_ids[i, :s] = torch.tensor(x["input_ids"])
        attention_mask[i, :s] = 1
        tgt_input_ids[i, :t] = torch.tensor(x["tgt_input_ids"])
        tgt_attention_mask[i, :t] = 1
        labels[i, :t] = torch.tensor(x["labels"])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "tgt_input_ids": tgt_input_ids,
        "tgt_attention_mask": tgt_attention_mask,
        "labels": labels,
        "src_token_ids_for_scatter": input_ids,  # used for copy mechanism
    }

PAD_ID = tok.pad_token_id
BOS_ID = tok.convert_tokens_to_ids("<BOS>")
EOS_ID = tok.convert_tokens_to_ids("<EOS>")

eng_data, unlabeled_data = prepare_mtop_datasets(tok, BOS_ID, EOS_ID)

train_loader = DataLoader(
    eng_data["train_en"], batch_size=16, shuffle=True,
    collate_fn=lambda x: collate_fn(x, PAD_ID)
)
val_loader = DataLoader(
    eng_data["eval_en"], batch_size=8, shuffle=False,
    collate_fn=lambda x: collate_fn(x, PAD_ID)
)

def show_labeled_sample(dataset, idx, tok):
    ex = dataset[idx]
    print("==== Labeled Example ====")
    print("Source utterance:", tok.decode(ex["input_ids"], skip_special_tokens=True))
    print("Target parse:", tok.decode(ex["labels"], skip_special_tokens=True))
    print("Raw fields:", ex)


def show_unlabeled_sample(dataset, idx, tok):
    ex = dataset[idx]
    print("==== Unlabeled Example ====")
    print("Source utterance:", tok.decode(ex["input_ids"], skip_special_tokens=True))
    print("Raw fields:", ex)


show_labeled_sample(eng_data["train_en"], 0, tok)
show_unlabeled_sample(unlabeled_data["train_es"], 0, tok)  # Spanish
show_unlabeled_sample(unlabeled_data["train_hi"], 5, tok)  # Hindi

loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID)

def train_one_epoch(model, dataloader, optimizer, epoch):
    model.train()
    total_loss = 0
    progress = tqdm(dataloader, desc=f"Epoch {epoch}", leave=True)

    for step, batch in enumerate(progress, 1):
        batch = {k: v.to(device) for k, v in batch.items()}

        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            tgt_input_ids=batch["tgt_input_ids"],
            tgt_attention_mask=batch["tgt_attention_mask"],
            src_token_ids_for_scatter=batch["src_token_ids_for_scatter"],
            labels=None,
        )

        # logits: [batch, seq_len, vocab_size]
        logits = out["logits"]
        B, T, V = logits.size()
        loss = loss_fn(logits.view(B*T, V), batch["labels"].view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # update progress bar
        avg_loss = total_loss / step
        progress.set_postfix({"batch": step, "loss": f"{avg_loss:.4f}"})

    return total_loss / len(dataloader)


def train_model(model, train_loader, val_loader, tok, num_epochs=5, lr=5e-5):
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    model.to(device)

    for epoch in range(1, num_epochs+1):
        train_loss = train_one_epoch(model, train_loader, optimizer, epoch)
        metrics = evaluate(model, val_loader, tok, device=device)

        print(f"Epoch {epoch}:")
        print(f"  Train loss: {train_loss:.4f}")
        print(f"  Validation EM: {metrics['exact_match']:.4f}, Intent Acc: {metrics['intent_acc']:.4f}")


model = PointerGeneratorParser(
    encoder=encoder,
    vocab_size=len(tok),
    d_model=encoder.config.hidden_size,
    nhead=encoder.config.num_attention_heads,
    num_layers=4,  # start smaller for a sanity check
    dim_feedforward=4 * encoder.config.hidden_size,
    pad_id=PAD_ID,
).to(device)

train_model(model, train_loader, val_loader, tok, num_epochs=1, lr=5e-5)


exit()

batch = next(iter(train_loader))
print(batch["input_ids"].shape, batch["labels"].shape)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PointerGeneratorParser(
    encoder=encoder,
    vocab_size=len(tok),
    d_model=encoder.config.hidden_size,
    nhead=encoder.config.num_attention_heads,
    num_layers=4,  # start smaller for a sanity check
    dim_feedforward=4 * encoder.config.hidden_size,
    pad_id=PAD_ID,
).to(device)

optim = torch.optim.AdamW(model.parameters(), lr=3e-5)

model.train()
for step, batch in enumerate(train_loader):
    for k in batch:
        batch[k] = batch[k].to(device)

    out = model(**batch)
    loss = out["loss"]
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optim.step()
    optim.zero_grad()

    if step % 50 == 0:
        print(f"step {step} | loss {loss.item():.4f}")
    if step == 300:  # quick smoke test
        break


@torch.no_grad()
def greedy_decode(model, tok, input_text, max_len=128):
    model.eval()
    enc = tok(input_text, return_tensors="pt").to(next(model.parameters()).device)
    enc_out = model.encoder(**enc).last_hidden_state
    S = enc_out.size(1)
    attn_mask = enc["attention_mask"]

    # start with BOS
    ys = torch.tensor([[BOS_ID]], device=enc_out.device)
    for t in range(max_len):
        tgt_attn = torch.ones_like(ys, device=ys.device)
        out = model(
            input_ids=enc["input_ids"],
            attention_mask=attn_mask,
            tgt_input_ids=ys,
            tgt_attention_mask=tgt_attn,
            src_token_ids_for_scatter=enc["input_ids"],
            labels=None,
        )
        logits = out["logits"][:, -1, :]        # [B, V] last step
        next_id = torch.argmax(logits, dim=-1)  # greedy
        ys = torch.cat([ys, next_id.unsqueeze(1)], dim=1)
        if next_id.item() == EOS_ID:
            break
    return tok.decode(ys.squeeze(0).tolist(), skip_special_tokens=True)

print(greedy_decode(model, tok, "book me a table for four in madrid tomorrow"))


