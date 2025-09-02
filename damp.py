from transformers import AutoModel, AutoTokenizer
from datasets import load_dataset, DatasetDict
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn as nn
from tqdm import tqdm
import pandas as pd
from models.pointer_generator import PointerGeneratorParser
from utils.evals import evaluate, evaluate_with_outputs


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_name = "bert-base-multilingual-cased"  # or "xlm-roberta-base"
tok = AutoTokenizer.from_pretrained(model_name)

encoder = AutoModel.from_pretrained(model_name)

PAD_ID = tok.pad_token_id
BOS_ID = tok.convert_tokens_to_ids("<BOS>")
EOS_ID = tok.convert_tokens_to_ids("<EOS>")

special_tokens = {"additional_special_tokens": ["<BOS>", "<EOS>", "[IN:", "[SL:", "]"]}
tok.add_special_tokens(special_tokens)
encoder.resize_token_embeddings(len(tok))  # expand embeddings for new tokens
model = PointerGeneratorParser(
    encoder=encoder,
    vocab_size=len(tok),
    d_model=encoder.config.hidden_size,
    nhead=encoder.config.num_attention_heads,
    num_layers=4,  # start smaller for a sanity check
    dim_feedforward=4 * encoder.config.hidden_size,
    pad_id=PAD_ID,
).to(device)


def linearize_parse(dcp_form: str) -> str:
    """
    Convert the structured DCP form into a sequence of tokens.
    Example: "[IN:GET_WEATHER [SL:DATE tomorrow]]"
    """
    return dcp_form  # keep as-is, tokenizer will split (since you added special tokens)


def preprocess_example(example, tok, max_src_len=64, max_tgt_len=128, pad_id=0):
    # encode source utterance (keep CLS/SEP from tokenizer if desired)
    src_enc = tok(
        example["utterance"],
        truncation=True,
        padding="max_length",
        max_length=max_src_len,
        return_tensors="pt"
    )

    # encode target parse (without CLS/SEP)
    tgt_tokens = ["<BOS>"] + tok.tokenize(example["dcp_form"]) + ["<EOS>"]
    tgt_ids = tok.convert_tokens_to_ids(tgt_tokens)

    # pad target
    if len(tgt_ids) < max_tgt_len:
        tgt_ids = tgt_ids + [pad_id] * (max_tgt_len - len(tgt_ids))
    else:
        tgt_ids = tgt_ids[:max_tgt_len]

    labels = tgt_ids[1:] + [pad_id]  # shift for teacher forcing

    return {
        "input_ids": src_enc["input_ids"].squeeze(),
        "attention_mask": src_enc["attention_mask"].squeeze(),
        "tgt_input_ids": torch.tensor(tgt_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def prepare_mtop_datasets(tok, bos_id, eos_id):
    ds = load_dataset("WillHeld/mtop")
    # df = ds["eval_en"].to_pandas()
    # pd.set_option('display.max_colwidth', None)
    # print(df[['utterance', 'dcp_form']].head())
    # print(df[['utterance', 'dcp_form']].sample(5))
    # exit()


    processed = {}

    # English splits (train/val/test)
    for split in ["train_en", "eval_en", "test_en"]:
        processed[split] = ds[split].map(
            # lambda ex: preprocess_example(ex, tok, bos_id, eos_id),
            lambda ex: preprocess_example(ex, tok),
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
        # metrics = evaluate(model, val_loader, tok, device=device)

        metrics, input_ids, preds, golds = evaluate_with_outputs(model, val_loader, tok, device=device, max_len=64, return_outputs=True)

        # ---- Print Summary ----
        print(f"\nEpoch {epoch:02d} | "
              f"Loss: {train_loss:.4f} | "
              f"EM: {metrics['exact_match']:.4f} | "
              f"Intent Acc: {metrics['intent_acc']:.4f}")

        # ---- Show some predictions ----
        for i in range(min(3, len(preds))):
            print(f"\nExample {i}:")
            print("Source:", tok.decode(input_ids[i]))
            print("Gold:  ", golds[i])
            print("Pred:  ", preds[i])
        print("-" * 60)


def debug_train_model(model, train_dataset, tok, pad_id, num_epochs=5, batch_size=4):
    """
    Debugging training loop on a tiny subset (20 examples).
    After each epoch, prints predictions vs gold.
    """
    # Take a small slice of training data
    tiny_data = list(train_dataset)[:2000]
    tiny_loader = DataLoader(
        tiny_data,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda x: collate_fn(x, pad_id),
    )

    optimizer = optim.AdamW(model.parameters(), lr=5e-5)
    model.to(device)

    for epoch in range(1, num_epochs+1):
        # ---- Train ----
        train_loss = train_one_epoch(model, tiny_loader, optimizer, epoch=epoch)

        # ---- Evaluate on same tiny set ----
        metrics, input_ids, preds, golds = evaluate_with_outputs(model, tiny_loader, tok, device=device, max_len=64, return_outputs=True)

        # ---- Print Summary ----
        print(f"\nEpoch {epoch:02d} | "
              f"Loss: {train_loss:.4f} | "
              f"EM: {metrics['exact_match']:.4f} | "
              f"Intent Acc: {metrics['intent_acc']:.4f}")

        # ---- Show some predictions ----
        for i in range(min(3, len(preds))):
            print(f"\nExample {i}:")
            print("Source:", tok.decode(input_ids[i]))
            print("Gold:  ", golds[i])
            print("Pred:  ", preds[i])
        print("-" * 60)


if __name__ == "__main__":
    print("BOS:", tok.convert_tokens_to_ids("<BOS>"))
    print("EOS:", tok.convert_tokens_to_ids("<EOS>"))
    print("UNK:", tok.unk_token_id)
    # debug_train_model(model, eng_data["train_en"], tok, PAD_ID, num_epochs=20, batch_size=4)
    train_model(model, train_loader, val_loader, tok, num_epochs=20, lr=5e-5)
