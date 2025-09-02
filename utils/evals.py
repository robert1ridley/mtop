import torch
from tqdm import tqdm


def exact_match(pred_strs, gold_strs):
    correct = sum(p.strip() == g.strip() for p, g in zip(pred_strs, gold_strs))
    return correct / len(gold_strs)


def extract_intent(parse_str):
    # parse_str like: "[ IN : GET_MESSAGE ... ]"
    toks = parse_str.split()
    for i, tok in enumerate(toks):
        if tok.startswith("IN:"):
            return tok
    return None


def intent_accuracy(pred_strs, gold_strs):
    correct = 0
    total = 0
    for p, g in zip(pred_strs, gold_strs):
        p_intent = extract_intent(p)
        g_intent = extract_intent(g)
        if g_intent is not None:
            total += 1
            if p_intent == g_intent:
                correct += 1
    return correct / total if total > 0 else 0


def clean_sequences(seq_ids, tok, eos_id, pad_id):
    # cut off at EOS if present
    if eos_id in seq_ids:
        seq_ids = seq_ids[: seq_ids.index(eos_id) + 1]

    # remove PAD tokens
    seq_ids = [t for t in seq_ids if t != pad_id]

    return tok.decode(seq_ids, skip_special_tokens=False).strip()


@torch.no_grad()
def evaluate(model, dataloader, tok, device="cpu", max_len=128, limit=None):
    model.eval()
    preds, golds = [], []

    total_batches = len(dataloader) if limit is None else min(len(dataloader), (limit // dataloader.batch_size) + 1)
    progress = tqdm(dataloader, total=total_batches, desc="Evaluating", leave=True)

    for step, batch in enumerate(progress, 1):
        if limit and len(preds) >= limit:
            break

        batch = {k: v.to(device) for k, v in batch.items()}
        B = batch["input_ids"].size(0)

        # Initialize with <BOS>
        ys = torch.full(
            (B, 1),
            tok.convert_tokens_to_ids("<BOS>"),
            dtype=torch.long,
            device=device,
        )

        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for t in range(max_len):
            tgt_attn = torch.ones_like(ys)
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                tgt_input_ids=ys,
                tgt_attention_mask=tgt_attn,
                src_token_ids_for_scatter=batch["input_ids"],
                labels=None,
            )
            logits = out["logits"][:, -1, :]  # [B, V]
            next_id = torch.argmax(logits, dim=-1)  # [B]
            ys = torch.cat([ys, next_id.unsqueeze(1)], dim=1)

            # mark finished
            eos_id = tok.convert_tokens_to_ids("<EOS>")
            finished |= (next_id == eos_id)
            if finished.all():
                break

        # Decode predictions + golds
        batch_preds = tok.batch_decode(ys, skip_special_tokens=True)
        batch_golds = tok.batch_decode(batch["labels"], skip_special_tokens=True)

        preds.extend(batch_preds)
        golds.extend(batch_golds)

        # update progress bar
        progress.set_postfix({"decoded": len(preds)})

    # compute metrics
    em = exact_match(preds, golds)
    ia = intent_accuracy(preds, golds)

    return {
        "exact_match": em,
        "intent_acc": ia
    }


@torch.no_grad()
def decode_batch(model, batch, tok, device="cpu", max_len=64):
    """
    Batched greedy decoding with early stopping per sequence.
    """
    model.eval()
    B = batch["input_ids"].size(0)

    # init with <BOS>
    bos_id = tok.convert_tokens_to_ids("<BOS>")
    eos_id = tok.convert_tokens_to_ids("<EOS>")

    ys = torch.full((B, 1), bos_id, dtype=torch.long, device=device)  # [B, 1]
    finished = torch.zeros(B, dtype=torch.bool, device=device)        # [B]

    for t in range(max_len):
        tgt_attn = torch.ones_like(ys)

        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            tgt_input_ids=ys,
            tgt_attention_mask=tgt_attn,
            src_token_ids_for_scatter=batch["input_ids"],
            labels=None,
        )

        logits = out["logits"][:, -1, :]  # [B, V]
        next_id = torch.argmax(logits, dim=-1)  # [B]

        # for unfinished sequences, append next token; keep EOS for finished ones
        next_id = torch.where(finished, eos_id, next_id)
        ys = torch.cat([ys, next_id.unsqueeze(1)], dim=1)

        # update finished mask
        finished |= (next_id == eos_id)

        # if all finished, stop early
        if finished.all():
            break

    # Decode only up to first EOS for each sequence, and remove <BOS> token from output
    decoded = []
    for seq in ys.tolist():
        # Remove <BOS> token if present at the start
        if seq and seq[0] == bos_id:
            seq = seq[1:]
        if eos_id in seq:
            seq = seq[: seq.index(eos_id) + 1]
        decoded.append(tok.decode(seq, skip_special_tokens=False))

    return decoded


@torch.no_grad()
def evaluate_with_outputs(model, dataloader, tok, device="cpu", max_len=128, limit=None, return_outputs=False):
    model.eval()
    input_ids,preds, golds = [], [], []

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}

        # ✅ Use the new batched decoder
        batch_preds = decode_batch(model, batch, tok, device=device, max_len=max_len)


        # Golds (on CPU so we don’t leak GPU memory)
        eos_id = tok.convert_tokens_to_ids("<EOS>")
        pad_id = tok.pad_token_id
        batch_golds = [clean_sequences(seq, tok, eos_id, pad_id) for seq in batch["labels"].tolist()]

        input_ids.extend(batch["input_ids"].cpu())
        preds.extend(batch_preds)
        golds.extend(batch_golds)

    em = exact_match(preds, golds)
    ia = intent_accuracy(preds, golds)

    metrics = {"exact_match": em, "intent_acc": ia}
    return (metrics, input_ids, preds, golds) if return_outputs else metrics
