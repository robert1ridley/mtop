import torch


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


@torch.no_grad()
def evaluate(model, dataloader, tok, device="cpu", max_len=128):
    model.eval()
    preds, golds = [], []
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        for i in range(input_ids.size(0)):
            enc = {
                "input_ids": input_ids[i].unsqueeze(0),
                "attention_mask": attention_mask[i].unsqueeze(0)
            }
            ys = torch.tensor([[tok.convert_tokens_to_ids("<BOS>")]], device=device)

            for t in range(max_len):
                tgt_attn = torch.ones_like(ys)
                out = model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    tgt_input_ids=ys,
                    tgt_attention_mask=tgt_attn,
                    src_token_ids_for_scatter=enc["input_ids"],
                    labels=None,
                )
                logits = out["logits"][:, -1, :]
                next_id = torch.argmax(logits, dim=-1)
                ys = torch.cat([ys, next_id.unsqueeze(1)], dim=1)
                if next_id.item() == tok.convert_tokens_to_ids("<EOS>"):
                    break

            pred_str = tok.decode(ys.squeeze(0).tolist(), skip_special_tokens=True)
            gold_str = tok.decode(batch["labels"][i].tolist(), skip_special_tokens=True)
            preds.append(pred_str)
            golds.append(gold_str)

    em = exact_match(preds, golds)
    ia = intent_accuracy(preds, golds)
    return {"exact_match": em, "intent_acc": ia}



