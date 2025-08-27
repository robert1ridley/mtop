import torch
import torch.nn as nn
import torch.nn.functional as F


class PointerGeneratorParser(nn.Module):
    def __init__(
        self,
        encoder,
        vocab_size,
        d_model=768,
        nhead=12,
        num_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        pad_id=0,
    ):
        super().__init__()
        self.encoder = encoder
        self.pad_id = pad_id

        # Decoder embedding + positional encoding
        self.tok_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_embed = nn.Embedding(2048, d_model)  # enough for your max target length

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # Generator head (vocab projection)
        self.vocab_proj = nn.Linear(d_model, vocab_size)

        # Copy attention: we’ll use dot attention (q·k) with a learned linear
        self.attn_q = nn.Linear(d_model, d_model, bias=False)
        self.attn_k = nn.Linear(d_model, d_model, bias=False)

        # p_gen gate (scalar in [0,1]) from decoder state + context + input embedding
        self.p_gen_lin = nn.Linear(d_model * 3, 1)

    def _positional_encoding(self, x):
        # x: [B, T, D]
        B, T, D = x.size()
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        return x + self.pos_embed(pos)

    def forward(
        self,
        input_ids,          # [B, S]
        attention_mask,     # [B, S]
        tgt_input_ids,      # [B, T] (teacher forcing input, shifted right)
        tgt_attention_mask, # [B, T]
        src_token_ids_for_scatter=None,  # [B, S] (same as input_ids, but ensure not changed by padding)
        labels=None,        # [B, T] (next-token labels)
    ):
        B, S = input_ids.size()
        _, T = tgt_input_ids.size()

        # --- Encoder ---
        enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # [B, S, D]

        # --- Decoder embeddings with positions ---
        dec_in = self.tok_embed(tgt_input_ids)  # [B, T, D]
        dec_in = self._positional_encoding(dec_in)

        # Causal mask for decoder self-attention
        # shape must be [T, T] for batch_first=True
        causal_mask = torch.full((T, T), float("-inf"), device=input_ids.device)
        causal_mask = torch.triu(causal_mask, diagonal=1)

        # --- Decoder ---
        dec_out = self.decoder(
            tgt=dec_in,
            memory=enc_out,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=(tgt_attention_mask == 0),
            memory_key_padding_mask=(attention_mask == 0),
        )  # [B, T, D]

        # --- Generator (vocab) distribution ---
        vocab_logits = self.vocab_proj(dec_out)              # [B, T, V]
        vocab_dist = F.softmax(vocab_logits, dim=-1)         # [B, T, V]

        # --- Copy attention over encoder states ---
        # queries from decoder, keys from encoder
        q = self.attn_q(dec_out)                             # [B, T, D]
        k = self.attn_k(enc_out)                             # [B, S, D]
        attn_scores = torch.bmm(q, k.transpose(1, 2))        # [B, T, S]
        # mask out encoder paddings
        enc_mask = (attention_mask == 0).unsqueeze(1).expand(B, T, S)  # [B, T, S]
        attn_scores = attn_scores.masked_fill(enc_mask, float("-inf"))
        copy_dist_pos = F.softmax(attn_scores, dim=-1)       # [B, T, S]  (distribution over source positions)

        # --- Compute context vector for p_gen ---
        context = torch.bmm(copy_dist_pos, enc_out)          # [B, T, D]

        # --- p_gen gate ---
        # Use decoder state, context, and current decoder input embedding
        p_gen = torch.sigmoid(self.p_gen_lin(torch.cat([dec_out, context, dec_in], dim=-1)))  # [B, T, 1]

        # --- Scatter copy distribution to vocab space ---
        # src_token_ids_for_scatter should be token IDs in the SAME vocab as vocab_dist
        if src_token_ids_for_scatter is None:
            src_token_ids_for_scatter = input_ids
        V = vocab_dist.size(-1)
        copy_dist_vocab = torch.zeros(B, T, V, device=input_ids.device)
        # scatter_add: add copy prob at the vocab index of each source token
        # expand indices to [B, T, S, 1] so gather/scatter over last dim
        copy_dist_vocab.scatter_add_(
            dim=2,
            index=src_token_ids_for_scatter.unsqueeze(1).expand(B, T, S),
            src=copy_dist_pos,
        )  # [B, T, V]

        # --- Final distribution ---
        final_dist = p_gen * vocab_dist + (1 - p_gen) * copy_dist_vocab  # [B, T, V]

        loss = None
        if labels is not None:
            # ignore index at pad positions
            loss = F.nll_loss(
                torch.log(final_dist + 1e-8).transpose(1, 2),  # [B, V, T]
                labels,                                        # [B, T]
                ignore_index=self.pad_id,
                reduction="mean",
            )
        return {"loss": loss, "logits": torch.log(final_dist + 1e-8)}
