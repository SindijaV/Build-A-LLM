"""Train a small CPU language model on the validated local token stream."""
import codecs
import csv
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

from prepare_tokens import prepare


BUDGET = 60.0
BATCH = 8
SAMPLE_LENGTH = 32
TRAIN_SEED = 1701
SAMPLE_SEED = 19


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, context, width=48, heads=4):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, width)
        self.positions = nn.Embedding(context, width)
        self.block = nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=width * 2, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size)
        self.register_buffer("future", torch.ones(context, context, dtype=torch.bool).triu(1))

    def forward(self, x):
        length = x.size(1)
        h = self.tokens(x) + self.positions(torch.arange(length))
        h = self.block(h, src_mask=self.future[:length, :length])
        return self.output(self.norm(h))


def choose_prompt(encoding, ids, to_internal):
    # Prefer a short beginning of an actual sentence, skipping web page headers.
    preview = encoding.decode(ids[:4096])
    for match in re.finditer(r"(?:^|(?<=[.!?])\s+)([A-Z][a-z]+(?: [A-Za-z']+){1,3})", preview):
        candidate = encoding.encode_ordinary(match.group(1))
        if all(i in to_internal for i in candidate):
            return candidate
    # Arbitrary corpora may have no sentence boundaries or capital letters.
    prefix = ids[:min(4, len(ids))]
    while len(prefix) < len(ids) and encoding.decode(prefix).endswith("\ufffd"):
        prefix = ids[:len(prefix) + 1]
    return prefix


@torch.inference_mode()
def sample(model, config, prompt, encoding, original_ids, to_internal, stage, step, file):
    model.eval()
    rng = torch.Generator().manual_seed(SAMPLE_SEED)
    history = [to_internal[i] for i in prompt]
    generated = []
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    print(f"\n[{stage} | step {step}] {encoding.decode(prompt)}", end="", flush=True)
    for _ in range(SAMPLE_LENGTH):
        x = torch.tensor([history[-config["context"]:]], dtype=torch.long)
        probs = model(x)[0, -1].softmax(dim=-1)
        internal = torch.multinomial(probs, 1, generator=rng).item()
        history.append(internal)
        token = original_ids[internal]
        generated.append(token)
        piece = decoder.decode(encoding.decode_single_token_bytes(token))
        print(piece, end="", flush=True)
    print(decoder.decode(b"", final=True), flush=True)
    record = dict(stage=stage, step=step, seed=SAMPLE_SEED, prompt=encoding.decode(prompt),
                  prompt_ids=prompt, generated_ids=generated, continuation=encoding.decode(generated))
    file.write(json.dumps(record, ensure_ascii=False) + "\n")
    file.flush()
    model.train()


def main():
    encoding, ids = prepare()
    original_ids = sorted(set(ids))
    to_internal = {token: i for i, token in enumerate(original_ids)}
    data = torch.tensor([to_internal[token] for token in ids])
    context = min(32, len(ids) - 1)
    config = dict(vocab_size=len(original_ids), context=context, width=48, heads=4)
    prompt = choose_prompt(encoding, ids, to_internal)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(TRAIN_SEED)
    model = TinyTransformer(**config).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    offsets = torch.arange(context + 1)
    run = Path(__file__).resolve().parent / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True)
    print(f"Saving run to {run.resolve()}", flush=True)
    losses = []
    elapsed = 0.0
    step = 0
    with (run / "training_log.csv").open("w", newline="") as log, (
        run / "samples.jsonl"
    ).open("w", encoding="utf-8") as samples:
        writer = csv.writer(log)
        writer.writerow(["step", "loss", "elapsed_training_seconds", "tokens_per_second"])
        sample(model, config, prompt, encoding, original_ids, to_internal, "before", step, samples)
        print("step | loss | elapsed time | tokens/second", flush=True)
        while elapsed < BUDGET:
            start = time.perf_counter()
            starts = torch.randint(len(data) - context, (BATCH, 1))
            window = data[starts + offsets]
            optimizer.zero_grad(set_to_none=True)
            logits = model(window[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), window[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            value = loss.item()
            duration = time.perf_counter() - start
            elapsed += duration
            step += 1
            speed = BATCH * context / duration
            writer.writerow([step, value, elapsed, speed])
            log.flush()
            losses.append(value)
            print(f"{step} | {value:.4f} | {elapsed:.2f}s | {speed:,.0f}", flush=True)
            if step % 20 == 0:
                sample(model, config, prompt, encoding, original_ids, to_internal, "periodic", step, samples)
        sample(model, config, prompt, encoding, original_ids, to_internal, "final", step, samples)

    torch.save(dict(model_state=model.state_dict(), config=config, tokenizer=encoding.name,
                    internal_to_o200k=original_ids, prompt_ids=prompt, step=step,
                    training_seconds=elapsed, train_seed=TRAIN_SEED, sample_seed=SAMPLE_SEED),
               run / "checkpoint.pt")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, step + 1), losses, linewidth=0.9)
    ax.set(xlabel="Optimizer update", ylabel="Next-token cross-entropy loss",
           title="FineWeb training loss")
    fig.tight_layout()
    fig.savefig(run / "loss.png", dpi=150)
    plt.close(fig)
    print(f"Finished. Outputs are in {run.resolve()}", flush=True)


if __name__ == "__main__":
    main()
