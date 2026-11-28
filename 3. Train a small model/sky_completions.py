# Save as sky_completions.py in the same folder as train.py.
# Run in your activated environment: python sky_completions.py

import json
from pathlib import Path

import tiktoken
import torch

from train import TinyTransformer


@torch.inference_mode()
def main():
    folder = Path(__file__).resolve().parent
    checkpoints = sorted((folder / "runs").glob("*/checkpoint.pt"))
    if not checkpoints:
        raise FileNotFoundError("No trained checkpoint found in runs/*/checkpoint.pt")

    checkpoint = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = TinyTransformer(**config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    torch.set_num_threads(1)

    encoding = tiktoken.get_encoding(checkpoint["tokenizer"])
    original_ids = checkpoint["internal_to_o200k"]
    internal_ids = {token: index for index, token in enumerate(original_ids)}

    prompt = "The sky is"
    prompt_ids = encoding.encode_ordinary(prompt)
    missing = [token for token in prompt_ids if token not in internal_ids]

    # The checkpoint has embeddings only for tokens observed during training.
    # For any unseen prompt token, use the mean learned input embedding.
    # The output vocabulary stays exactly as it was during training.
    if missing:
        pieces = [encoding.decode([token]) for token in missing]
        print(f"Using the mean input embedding for unseen prompt tokens: {pieces!r}")
        weights = model.tokens.weight
        fallback_id = len(original_ids)
        extended = torch.cat([weights, weights.mean(dim=0, keepdim=True)])
        model.tokens = torch.nn.Embedding.from_pretrained(extended)
        internal_ids.update({token: fallback_id for token in missing})

    # All 100 rows start with the same prompt. The random generator is seeded
    # once so that each row gets its own draws and the run is reproducible.
    history = torch.tensor([[internal_ids[token] for token in prompt_ids]] * 100)
    rng = torch.Generator().manual_seed(19)

    for _ in range(32):
        logits = model(history[:, -config["context"]:])[:, -1, :]
        next_tokens = torch.multinomial(logits.softmax(dim=-1), 1, generator=rng)
        history = torch.cat([history, next_tokens], dim=1)

    output = folder / "sky_completions.txt"
    with output.open("w", encoding="utf-8") as file:
        for number, row in enumerate(history[:, len(prompt_ids):].tolist(), start=1):
            continuation = encoding.decode([original_ids[index] for index in row])
            # Quoting preserves generated tabs and newlines within one numbered line.
            text = json.dumps(prompt + continuation, ensure_ascii=False)
            file.write(f"{number:03d}. {text}\n")

    print(f"Saved 100 completions to {output}")


if __name__ == "__main__":
    main()