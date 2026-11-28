"""Save beside train.py and run with the same Python environment."""
import json
import re
from collections import Counter
from pathlib import Path

import tiktoken
import torch

from prepare_tokens import CORPUS_PATH
from train import TinyTransformer


ROOT = Path(__file__).resolve().parent
# Restrict candidates to simple sentences with clear boundaries and 4–16 words.
WORD = r"[A-Za-z]+(?:['’-][A-Za-z]+)*"
SENTENCE = re.compile(
    rf"(?:^|(?<=[.!?])[ \t]+)([A-Z][a-zA-Z]*(?:[ ]+{WORD}){{3,15}}[.!?])(?=\s|$)",
    re.MULTILINE,
)


def choose_sentence(corpus, encoding, to_internal, context):
    counts = Counter()
    candidates = {}
    for match in SENTENCE.finditer(corpus):
        sentence = match.group(1)
        words = list(re.finditer(WORD, sentence))
        beginning = sentence[:words[2].end()]
        key = tuple(word.group().lower() for word in words[:3])
        counts[key] += 1
        if key in candidates:
            continue
        tokens = encoding.encode_ordinary(beginning)
        if len(tokens) <= context and all(token in to_internal for token in tokens):
            candidates[key] = sentence, beginning, [to_internal[t] for t in tokens]

    if not candidates:
        raise ValueError("No short sentence had a three-word opening in the saved vocabulary.")
    return candidates[max(candidates, key=counts.get)]


@torch.inference_mode()
def main():
    corpus_path = CORPUS_PATH
    if not corpus_path.exists():
        corpus_path = CORPUS_PATH.with_name("fineweb_corpus(2).txt")
    corpus = corpus_path.read_text(encoding="utf-8")

    checkpoints = sorted((ROOT / "runs").glob("*/checkpoint.pt"))
    if not checkpoints:
        raise FileNotFoundError("Expected runs/<training timestamp>/checkpoint.pt beside train.py.")
    saved = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
    config = saved["config"]
    encoding = tiktoken.get_encoding(saved["tokenizer"])
    original_ids = saved["internal_to_o200k"]
    to_internal = {token: index for index, token in enumerate(original_ids)}
    sentence, beginning, prompt = choose_sentence(corpus, encoding, to_internal, config["context"])

    model = TinyTransformer(**config)
    model.load_state_dict(saved["model_state"])
    model.eval()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rng = torch.Generator().manual_seed(19)
    lines = [f"Chosen sentence: {sentence}", f"Beginning: {beginning}", "", "Completions:"]
    # Sample in small batches. Keep one RNG stream across all 100 outputs.
    for start in range(0, 100, 5):
        history = torch.tensor([prompt] * 5, dtype=torch.long)
        for _ in range(32):
            logits = model(history[:, -config["context"]:])[:, -1, :]
            next_ids = torch.multinomial(logits.softmax(dim=-1), 1, generator=rng)
            history = torch.cat((history, next_ids), dim=1)
        for number, row in enumerate(history.tolist(), start=start + 1):
            completion = encoding.decode([original_ids[i] for i in row])
            # Quote each output so generated newlines do not split numbered records.
            lines.append(f"{number:03d}. {json.dumps(completion, ensure_ascii=False)}")
    (ROOT / "corpus_completions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
