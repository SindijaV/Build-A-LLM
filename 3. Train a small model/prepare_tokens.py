"""Validate the local corpus/token pair and return the canonical o200k_base IDs."""
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import tiktoken


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = PROJECT_ROOT / "1. Training data" / "fineweb_corpus.txt"
TOKENS_PATH = PROJECT_ROOT / "2. Text representation" / "fineweb_tokens.txt"


def read_ids(path):
    raw = path.read_text(encoding="utf-8-sig").strip()
    if raw.startswith("["):
        values = json.loads(raw)
        if isinstance(values, list) and all(type(x) is int for x in values):
            return values
    elif re.fullmatch(r"[0-9]+(?:(?:\s*,\s*|\s+)[0-9]+)*", raw):
        return [int(x) for x in re.findall(r"[0-9]+", raw)]
    raise ValueError("Expected a list of integer token IDs")


def prepare():
    corpus = CORPUS_PATH.read_bytes().decode("utf-8")
    encoding = tiktoken.get_encoding("o200k_base")
    expected = encoding.encode_ordinary(corpus)
    if len(expected) < 2:
        raise ValueError("The corpus must contain at least two tokens.")
    path = TOKENS_PATH
    try:
        supplied = read_ids(path)
    except (FileNotFoundError, ValueError):
        supplied = None
    if supplied == expected:
        print(f"Validated all {len(expected):,} corpus tokens.", flush=True)
    else:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                delete=False) as tmp:
            json.dump(expected, tmp)
            tmp.write("\n")
        Path(tmp.name).replace(path)
        print(f"Regenerated {path} from the corpus ({len(expected):,} tokens).", flush=True)
    return encoding, expected


if __name__ == "__main__":
    prepare()
