from __future__ import annotations

from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


SPECIAL_TOKENS = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]


def _text_iterator(articles_dir: Path) -> Iterable[str]:
    for path in sorted(articles_dir.glob("article_*.txt")):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        if text.strip():
            yield text


def train_tokenizer(articles_dir: Path, tokenizer_path: Path, vocab_size: int = 8000) -> Tokenizer:
    files = list(articles_dir.glob("article_*.txt"))
    if not files:
        raise RuntimeError(f"No article text found in {articles_dir}")

    print(f"Training byte-level BPE tokenizer on {len(files)} articles...")
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=max(300, vocab_size),
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(_text_iterator(articles_dir), trainer=trainer, length=len(files))
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(tokenizer_path))
    print(f"Tokenizer vocabulary: {tokenizer.get_vocab_size()} tokens")
    return tokenizer


def load_tokenizer(tokenizer_path: Path) -> Tokenizer:
    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}. Start training to create a model first."
        )
    return Tokenizer.from_file(str(tokenizer_path))


def encode_text(tokenizer: Tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text).ids


def encode_corpus(tokenizer: Tokenizer, articles_dir: Path) -> list[int]:
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise RuntimeError("Tokenizer is missing its <|eos|> token.")

    tokens: list[int] = []
    article_count = 0
    for text in _text_iterator(articles_dir):
        ids = encode_text(tokenizer, text)
        if ids:
            tokens.extend(ids)
            tokens.append(eos_id)
            article_count += 1

    if not tokens:
        raise RuntimeError(f"No usable article text found in {articles_dir}")
    print(f"Encoded {article_count} articles into {len(tokens):,} tokens.")
    return tokens
