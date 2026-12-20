from __future__ import annotations

import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .checkpoint import checkpoint_path, load_model, read_checkpoint, save_checkpoint
from .model import TinyGPT
from .tokenizer import encode_corpus, train_tokenizer
from .wiki import article_files, collect_random_articles


def _choose_device() -> torch.device:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"Using CUDA GPU: {name}")
        torch.backends.cuda.matmul.allow_tf32 = True
        return torch.device("cuda")
    print("CUDA is not available; using CPU. Training will be slower.")
    return torch.device("cpu")


def _make_batch(
    data: torch.Tensor, batch_size: int, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if data.numel() <= block_size + 1:
        raise RuntimeError(
            f"Training corpus has only {data.numel()} tokens; at least "
            f"{block_size + 2} are needed. Collect more articles or use a smaller block size."
        )
    max_start = data.numel() - block_size - 1
    starts = torch.randint(max_start + 1, (batch_size,), device=data.device)
    offsets = torch.arange(block_size, device=data.device)
    x = data[starts[:, None] + offsets[None, :]]
    y = data[starts[:, None] + offsets[None, :] + 1]
    return x, y


def train(args, data_dir: Path, run_dir: Path) -> None:
    articles_dir = data_dir / "articles"
    articles_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = run_dir / "tokenizer.json"
    saved_model_path = checkpoint_path(run_dir)

    if not article_files(articles_dir):
        print("No local Wikipedia articles found.")
        collect_random_articles(data_dir, args.initial_articles)
    elif not saved_model_path.exists() and not tokenizer_path.exists():
        print(f"Using {len(article_files(articles_dir))} existing article files.")

    if saved_model_path.exists():
        if not tokenizer_path.exists():
            raise RuntimeError(
                "Checkpoint exists but tokenizer.json is missing. Restore the matching "
                "tokenizer.json or choose a new --run-dir; the tokenizer must match the checkpoint."
            )
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    else:
        tokenizer = train_tokenizer(
            articles_dir, tokenizer_path, vocab_size=args.vocab_size
        )

    device = _choose_device()
    if saved_model_path.exists():
        model, checkpoint = load_model(saved_model_path, device)
        print(
            f"Resuming checkpoint at step {checkpoint.get('step', 0):,} "
            f"(previous loss: {checkpoint.get('loss')})."
        )
    else:
        model_config = {
            "vocab_size": tokenizer.get_vocab_size(),
            "block_size": args.block_size,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "n_embd": args.n_embd,
            "dropout": args.dropout,
        }
        model = TinyGPT(**model_config).to(device)
        checkpoint = {"step": 0, "loss": None}

    block_size = int(model.config["block_size"])
    batch_size = max(1, int(args.batch_size))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=0.1
    )
    if saved_model_path.exists():
        optimizer_state = checkpoint.get("optimizer_state_dict")
        if optimizer_state:
            optimizer.load_state_dict(optimizer_state)
            # Apply the currently requested learning rate while retaining optimizer moments.
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate

    if tokenizer.get_vocab_size() != model.config["vocab_size"]:
        raise RuntimeError(
            "The tokenizer vocabulary does not match the saved model. Restore the matching tokenizer.json."
        )

    tokens = encode_corpus(tokenizer, articles_dir)
    training_data = torch.tensor(tokens, dtype=torch.long, device=device)
    step = int(checkpoint.get("step", 0))
    last_loss = checkpoint.get("loss")

    if not saved_model_path.exists():
        path = save_checkpoint(run_dir, model, optimizer, step, last_loss)
        print(f"Initial model saved: {path}")

    print(
        f"Model: {model.config['n_layer']} layers, {model.config['n_head']} heads, "
        f"{model.config['n_embd']} hidden size, context {block_size}."
    )
    print(
        f"Training tokens: {training_data.numel():,} | batch size: {batch_size} | "
        f"checkpoint interval: {args.checkpoint_interval}s"
    )
    print("Training started. Press Ctrl+C to save and stop.")

    last_checkpoint_at = time.monotonic()
    next_fetch_at = time.monotonic() + max(60, args.fetch_interval)
    window_losses: list[float] = []
    started_at = time.monotonic()
    session_start_step = step
    model.train()

    try:
        while args.max_steps <= 0 or step < args.max_steps:
            x, y = _make_batch(training_data, batch_size, block_size)
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("The model did not return a training loss.")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            step += 1
            last_loss = float(loss.detach().item())
            window_losses.append(last_loss)

            if step % args.log_interval == 0:
                average = sum(window_losses) / max(1, len(window_losses))
                elapsed = max(0.001, time.monotonic() - started_at)
                print(
                    f"step {step:,} | loss {last_loss:.4f} | "
                    f"avg {average:.4f} | {(step - session_start_step) / elapsed:.2f} steps/s"
                )
                window_losses.clear()

            now = time.monotonic()
            if now - last_checkpoint_at >= args.checkpoint_interval:
                path = save_checkpoint(run_dir, model, optimizer, step, last_loss)
                print(f"Checkpoint saved at step {step:,}: {path}")
                last_checkpoint_at = now

            if now >= next_fetch_at:
                print("Refreshing the training corpus with random Wikipedia articles...")
                added = collect_random_articles(data_dir, args.new_articles)
                if added:
                    tokens = encode_corpus(tokenizer, articles_dir)
                    training_data = torch.tensor(
                        tokens, dtype=torch.long, device=device
                    )
                    print(f"Training corpus refreshed: {training_data.numel():,} tokens.")
                next_fetch_at = time.monotonic() + max(60, args.fetch_interval)

    except KeyboardInterrupt:
        print("\nStop requested. Saving the current model...")
    finally:
        path = save_checkpoint(run_dir, model, optimizer, step, last_loss)
        print(f"Final checkpoint saved at step {step:,}: {path}")

    total_elapsed = time.monotonic() - started_at
    print(
        f"Training session ended after {total_elapsed / 60:.1f} minutes. "
        f"Saved step: {step:,}; last loss: {last_loss}."
    )
