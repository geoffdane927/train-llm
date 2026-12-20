from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from train_llm.checkpoint import checkpoint_path, read_checkpoint
from train_llm.runtime import chat
from train_llm.trainer import train
from train_llm.wiki import article_files, collect_random_articles


ROOT = Path(__file__).resolve().parent


def project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def add_data_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", default="data/wikipedia", help="Local Wikipedia corpus folder.")
    parser.add_argument("--run-dir", default="runs/default", help="Model checkpoint and tokenizer folder.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="TrainLLM",
        description="Train and run a small GPT-style Transformer using random Wikipedia articles.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Collect articles and train or resume a model.")
    add_data_run_options(train_parser)
    train_parser.add_argument("--initial-articles", type=int, default=30)
    train_parser.add_argument("--new-articles", type=int, default=5)
    train_parser.add_argument("--fetch-interval", type=int, default=600, help="Seconds between article refreshes.")
    train_parser.add_argument("--checkpoint-interval", type=int, default=120, help="Seconds between automatic saves.")
    train_parser.add_argument("--max-steps", type=int, default=0, help="Stop at this total step count; 0 means train forever.")
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--block-size", type=int, default=256)
    train_parser.add_argument("--n-layer", type=int, default=6)
    train_parser.add_argument("--n-head", type=int, default=8)
    train_parser.add_argument("--n-embd", type=int, default=256)
    train_parser.add_argument("--dropout", type=float, default=0.1)
    train_parser.add_argument("--vocab-size", type=int, default=8000)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--log-interval", type=int, default=25)

    collect_parser = commands.add_parser("collect", help="Download random plaintext Wikipedia articles.")
    collect_parser.add_argument("--data-dir", default="data/wikipedia")
    collect_parser.add_argument("--count", type=int, default=30)

    chat_parser = commands.add_parser("chat", help="Use the latest saved model checkpoint.")
    chat_parser.add_argument("--run-dir", default="runs/default")
    chat_parser.add_argument("--prompt", default=None, help="Generate one response and exit.")
    chat_parser.add_argument("--temperature", type=float, default=0.8)
    chat_parser.add_argument("--top-k", type=int, default=40)
    chat_parser.add_argument("--max-new-tokens", type=int, default=180)

    status_parser = commands.add_parser("status", help="Show the latest checkpoint and corpus status.")
    add_data_run_options(status_parser)
    return parser


def show_status(data_dir: Path, run_dir: Path) -> None:
    files = article_files(data_dir / "articles")
    print(f"Wikipedia article files: {len(files)}")
    path = checkpoint_path(run_dir)
    if not path.is_file():
        print(f"No model checkpoint yet: {path}")
        return
    checkpoint = read_checkpoint(path, torch.device("cpu"))
    saved_at = checkpoint.get("saved_at")
    saved_text = (
        datetime.fromtimestamp(saved_at, tz=timezone.utc).astimezone().isoformat(timespec="seconds")
        if isinstance(saved_at, (int, float))
        else "unknown"
    )
    config = checkpoint.get("model_config", {})
    print(f"Checkpoint: {path}")
    print(f"Training step: {checkpoint.get('step', 0):,}")
    print(f"Last loss: {checkpoint.get('loss')}")
    print(f"Saved at: {saved_text}")
    if config:
        print(
            "Model: "
            f"{config.get('n_layer')} layers, {config.get('n_head')} heads, "
            f"{config.get('n_embd')} hidden size, context {config.get('block_size')}, "
            f"vocabulary {config.get('vocab_size')}"
        )
    if not (run_dir / "tokenizer.json").is_file():
        print("WARNING: tokenizer.json is missing; this checkpoint cannot be used for text generation.")


def run_command(args: argparse.Namespace) -> None:
    if args.command == "train":
        if args.initial_articles < 1 or args.new_articles < 1:
            raise ValueError("Article counts must be positive.")
        if args.batch_size < 1 or args.block_size < 16:
            raise ValueError("Batch size must be positive and block size must be at least 16.")
        if args.n_layer < 1 or args.n_head < 1 or args.n_embd < 32:
            raise ValueError("Model dimensions must be positive (n_embd must be at least 32).")
        if args.n_embd % args.n_head:
            raise ValueError("--n-embd must be divisible by --n-head.")
        if args.checkpoint_interval < 1 or args.log_interval < 1 or args.fetch_interval < 1:
            raise ValueError("Intervals must be positive.")
        if args.max_steps < 0:
            raise ValueError("--max-steps must be 0 (unlimited) or a positive total step count.")
        if args.learning_rate <= 0 or not 0 <= args.dropout < 1:
            raise ValueError("Learning rate must be positive and dropout must be in [0, 1).")
        train(args, project_path(args.data_dir), project_path(args.run_dir))
    elif args.command == "collect":
        if args.count < 1:
            raise ValueError("--count must be positive.")
        collect_random_articles(project_path(args.data_dir), args.count)
    elif args.command == "chat":
        chat(
            project_path(args.run_dir),
            prompt=args.prompt,
            temperature=args.temperature,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
        )
    elif args.command == "status":
        show_status(project_path(args.data_dir), project_path(args.run_dir))


def interactive_menu() -> int:
    print("TrainLLM — local Transformer trainer")
    while True:
        print("\n[1] Train / resume model")
        print("[2] Chat with saved model")
        print("[3] Check status")
        print("[4] Collect Wikipedia articles")
        print("[Q] Quit")
        choice = input("> ").strip().casefold()
        if choice == "1":
            run_command(build_parser().parse_args(["train"]))
        elif choice == "2":
            run_command(build_parser().parse_args(["chat"]))
        elif choice == "3":
            run_command(build_parser().parse_args(["status"]))
        elif choice == "4":
            run_command(build_parser().parse_args(["collect"]))
        elif choice in {"q", "quit", "exit"}:
            return 0
        else:
            print("Choose 1, 2, 3, 4, or Q.")


def main(argv: list[str] | None = None) -> int:
    if argv is None and len(sys.argv) == 1:
        try:
            return interactive_menu()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting TrainLLM.")
            return 0

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_command(args)
    except KeyboardInterrupt:
        print("\nOperation interrupted.")
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
