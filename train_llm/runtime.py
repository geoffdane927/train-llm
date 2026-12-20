from __future__ import annotations

from pathlib import Path

import torch

from .checkpoint import checkpoint_path, load_model
from .tokenizer import load_tokenizer


def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def chat(
    run_dir: Path,
    prompt: str | None = None,
    temperature: float = 0.8,
    top_k: int = 40,
    max_new_tokens: int = 180,
) -> None:
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")
    if top_k < 0:
        raise ValueError("top-k cannot be negative.")
    if max_new_tokens < 1:
        raise ValueError("max-new-tokens must be at least 1.")

    device = choose_device()
    path = checkpoint_path(run_dir)
    model, checkpoint = load_model(path, device)
    tokenizer = load_tokenizer(run_dir / "tokenizer.json")
    if tokenizer.get_vocab_size() != model.config["vocab_size"]:
        raise RuntimeError("tokenizer.json does not match the saved model vocabulary.")
    eos_id = tokenizer.token_to_id("<|eos|>")

    print(
        f"Loaded saved model from step {checkpoint.get('step', 0):,} "
        f"on {device}. Last training loss: {checkpoint.get('loss')}."
    )

    def answer(user_text: str, history: str) -> str:
        prompt_text = f"{history}User: {user_text}\nAssistant:"
        prompt_ids = tokenizer.encode(prompt_text).ids
        if not prompt_ids:
            prompt_ids = [tokenizer.token_to_id("<|bos|>") or 0]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generated = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=eos_id,
        )
        new_ids = generated[0, len(prompt_ids) :].tolist()
        return tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    if prompt is not None:
        print(answer(prompt, ""))
        return

    print("Chat mode. Type /exit to quit or /reload to load the newest checkpoint.")
    history = ""
    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_text:
            continue
        if user_text.casefold() in {"/exit", "/quit"}:
            print("Goodbye.")
            break
        if user_text.casefold() == "/reload":
            model, checkpoint = load_model(path, device)
            tokenizer = load_tokenizer(run_dir / "tokenizer.json")
            if tokenizer.get_vocab_size() != model.config["vocab_size"]:
                raise RuntimeError("tokenizer.json does not match the saved model vocabulary.")
            eos_id = tokenizer.token_to_id("<|eos|>")
            history = ""
            print(f"Reloaded checkpoint at step {checkpoint.get('step', 0):,}.")
            continue

        try:
            response = answer(user_text, history)
        except RuntimeError as exc:
            print(f"Generation error: {exc}")
            continue
        print(f"\nAssistant: {response}")
        history += f"User: {user_text}\nAssistant: {response}\n"
        # Avoid keeping an unbounded transcript in RAM. The model itself also
        # crops context to its configured window before each generation step.
        if len(history) > 12000:
            history = history[-8000:]
