# TrainLLM

A local-first GPT training playground. It downloads random **plain-text English Wikipedia articles**, trains a decoder-only Transformer from scratch, saves resumable checkpoints every two minutes, and lets you chat with the latest saved model.

> This is an educational compact language model, not a pretrained assistant. It learns next-token text continuation from the articles you collect. It will initially produce rough, repetitive, or inaccurate text and will not reliably follow instructions.

## Features

- Real decoder-only Transformer: causal self-attention, residual blocks, learned position embeddings.
- Random article collection through the Wikipedia MediaWiki API. Article text is saved locally as plain UTF-8 text files.
- Byte-level BPE tokenizer, trained once and retained with the model so every checkpoint uses the same vocabulary.
- Automatic resume of model weights, optimizer state, and training step.
- Atomic latest.pt updates every **120 seconds** by default, plus a save on clean exit or Ctrl+C.
- Run the saved checkpoint as a text-generation model while training continues.
- Automatically uses CUDA when PyTorch detects a compatible NVIDIA GPU; otherwise it falls back to CPU.

## Requirements

- Python 3.10 or newer.
- Internet access for the initial Wikipedia download.
- PyTorch, tokenizers, and requests.

Create a virtual environment:

~~~bash
python -m venv .venv
~~~

Windows: double-click setup.bat once to install dependencies. Then double-click train.bat to train, chat.bat to use the saved model, or start.bat for the interactive menu. For manual installation:

~~~bat
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

Linux / macOS:

~~~bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

Check whether PyTorch can use your NVIDIA GPU:

~~~bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU mode')"
~~~

If CUDA is unavailable, the program still runs on CPU. For a CUDA-enabled PyTorch installation, use the current command shown by the official [PyTorch install selector](https://pytorch.org/get-started/locally/) for your Windows, Python, and CUDA combination.

## Start training

~~~bash
python main.py train
~~~

On the first run it collects 50 random articles, creates the tokenizer, initializes a small Transformer, and begins training. It saves to:

- data/wikipedia/articles/ — article plaintext.
- data/wikipedia/sources.jsonl — article title, URL, retrieval date, and license information.
- runs/default/tokenizer.json — the fixed tokenizer used by this model.
- runs/default/latest.pt — latest model and optimizer checkpoint.

Training runs continuously until stopped. Press **Ctrl+C** to save a final checkpoint and exit. Restarting the same command resumes from latest.pt.

Useful options:

~~~bash
python main.py train --initial-articles 50
python main.py train --batch-size 8 --block-size 256
python main.py train --checkpoint-interval 120 --fetch-interval 600
python main.py train --max-steps 5000
~~~

The defaults are intentionally modest for consumer hardware: 256-token context, 256 hidden dimensions, 6 Transformer layers, and batch size 16. If you run out of GPU memory, lower the batch size on the next launch. The context size is part of the model architecture: to change it, use a new run directory (for example, --run-dir runs/smaller with --block-size 128).

During training, the program downloads 5 more random articles every 10 minutes by default and adds their tokens to the training stream. It does not repeatedly rebuild the tokenizer.

## Use the saved model

In a second terminal, run:

~~~bash
python main.py chat
~~~

Chat loads the latest fully written checkpoint and its matching tokenizer. Since checkpoint replacement is atomic, chat can safely load the previous checkpoint while training is writing a new one. It does not pause or change the trainer.

Generate from a one-off prompt:

~~~bash
python main.py chat --prompt "Explain how a steam engine works."
~~~

Generation options:

~~~bash
python main.py chat --temperature 0.8 --top-k 40 --max-new-tokens 180
~~~

The saved checkpoint is an ordinary PyTorch model checkpoint. Keep latest.pt together with tokenizer.json; both are required to load this model.

## Other commands

~~~bash
python main.py             # interactive command menu
python main.py collect --count 30
python main.py status
python main.py chat
~~~

## How training works

1. The collector asks the English Wikipedia MediaWiki API for random main-namespace pages and requests plaintext extracts.
2. Each accepted article is stored as an individual UTF-8 text file. A source record is written for attribution and traceability.
3. A byte-level BPE tokenizer is trained on the local corpus. Its byte alphabet allows it to encode text it did not encounter during tokenizer training.
4. The Transformer learns to predict the next token in randomly sampled training windows.
5. Every 120 seconds, TrainLLM atomically replaces latest.pt with model weights, optimizer state, configuration, step count, and loss. The tokenizer is saved separately and remains unchanged.
6. Chat loads those exact weights and generates text autoregressively.

This is a small from-scratch experiment, not retrieval-augmented generation. The model does not look up Wikipedia during chat; it only generates from patterns learned during training. More data and training generally help, but a small model trained on a limited random sample will not have the capabilities of a large pretrained LLM.

## Run the model tests

~~~bash
python -m unittest discover -s tests -v
~~~

The tests check the Transformer output/loss, verify that future tokens cannot affect earlier predictions (causal attention), and exercise text generation.

## Wikipedia attribution

The downloaded text is sourced from English Wikipedia. Wikipedia text is generally available under the Creative Commons Attribution-ShareAlike license (CC BY-SA), with article-specific attribution and history available from each stored source URL. TrainLLM records each article's title, page URL, retrieval timestamp, and license note in sources.jsonl. Review the current [Wikipedia reuse terms](https://en.wikipedia.org/wiki/Wikipedia:Reusing_Wikipedia_content) before redistributing collected text or derived datasets. The code in this repository is separate from the downloaded article content.

## Troubleshooting

- **CUDA out of memory:** stop training and restart with --batch-size 4 or --block-size 128. Existing checkpoints are retained; model architecture settings are fixed by the checkpoint, so changing block size on resume requires a separate run directory.
- **No articles downloaded:** check the internet connection and retry. You can also put UTF-8 text files in data/wikipedia/articles/; the trainer uses existing files.
- **Chat says no checkpoint exists:** run training first. A checkpoint is created immediately before the first training step.
- **Chat output is poor:** expected for a small model trained from scratch on a small corpus. It is a next-token model, not an instruction-tuned chatbot.

## License

The TrainLLM source code is provided under the MIT License. Wikipedia article files collected by running the program are not covered by that code license; see the attribution notes above.
