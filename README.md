# Embedding-Gemma-Tutorial

A from-scratch PyTorch implementation of **EmbeddingGemma**, covering the Transformer encoder architecture, Matryoshka Representation Learning (MRL), multi-objective embedding losses, model souping, and a self-contained training and retrieval demo.

## Repository Structure

```text
Embedding-Gemma-Tutorial/
├── scripts/
│   └── embedding_gemma.py   # Full EmbeddingGemma model, losses, utilities, and demo
├── .gitattributes
├── .gitignore
├── LICENSE                  # Apache-2.0 License
├── README.md
├── pixi.lock                # Locked Pixi environment dependencies
└── pixi.toml                # Pixi workspace configuration
```

## Architecture & Components

All model code lives in `scripts/embedding_gemma.py` and uses pure PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `DataLoader`, and `Dataset`). A fixed seed (`torch.manual_seed(42)`) is set for reproducibility.

- **`RMSNorm`**: Root Mean Square Layer Normalization with learnable `gamma` and `eps=1e-6`.
- **`RotaryPositionalEmbedding`**: Cached RoPE (`cos`/`sin` embeddings with `max_seq_len=5000`, `base=10000`).
- **`GemmaAttention`**: Grouped-Query Attention (no bias) with RoPE, optional attention masking, `torch.nan_to_num(F.softmax(...))`, and dropout.
- **`GemmaMLP`**: GELU-gated feed-forward network (`down_proj(F.gelu(gate_proj(x)) * up_proj(x))`, no bias).
- **`GemmaEncoderLayer`**: Pre-norm Transformer encoder block with residual connections and dropout.
- **`GemmaEncoder`**: Token embeddings scaled by $\sqrt{d_{\text{model}}}$, a stack of `n_layers` encoder blocks, and a final `RMSNorm`.
- **`MeanPooling`**: Masked mean pooling over token embeddings.
- **`EmbeddingProjectionHead`**: Two-layer bias-free MLP (`d_model → d_intermediate → d_embed`, GELU) with L2 normalization and `get_mrl_embeddings()` for Matryoshka truncation.
- **`EmbeddingGemma`**: End-to-end model combining `GemmaEncoder`, `MeanPooling`, and `EmbeddingProjectionHead`, exposing `forward()` and `get_mrl_embeddings()`.

### Default vs. Demo Configuration

| Parameter | Default (Full Scale) | Built-in Demo (`run_demo()`) |
| --- | --- | --- |
| `vocab_size` | `256000` | `2000` |
| `d_model` | `768` | `128` |
| `d_ff` / `d_intermediate` | `3072` | `512` |
| `d_embed` | `768` | `128` |
| `n_heads` | `12` | `4` |
| `n_kv_heads` | `4` (3 groups) | `2` |
| `n_layers` | `24` | `2` |
| `max_seq_len` | `512` | `64` |
| `dropout` | `0.0` | `0.1` |
| `mrl_dims` | `[128, 256, 512, 768]` | `[32, 64, 128]` |

## Losses, Prompting & Utilities

### Loss Functions

- **`ContrastiveLoss`**: InfoNCE loss with temperature `tau` (default `0.02`) and hardness weighting `alpha` (default `5.0`) when hard negatives are supplied.
- **`SpreadOutRegularizer`**: Penalizes off-diagonal squared cosine similarities across query and passage batches to encourage uniform embedding spread.
- **`EmbeddingDistillationLoss`**: MSE loss between student and teacher similarity matrices (`q @ p.T`, plus `q @ n.T` and `p @ n.T` when negatives are provided).
- **`EmbeddingGemmaLoss`**: Aggregates contrastive, spread-out, and optional teacher distillation loss (applied at the largest MRL dimension) across all `mrl_dims`.

### Prompting, Data, Training & Evaluation

- **`TASK_PROMPTS` & `apply_task_prompt()`**: Adds task-specific prefixes for `"retrieval"`, `"similarity"`, and `"classification"` queries and passages.
- **`EmbeddingDataset` & `collate_fn()`**: Wraps `{query, positive, negative?, task?}` dictionaries and handles tokenization/padding with optional hard negatives.
- **`train_epoch()`**: Runs a training epoch with optional teacher distillation, gradient clipping (`max_norm=1.0`), and step logging.
- **`model_soup()`**: Averages model weights across multiple checkpoints.
- **`encode_texts()`**: Batched inference returning L2-normalized embeddings truncated to `embed_dim`.
- **`evaluate_retrieval()`**: Computes `MRR@10`, `R@1`, `R@5`, and `R@10`.

## Getting Started

### Prerequisites

This repository uses [Pixi](https://www.google.com/search?q=https%3A%2F%2Fpixi.sh%2F) to manage the environment (`conda-forge` channel). The current `pixi.toml` specifies:

- **Platform**: `osx-arm64`
- **Python**: `3.13.*`
- **PyTorch**: `>=2.14.1,<3`
- **torchvision**: `>=0.29.2,<0.30`

> If you are on Linux, Windows, or Intel macOS (`osx-64`), add your platform to the `platforms` list in `pixi.toml` (for example, `linux-64` or `win-64`) before installing, or run the script with your own Python environment that has PyTorch installed.

### Installation & Running the Demo

1. Clone the repository:

   ```bash
   git clone https://github.com/sathyamangalamshreyas/Embedding-Gemma-Tutorial.git
   cd Embedding-Gemma-Tutorial
   ```

2. Install dependencies with Pixi:

   ```bash
   pixi install
   ```

3. Run the script (`pixi.toml` currently defines no custom `[tasks]`):

   ```bash
   pixi run python scripts/embedding_gemma.py
   ```

   Alternatively, run directly with a local Python environment containing PyTorch:

   ```bash
   python3 scripts/embedding_gemma.py
   ```

## Built-in Demo

Running `scripts/embedding_gemma.py` executes `run_demo()` (using CUDA if available, otherwise CPU):

1. Initializes an inline word-level `ToyTokenizer` (vocab size `2000`) and a 5-example synthetic dataset repeated 40× (`200` examples, batch size `8`).
2. Builds the scaled-down `EmbeddingGemma` configuration shown in the table above.
3. Trains for 5 epochs using `EmbeddingGemmaLoss(temperature=0.05, mrl_dims=[32, 64, 128])` and `AdamW(lr=1e-3, weight_decay=0.01)`.
4. Evaluates retrieval (`MRR@10`, `R@1`, `R@5`, `R@10`) on 5 toy queries against 7 passages and prints a 4-pair cosine similarity check.

> **Note:** When pre-populating the `ToyTokenizer` vocabulary in `run_demo()`, the loop currently iterates over characters (`for word in ex[field].lower().strip():`) rather than whitespace-split words, though `ToyTokenizer.__call__` splits on whitespace and registers whole words on the fly during tokenization.

## Source & References

- **Tutorial Source:** [Implementing Embedding Gemma from scratch in PyTorch — Prasoon Mahawar (YouTube)](https://www.google.com/search?q=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3DrxOUmSJTQBk)
- **Paper (referenced in the source video):** [EmbeddingGemma (arXiv:2509.20354)](https://arxiv.org/abs/2509.20354)

## License

This project is licensed under the [Apache-2.0 License](https://www.google.com/search?q=LICENSE).
