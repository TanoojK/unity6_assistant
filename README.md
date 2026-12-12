# Unity 6 AI Assistant

An assistant that writes C# scripts for Unity 6 and explains why the code is optimized. It combines a **QLoRA fine-tuned Mistral 7B Instruct** with **RAG** over the Unity 6.3 documentation. It runs locally through Ollama, or on a free Colab T4 GPU.

![Example](unity_example.png)

## Status

| Part | State |
|---|---|
| Dataset (scrape, migrate, instruction pairs) | Done, with known flaws (see below) |
| QLoRA fine-tune on Colab T4 | Done |
| RAG index (ChromaDB + bge-small) | Done, coverage not verified |
| Merged GGUF for Ollama | Published on Hugging Face |
| Colab inference notebook | Done |
| Agentic workflow (LangGraph) | v1 built (retrieve, generate, check, repair); editor steps and router planned |
| Evals (base vs fine-tuned vs +RAG vs graph) | Planned |

## Known limitations

Read these before trusting an answer.

- **Scripting is stronger than editor questions.** The training data is C# scripts only. Questions about the editor (animation, blend trees, Cinemachine setup) can produce invented components or wrong option names. RAG is meant to cover this, but retrieval quality is not yet verified.
- **The model never saw retrieved context during training.** The training prompts contain no doc chunks, so grounding relies on the system prompt alone.
- **Some dataset migration rules were wrong.** The first generation run told the model to turn `FindObjectOfType` into `[SerializeField]` injection and to convert coroutines to `Awaitable`. Coroutines are not deprecated, so that was a style choice, not a fix. The generator prompt is now corrected, and `Scripts/fix_dataset.py` rewrites the old call syntax in the existing pairs (`FindObjectOfType` becomes `FindFirstObjectByType`). Explanations in the existing pairs may still mention the old names, and the model currently deployed was trained before these fixes.
- **RAG coverage is not verified.** The index is built from the offline docs (all Manual pages plus an allowlist of ScriptReference pages). It has not been checked that, for example, the Animation pages were indexed and are returned for animation questions.

## Architecture

```
User question
     |
     v
ChromaDB retrieval  <-- Unity 6.3 docs + YouTube transcripts (bge-small embeddings)
     |
     v
System prompt + retrieved chunks
     |
     v
Fine-tuned Mistral 7B (merged GGUF via Ollama, or LoRA adapter on a 4-bit base in Colab)
     |
     v
C# script + "Why this is optimized" explanation
```

There are two ways to run the model. Do not mix them.

| Route | Model files | Where |
|---|---|---|
| **Ollama (local)** | One merged GGUF, used alone. No adapter. | Your PC |
| **Colab notebook** | 4-bit base model plus the LoRA adapter, loaded with Unsloth | Colab T4 |

Never apply the LoRA adapter on top of the merged GGUF. The adapter is already merged into it.

## Tech stack

| Component | Tool |
|---|---|
| Base model | `unsloth/mistral-7b-instruct-v0.3-bnb-4bit` |
| Fine-tuning | QLoRA with Unsloth: rank 16, alpha 32, 3 epochs, lr 2e-4, `MAX_SEQ_LENGTH` 4096 |
| Training hardware | Google Colab T4 (free) |
| Dataset generation | Groq Llama 3.3 70B (free tier) |
| Embeddings | `BAAI/bge-small-en-v1.5` (normalized) |
| Vector DB | ChromaDB, chunks of 1000 characters with 100 overlap |
| Local inference | Ollama with the merged GGUF |
| Hosted model | [`TanoojK/unity-gguf`](https://huggingface.co/TanoojK/unity-gguf) (`mistral-7b-instruct-v0.3.Q4_K_M.gguf`) |

## Requirements

- Python 3.10+ and Git
- [Ollama](https://ollama.com)
- About 12 GB of free disk space (the Q4_K_M GGUF is about 4.4 GB, plus the RAG index and embedding model)
- 16 GB RAM recommended. A GPU is optional for inference; CPU works but is slower.

## Quick start (local, using the published model)

All commands run from the repo root.

### 1. Clone the repo

```bash
git clone https://github.com/TanoojK/unity6_assistant.git
cd unity6_assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the model

```bash
pip install -U huggingface_hub
huggingface-cli download TanoojK/unity-gguf mistral-7b-instruct-v0.3.Q4_K_M.gguf --local-dir models
```

This file is the merged fine-tuned model. No LoRA conversion is needed.

### 5. Build the RAG index

```bash
python Scripts/5_build_rag.py
```

The script reads the **offline Unity docs**, so download them first:

1. Download the offline documentation zip from the [Unity 6.3 offline docs page](https://docs.unity3d.com/6000.3/Documentation/Manual/OfflineDocumentation.html).
2. Unzip it and rename the folder to `unity_docs_local`, so you have `unity_docs_local/Manual/` and `unity_docs_local/ScriptReference/`. Put it in the folder you run the script from (the repo root).

The script indexes every Manual page plus an allowlist of ScriptReference pages (physics, input, Awaitable, animation, Addressables, Jobs and others), adds YouTube transcripts for a fixed list of videos (needs `youtube-transcript-api`, set `SCRAPE_YOUTUBE = False` to skip), embeds everything, and saves the index to `./unity_rag_db/`. It prints the chunk count and index size at the end.

### 6. Register the model with Ollama

Create a file named `Modelfile` in the repo root:

```
FROM ./models/mistral-7b-instruct-v0.3.Q4_K_M.gguf

SYSTEM """You are a Unity 6 expert assistant. You write optimized C# scripts
for Unity 6.0+ using modern APIs. After every script, explain each Unity 6
choice and why it improves performance."""

PARAMETER temperature 0.3
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
```

Do not add an `ADAPTER` line. Then:

```bash
ollama create unity-assistant -f Modelfile
ollama list
```

> `python Scripts/7_create_modelfile.py` writes the same file for you, using the first `.gguf` it finds in `./models/`.

### 7. Run the assistant

```bash
# Interactive
python Scripts/ask.py

# Single question
python Scripts/ask.py "Write a Unity 6 player controller using the new Input System"
```

The default `graph` mode runs: retrieve docs, generate, check the code for old Unity APIs and unbalanced brackets, then repair. Known renames such as `FindObjectOfType` are fixed in code without another model call. Other problems are sent back to the model, at most 2 times, and anything still wrong is shown as a warning. Sources are listed at the end.

| Mode | What it does |
|---|---|
| `--mode graph` (default) | Retrieval, generation, checks, repair |
| `--mode rag` | Retrieval and one model call, no checks |
| `--mode plain` | The model alone, no docs |

Useful options: `--strict-docs` (stop with "not covered" when no docs match), `--max-retries N`, `--model NAME`, `--db PATH`. `Scripts/8_run_model.py` is the older RAG-only runner.

## Run on Colab (adapter route)

`notebooks/colab_inference.ipynb` runs the LoRA adapter on the 4-bit base model with Unsloth, with RAG and a Gradio chat UI. Use a T4 runtime and run the cells in order:

1. GPU check
2. Install packages, then restart the kernel (not the runtime)
3. Mount Google Drive. Sign in with the Google account that owns the files.
4. Locate the adapter and the RAG index in `MyDrive/unity_assistant/`
5. Load the base model and adapter
6. Ask questions through `ask()`, which uses a grounded prompt
7. Inspect what retrieval returns for a question
8. Optional: Gradio UI, a heuristic deprecated-API check, and a RAG rebuild
9. Optional (section 12): merge the adapter and export a Q4_K_M GGUF for Ollama

The adapter and RAG index are not stored in this repo. Build your own by following the pipeline below.

## Full pipeline (build from scratch)

Run scripts from the repo root. Several scripts use relative paths such as `./unity6_pairs.jsonl`.

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `Scripts/1_scraper.py` | Searches the GitHub Code Search API for Unity C# files, drops stubs, generated files, plugins and tests. Needs a free GitHub token. | `./raw_scripts/` |
| 2 | `Scripts/2_transform_pairs.py` | Sends batches of 3 scripts to Groq Llama 3.3 70B to produce instruction/response pairs with a `## Why this is optimized` section. Resumable. Needs a free Groq key. | `unity6_pairs.jsonl` |
| 3 | `Scripts/normalize_features.py` | Maps feature label variants (`InputSystem`, `Input System`) to one name | updates the pairs file |
| 4 | `Scripts/check_token_length.py` | Tokenizes each pair with the Mistral tokenizer and flags ones over the limit | report |
| 5 | `Scripts/3_prepare_finetune.py` | Wraps pairs in the system prompt and `[INST]` format, drops stubs and pairs without C# | `mistral_finetune.jsonl` |
| 6 | `Scripts/4_finetune.py` | QLoRA training with Unsloth. Run on a Colab T4, not locally. | LoRA adapter |
| 7 | `Scripts/5_build_rag.py` | Builds the ChromaDB index from the unzipped offline docs in `./unity_docs_local/` plus YouTube transcripts | `./unity_rag_db/` |
| 8 | `notebooks/colab_inference.ipynb`, section 12 | Merges the adapter into the base model and exports Q4_K_M (Colab only) | `*.gguf` for Ollama |

The scripts read keys from environment variables: `GITHUB_TOKEN` (step 1), `GROQ_TOKEN` or `GEMINI_TOKEN` (step 2). Never commit keys. `.env` is gitignored.

Training prompt format:

```
[INST] {system}

{user} [/INST] {answer}</s>
```

Save checkpoints to Drive during training so a Colab disconnect does not lose progress.

### Dataset notes

- The dataset is **not stored in this repo** (the `Dataset/` folder is gitignored). Steps 1 to 5 regenerate it locally into `Dataset/`.
- `Dataset/unity6_pairs.jsonl` holds the generated pairs (fields such as `instruction`, `response`, `was_legacy`, `migrated_from`, `source_repo`).
- `Dataset/uinty6_pairs_finetuned.jsonl` holds the formatted version for training (`system`, `user`, `assistant` messages). The filename has a typo that is kept for now.
- Run `python Scripts/fix_dataset.py --report` to see deprecated `FindObjectOfType` calls in the answers, and `--fix` to rewrite them (it keeps `.bak` copies).
- Free-tier Groq allows about 96 pairs per day, so generation takes several days.

Intended migrations (the dataset generator applied a few of these incorrectly, see Known limitations):

| Old pattern | Unity 6 replacement |
|---|---|
| `Input.GetAxis` / `Input.GetKey` | Input System `InputAction.ReadValue<>()` |
| `rb.velocity` | `rb.linearVelocity` |
| `FindObjectOfType` | `FindFirstObjectByType` / `FindAnyObjectByType` |
| `Resources.Load` | Addressables (`Addressables.LoadAssetAsync`) where it fits |
| `OnGUI` / `UI.Text` | UI Toolkit (`UIDocument`) |
| `StartCoroutine` | `Awaitable` is an option, not a requirement |
| `Camera.main` / `GetComponent` in `Update` | Cache the reference in `Awake()` |

## Project structure

```
unity6_assistant/
    Scripts/
        1_scraper.py              # GitHub scraper for Unity C# scripts
        2_transform_pairs.py      # Groq-based pair generation
        3_prepare_finetune.py     # Format pairs for Mistral fine-tuning
        4_finetune.py             # QLoRA training (run on Colab)
        5_build_rag.py            # Build the ChromaDB index
        7_create_modelfile.py     # Generate an Ollama Modelfile from ./models/*.gguf
        8_run_model.py            # older RAG-only Ollama runner
        ask.py                    # CLI: retrieval + generation + checks (graph, rag, plain modes)
        unity_agent/              # shared code used by ask.py and the Colab notebook
            graph.py              # LangGraph flow: retrieve, generate, validate, repair
            retrieval.py          # dedupe, relevance gate, API-name check, API-change notes
            validation.py         # legacy-API and bracket checks, automatic fixes
            backends.py           # Ollama (local) and Unsloth (Colab) model backends
        check_legacy_api.py       # Flag old Unity APIs using rules/api_changes.json
        check_rag.py              # Index coverage and retrieval test
        check_token_length.py     # Token length check
        fix_dataset.py            # Rewrite deprecated Find* calls in the pairs
        prompts.py                # Shared system prompt
        normalize_features.py     # Normalize feature labels
    rules/
        api_changes.json          # hand-checked Unity 6 renames (and things that are NOT deprecated)
    tests/
        test_agent.py             # graph tests with fake models, no GPU needed
    notebooks/
        colab_inference.ipynb     # Adapter + RAG on a Colab T4
    unity_example.png
    requirements.txt
    README.md
```

Large files (GGUF, safetensors, `unity_rag_db/`, `unity_docs_local/`, checkpoints, `raw_scripts/`) are gitignored.
