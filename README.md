# Chromasaurus

## Purpose

When I'm working on a project or writing something, I often have a word stuck on the tip of my tongue. Maybe I can describe it, and so I often turn to a Google search. This works well enough, but seems overkill and often gives strange results. I also like learning new words in other languages, and had the idea of including those as well. My recent interest in vector databases made it clear that I should try ChromaDB for my project. I found a few datasets and got cranking on my idea. Here we are!

## Project Files

- `build_db.py` downloads dictionary sources and builds the index in batches of 500 senses.
- `database.py` configures ChromaDB and the `BAAI/bge-base-en-v1.5` embedding model and manages local index access.
- `demo_queries.py` runs six example queries.
- `search.py` provides interactive reverse-dictionary search.

## Data Sources

Each dictionary sense is embedded individually (`definition` + optional `Example`) with metadata `{"word", "lang", "pos", "source"}`:

1. **Open English WordNet (`oewn:2024`)** via `wn` — clean modern English definitions and parts of speech. [Open English WordNet (CC BY 4.0)](https://github.com/globalwordnet/english-wordnet)
2. **Webster's Unabridged Dictionary (1913)** — descriptive, literary definitions. [JSON transcription](https://github.com/matthewreagan/WebstersEnglishDictionary)
3. **Kaikki (Wiktionary JSONL)** — English glosses for words in multiple languages. [Kaikki data and attribution](https://kaikki.org/dictionary/)

## Why ChromaDB Was Chosen

- Vector databases are able to store meaning, even when zero words in the definition are exactly the same. No other database really came close to my use case (although pgvector could have been cool to try).
- Chroma is highly optimized and well-indexed.
- Chroma supports filtering, which is nice for filtering by language, part of speech, etc.

## Setup & Usage

### 1. Create a virtual environment and install dependencies

Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Linux, you can install CPU-only PyTorch with `pip install torch --index-url https://download.pytorch.org/whl/cpu` before installing the requirements. The scripts use a GPU when PyTorch detects one. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

### 2. Build the database

Start with a demo index. The first build downloads the model and dictionary sources.

```bash
python build_db.py --limit 500
```

`--limit 500` reads up to 500 senses from WordNet, Webster's, and each Kaikki language.

For a larger index, run `python build_db.py` to add all usable entries from WordNet and Webster's and up to 25,000 senses per Kaikki language. With the 11 enabled languages, that can reach about 584,000 records.

Run the same build command again to add missing senses or resume an interrupted build. Close any running search or demo before building.

Use `python build_db.py --rebuild` to replace the index after changing the embedding model, to remove stale entries, or to recover a damaged index. The replacement takes effect after the build succeeds.

Git ignores the local index and datasets in `chroma_db/` and `data/`.

### 3. Run the demo queries

```bash
python demo_queries.py
```

### 4. Search interactively

```bash
python search.py
```

Inside the REPL, type any phrase to search, or set filters:

```text
none > stubbornly refusing to give up
none > /pos adj
pos=adj > lasting for only a very short time
pos=adj > /lang foreign
pos=adj, lang=foreign > a feeling of longing
pos=adj, lang=foreign > /reset
none > /quit
```

`none` means no filters.

Available commands:
- `/pos <noun|verb|adj|adv|phrase|other|all>` - parts of speech
- `/lang <en|fr|de|es|ja|zh|la|el|it|pt|ru|foreign|all>`
- `/source <wordnet|websters_1913|wiktionary|all>`
- `/reset` - resets filters
- `/quit`

---

## AI Usage

The idea was mine. And the dinosaur. Most of the code was AI-written with my overview and review, with comments added by me to prove that I know what's going on, with some AI docstrings. Most of this README I wrote, but "Setup and Usage" is partially AI.
