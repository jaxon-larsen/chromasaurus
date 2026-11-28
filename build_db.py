import argparse
import gzip
import json
from contextlib import closing
from hashlib import sha256
from itertools import islice
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import wn
from tqdm import tqdm

from database import build_collection

DATA_DIR = Path(__file__).resolve().parent / "data"
BATCH_SIZE = 500
ID_PAGE_SIZE = 5_000
KAIKKI_LIMIT = 25_000
DOWNLOAD_TIMEOUT = 45

# Kaikki language name and code.
KAIKKI_LANGUAGES = [
    ("English", "en"),
    ("French", "fr"),
    ("German", "de"),
    ("Spanish", "es"),
    ("Japanese", "ja"),
    ("Chinese", "zh"),
    ("Latin", "la"),
    ("Greek", "el"),
    ("Italian", "it"),
    ("Portuguese", "pt"),
    ("Russian", "ru"),
    # Uncomment any of these to include them in the next build.
    # ("Arabic", "ar"),
    # ("Korean", "ko"),
    # ("Hindi", "hi"),
    # ("Sanskrit", "sa"),
    # ("Dutch", "nl"),
    # ("Swedish", "sv"),
    # ("Polish", "pl"),
    # ("Turkish", "tr"),
    # ("Hebrew", "he"),
    # ("Irish", "ga"),
    # ("Persian", "fa"),
    # ("Vietnamese", "vi"),
    # ("Old English", "ang"),
    # ("Old Norse", "non"),
    # ("Ancient Greek", "grc"),
    # ("Yiddish", "yi"),
]


def normalize_pos(raw_pos):
    """Normalize WordNet and Wiktionary parts of speech."""
    pos = str(raw_pos or "").strip().lower()
    if pos in {"n", "noun"}:
        return "noun"
    if pos in {"v", "verb"}:
        return "verb"
    if pos in {"a", "s", "adj", "adjective"}:
        return "adj"
    if pos in {"r", "adv", "adverb"}:
        return "adv"
    if pos in {"phrase", "idiom", "proverb"}:
        return "phrase"
    return "other"


def sense_id(document, metadata):
    key = json.dumps(
        (
            metadata["source"],
            metadata["lang"],
            metadata["word"],
            metadata["pos"],
            document,
        ),
        ensure_ascii=False,
    )
    return "sense_" + sha256(key.encode("utf-8")).hexdigest()


def indexed_sense_ids(collection):
    indexed = set()
    for offset in range(0, collection.count(), ID_PAGE_SIZE):
        page = collection.get(limit=ID_PAGE_SIZE, offset=offset, include=[])
        legacy_ids = []
        for record_id in page["ids"]:
            if record_id.startswith("sense_"):
                indexed.add(record_id)
            else:
                legacy_ids.append(record_id)

        # Older rows have positional IDs. Match their contents and reuse their vectors.
        if legacy_ids:
            stored = collection.get(ids=legacy_ids, include=["documents", "metadatas"])
            indexed.update(
                sense_id(document, metadata)
                for document, metadata in zip(stored["documents"], stored["metadatas"])
            )
    return indexed


def add_in_batches(collection, records, description, indexed, limit=None):
    with (
        closing(records),
        tqdm(islice(records, limit), desc=description, unit="senses") as progress,
    ):
        stream = iter(progress)
        while candidates := list(islice(stream, BATCH_SIZE)):
            batch = {}
            for document, metadata in candidates:
                record_id = sense_id(document, metadata)
                if record_id not in indexed:
                    batch[record_id] = (document, metadata)
            if not batch:
                continue

            documents, metadatas = zip(*batch.values())
            collection.add(
                ids=list(batch), documents=list(documents), metadatas=list(metadatas)
            )
            indexed.update(batch)


def load_wordnet():
    """Download (if needed) and yield senses from Open English WordNet."""
    if not wn.lexicons(lexicon="oewn:2024"):
        wn.download("oewn:2024")
    for synset in wn.synsets(lexicon="oewn:2024"):
        definition = synset.definition()
        if not definition:
            continue
        examples = synset.examples()
        document = f"{definition} Example: {examples[0]}" if examples else definition
        for lemma in synset.lemmas():
            yield (
                document,
                {
                    "word": lemma,
                    "lang": "en",
                    "pos": normalize_pos(synset.pos),
                    "source": "wordnet",
                },
            )


def load_websters_1913():
    """Download (if needed) and yield filtered definitions from Webster's 1913."""
    path = DATA_DIR / "websters_1913.json"
    url = (
        "https://raw.githubusercontent.com/matthewreagan/"
        "WebstersEnglishDictionary/master/dictionary.json"
    )
    if path.is_file():
        entries = json.loads(path.read_bytes())
    else:
        with urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response:
            raw = response.read()
        entries = json.loads(raw)
        DATA_DIR.mkdir(exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(raw)
        temporary.replace(path)
    for word, definition in entries.items():
        if not isinstance(definition, str) or len(definition) < 15:
            continue
        if definition.lower().startswith("see "):
            continue
        yield (
            definition,
            {
                "word": word.lower(),
                "lang": "en",
                "pos": "other",
                "source": "websters_1913",
            },
        )


def _iter_kaikki_senses(lines, lang_code):
    """Parse and filter Kaikki JSONL lines."""
    for line in lines:
        if not line.strip():
            continue
        entry = json.loads(line)
        word = entry.get("word")
        if not word:
            continue
        for sense in entry.get("senses", []):
            tags = sense.get("tags", [])
            # Skip inflection/spelling stubs (e.g. "plural of...") that add noise
            if "form-of" in tags or "alt-of" in tags:
                continue
            if sense.get("form_of") or sense.get("alt_of"):
                continue
            glosses = sense.get(
                "glosses", []
            )  # Glosses are the meaning string within each sense object
            if not glosses:
                continue
            definition = " ".join(str(gloss) for gloss in glosses).strip()
            if len(definition) < 15:  # Not much meaning if the definition is that short
                continue
            examples = sense.get("examples", [])
            if examples:
                example = examples[0]
                if isinstance(example, dict):
                    example = example.get("text")
                if example:
                    definition += f" Example: {example}"
            yield (
                definition,
                {
                    "word": word,
                    "lang": lang_code,
                    "pos": normalize_pos(entry.get("pos", "")),
                    "source": "wiktionary",
                },
            )


def load_wiktionary(limit):
    """Read local dumps or stream up to `limit` senses per language."""
    for language, lang_code in KAIKKI_LANGUAGES:
        path = DATA_DIR / f"kaikki_{lang_code}.jsonl"
        if path.is_file():
            with path.open("rb") as source:
                yield from islice(_iter_kaikki_senses(source, lang_code), limit)
            continue

        tqdm.write(f"Streaming {language} from Kaikki…")
        name = quote(language)
        filename = quote(language.replace(" ", ""))
        url = f"https://kaikki.org/dictionary/{name}/kaikki.org-dictionary-{filename}.jsonl.gz"
        with (
            urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response,
            gzip.GzipFile(fileobj=response) as source,
        ):
            yield from islice(_iter_kaikki_senses(source, lang_code), limit)


def main():
    """Add missing senses to the dictionary index."""
    parser = argparse.ArgumentParser(
        description="Build the persistent ChromaDB dictionary collection."
    )
    parser.add_argument(
        "--limit",
        type=int,
        help=(
            "Cap WordNet, Webster's and each Kaikki language. "
            f"By default, only Kaikki is capped at {KAIKKI_LIMIT:,} per language."
        ),
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="Replace the index with a fresh build."
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    try:
        with build_collection(rebuild=args.rebuild) as collection:
            indexed = indexed_sense_ids(collection)
            before = len(indexed)
            add_in_batches(collection, load_wordnet(), "WordNet", indexed, args.limit)
            add_in_batches(
                collection, load_websters_1913(), "Webster's", indexed, args.limit
            )
            add_in_batches(
                collection,
                load_wiktionary(args.limit or KAIKKI_LIMIT),
                "Kaikki",
                indexed,
            )
            count = collection.count()
            if not count:
                parser.exit(1, "Build produced no senses.\n")
    except (OSError, EOFError, json.JSONDecodeError, wn.Error) as exc:
        parser.exit(1, f"Build failed: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nBuild interrupted. You can safely rerun the build.\n")
    print(f"Index ready with {count:,} senses ({len(indexed) - before:,} added).")


if __name__ == "__main__":
    main()
