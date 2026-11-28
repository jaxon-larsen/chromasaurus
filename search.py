from database import open_collection


def build_where(pos=None, lang=None, source=None):
    """Build a ChromaDB metadata filter from active search filters."""
    clauses = []
    if pos:
        clauses.append({"pos": pos})
    if lang == "foreign":
        # $ne is ChromaDB's "not equal" operator, matching all non-English entries
        clauses.append({"lang": {"$ne": "en"}})
    elif lang:
        clauses.append({"lang": lang})
    if source:
        clauses.append({"source": source})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    # ChromaDB requires multiple filter clauses to be wrapped in $and
    return {"$and": clauses}


def search_words(collection, query, pos=None, lang=None, source=None, top=8):
    """Query ChromaDB and return deduplicated reverse-dictionary matches."""
    where = build_where(pos=pos, lang=lang, source=source)
    # Over-fetch (top * 3) so deduplicating repeated words still leaves enough results
    raw = collection.query(
        query_texts=[query],
        n_results=top * 3,
        where=where,
    )

    # ChromaDB returns a nested list per query string; [0] selects our single query's hits
    documents = raw.get("documents", [[]])[0]
    metadatas = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0]

    results = []
    seen = set()
    for document, meta, distance in zip(documents, metadatas, distances):
        key = (meta["word"].lower(), meta["lang"])
        if key in seen:
            continue
        seen.add(key)
        results.append(
            {
                "word": meta["word"],
                "lang": meta["lang"],
                "pos": meta["pos"],
                "source": meta["source"],
                "score": 1.0
                - distance,  # Convert cosine distance (0=identical) to similarity
                "definition": document,
            }
        )
        if len(results) >= top:
            break

    return results


def format_filters(filters):
    """Format active filters for the REPL prompt."""
    active = [f"{k}={v}" for k, v in filters.items() if v]
    return ", ".join(active) if active else "none"


def run_search(collection):
    """Run the interactive dinosaur-prompt REPL for reverse-dictionary lookups."""
    print(f"Ready ({collection.count()} senses indexed).")
    print("Commands: /pos <val>, /lang <val|foreign>, /source <val>, /reset, /quit")

    filters: dict[str, str | None] = {"pos": None, "lang": None, "source": None}

    while True:
        try:
            print("\nO vvvvv")
            line = input(f" |{format_filters(filters)} > ").strip()
            print("  ^^^^^")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue

        if line in {"/quit", "/exit"}:
            break

        if line == "/reset":
            filters = {"pos": None, "lang": None, "source": None}
            print("Filters cleared.")
            continue

        if line.startswith("/"):
            # Split only once so "/pos adj" -> ["/pos", "adj"]
            parts = line.split(maxsplit=1)
            cmd = parts[0][1:]
            if cmd in filters and len(parts) == 2:
                val = parts[1].strip().lower()
                filters[cmd] = None if val == "all" else val
                print(f"Set {cmd} = {filters[cmd] or 'all'}")
            else:
                print(
                    "Usage: /pos <noun|verb|adj|adv|phrase|other|all>, "
                    "/lang <language code|foreign|all>, "
                    "/source <wordnet|websters_1913|wiktionary|all>, /reset, /quit"
                )
            continue

        matches = search_words(
            collection,
            line,
            pos=filters["pos"],
            lang=filters["lang"],
            source=filters["source"],
        )
        if not matches:
            print("No matches found.")
            continue

        for idx, match in enumerate(matches, start=1):
            print(
                f"{idx}. {match['word']} "
                f"[{match['lang']} | {match['pos']} | {match['source']} | {match['score']:.3f}] "
                f"— {match['definition']}"
            )


if __name__ == "__main__":
    print("Opening the dictionary index...", flush=True)
    with open_collection() as index:
        run_search(index)
