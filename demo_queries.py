from database import COLLECTION_NAME, open_collection
from search import search_words

QUERIES = [
    ("1. Pure semantic search", "the essence of Craig Bell", {}),
    ("2. POS filter (adj)", "the length of a semester", {"pos": "adj"}),
    (
        "3. Cross-lingual",
        "the feeling I get after I finish my database final test",
        {"lang": "foreign"},
    ),
    (
        "4. Compound $and (foreign + verb)",
        "what I do when I fail my final",
        {"lang": "foreign", "pos": "verb"},
    ),
    ("5a. Source: wordnet", "deep sorrow and regret upon the database class being over", {"source": "wordnet", "top": 3}),
    (
        "5b. Source: websters_1913",
        "deep sorrow and regret upon the database class being over",
        {"source": "websters_1913", "top": 3},
    ),
]


def run_queries(collection):
    """Showcase semantic search and metadata filtering."""
    print(f"Connected to '{COLLECTION_NAME}' ({collection.count()} senses indexed).")

    for title, query, opts in QUERIES:
        print(f"\n=== {title} ===\nQuery: {query!r} | {opts or 'no filters'}")
        # **opts unpacks the dictionary entries as keyword arguments (e.g. pos="adj")
        for idx, match in enumerate(search_words(collection, query, **opts), start=1):
            print(
                f"  {idx}. {match['word']} "
                f"[{match['lang']} | {match['pos']} | {match['source']} | {match['score']:.3f}] "
                f"— {match['definition']}"
            )


if __name__ == "__main__":
    with open_collection() as index:
        run_queries(index)
