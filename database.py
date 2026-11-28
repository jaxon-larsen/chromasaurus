import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock, Timeout

DB_DIR = Path(__file__).resolve().parent / "chroma_db"
INDEX = DB_DIR / "index"
COLLECTION_NAME = "chromasaurus"
THREADS = 4


@contextmanager
def _index_lock():
    DB_DIR.mkdir(exist_ok=True)
    try:
        with FileLock(DB_DIR / ".lock", timeout=0):
            yield
    except Timeout:
        raise SystemExit(
            "Another Chromasaurus command is using the index. Try again when it exits."
        ) from None


@contextmanager
def _collection(path, *, create=False):
    if not create and not (path / "chroma.sqlite3").is_file():
        raise SystemExit("Run python build_db.py to create the index.")

    # Limit the native thread pools before they start.
    os.environ.setdefault("RAYON_NUM_THREADS", str(THREADS))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import chromadb
    import torch
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    torch.set_num_threads(THREADS)
    embedding = SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-base-en-v1.5",
        device="cuda" if torch.cuda.is_available() else "cpu",
        normalize_embeddings=True,
    )
    with chromadb.PersistentClient(path=str(path)) as client:
        if create:
            yield client.get_or_create_collection(
                COLLECTION_NAME,
                embedding_function=embedding,
                configuration={"hnsw": {"space": "cosine", "num_threads": THREADS}},
            )
        else:
            yield client.get_collection(COLLECTION_NAME, embedding_function=embedding)


@contextmanager
def open_collection():
    with _index_lock(), _collection(INDEX) as collection:
        yield collection


@contextmanager
def build_collection(*, rebuild=False):
    with _index_lock():
        if not rebuild:
            with _collection(INDEX, create=True) as collection:
                yield collection
            return

        with TemporaryDirectory(dir=DB_DIR, prefix="build-") as directory:
            staged = Path(directory) / "index"
            with _collection(staged, create=True) as collection:
                yield collection

            # Keep the previous index available until the new one is ready to install.
            previous = Path(directory) / "previous"
            try:
                if INDEX.exists():
                    INDEX.rename(previous)
                staged.rename(INDEX)
            except BaseException:
                if previous.exists() and not INDEX.exists():
                    previous.rename(INDEX)
                raise
