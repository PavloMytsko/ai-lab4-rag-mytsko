import json
import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

from config import (
    CHUNKS,
    EMB_MODEL,
    PASSAGE_PREFIX,
    QUERY_PREFIX,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = PROJECT_ROOT / "index"


def get_embeddings():
    """Створює модель нормалізованих ембедингів."""
    encode_kwargs = {
        "normalize_embeddings": True,
    }

    if PASSAGE_PREFIX:
        document_kwargs = {
            **encode_kwargs,
            "prompt": PASSAGE_PREFIX,
        }
    else:
        document_kwargs = encode_kwargs

    if QUERY_PREFIX:
        query_kwargs = {
            **encode_kwargs,
            "prompt": QUERY_PREFIX,
        }
    else:
        query_kwargs = encode_kwargs

    return HuggingFaceEmbeddings(
        model_name=EMB_MODEL,
        encode_kwargs=document_kwargs,
        query_encode_kwargs=query_kwargs,
    )


def load_chunks(name):
    """Завантажує чанки вибраної конфігурації."""
    chunk_path = (
        PROJECT_ROOT
        / "data"
        / f"chunks_{name}.json"
    )

    with chunk_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def get_index_path(name):
    """Повертає шлях до файлу індексу."""
    return INDEX_DIR / f"{name}.json"


def load_store(name, embeddings):
    """Завантажує збережений векторний індекс."""
    index_path = get_index_path(name)

    if not index_path.exists():
        raise FileNotFoundError(
            f"Індекс не знайдено: {index_path}"
        )

    return InMemoryVectorStore.load(
        str(index_path),
        embeddings,
    )


def build_store(name, embeddings):
    """Створює і зберігає векторний індекс."""
    chunks = load_chunks(name)

    documents = [
        Document(
            page_content=chunk["text"],
            metadata={
                "chunk_id": chunk["chunk_id"],
                "page": chunk["page"],
                "config": name,
            },
        )
        for chunk in chunks
    ]

    start_time = time.perf_counter()

    store = InMemoryVectorStore.from_documents(
        documents,
        embeddings,
    )

    elapsed_time = time.perf_counter() - start_time

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    index_path = get_index_path(name)
    store.dump(str(index_path))

    return {
        "config": name,
        "chunks": len(documents),
        "time_seconds": elapsed_time,
        "index_path": index_path,
        "index_size_mb": (
            index_path.stat().st_size / (1024 ** 2)
        ),
    }


def main():
    embeddings = get_embeddings()

    print("Модель ембедингів:", EMB_MODEL)

    for name in CHUNKS:
        result = build_store(name, embeddings)

        print(f"\nКонфігурація {name}:")
        print("Кількість чанків:", result["chunks"])
        print(
            "Час індексації, с:",
            round(result["time_seconds"], 2),
        )
        print(
            "Розмір індексу, МБ:",
            round(result["index_size_mb"], 2),
        )
        print("Файл:", result["index_path"])


if __name__ == "__main__":
    main()
