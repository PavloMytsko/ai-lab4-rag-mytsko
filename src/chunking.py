import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)
from transformers import AutoTokenizer

from config import CHUNKS, EMB_MODEL


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAGES_PATH = PROJECT_ROOT / "data" / "pages.json"
FIGURE_PATH = (
    PROJECT_ROOT
    / "reports"
    / "figures"
    / "02_chunk_lengths.png"
)


def make_chunks(pages, size, overlap, tokenizer):
    """Розбиває сторінки на чанки заданого розміру."""
    splitter = (
        RecursiveCharacterTextSplitter
        .from_huggingface_tokenizer(
            tokenizer,
            chunk_size=size,
            chunk_overlap=overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                "",
            ],
        )
    )

    documents = [
        Document(
            page_content=page["text"],
            metadata={"page": page["page"]},
        )
        for page in pages
        if page["text"].strip()
    ]

    split_documents = splitter.split_documents(documents)

    chunks = []

    for chunk_id, document in enumerate(split_documents):
        text = document.page_content.strip()

        token_count = len(
            tokenizer.encode(
                text,
                add_special_tokens=False,
            )
        )

        chunks.append(
            {
                "chunk_id": chunk_id,
                "page": document.metadata["page"],
                "text": text,
                "n_tokens": token_count,
            }
        )

    return chunks


def save_chunks(name, chunks):
    """Зберігає чанки у JSON."""
    output_path = (
        PROJECT_ROOT
        / "data"
        / f"chunks_{name}.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return output_path


def print_statistics(name, size, overlap, chunks):
    """Виводить статистику конфігурації."""
    lengths = np.array(
        [chunk["n_tokens"] for chunk in chunks]
    )

    too_long = int((lengths > 256).sum())

    print(f"\nКонфігурація {name}:")
    print("Розмір:", size)
    print("Перекриття:", overlap)
    print("Кількість чанків:", len(chunks))
    print(
        "Середня довжина:",
        round(float(lengths.mean()), 2),
    )
    print(
        "Медіана:",
        round(float(np.median(lengths)), 2),
    )
    print("Мінімум:", int(lengths.min()))
    print("Максимум:", int(lengths.max()))
    print("Чанків довших за 256:", too_long)

    return lengths


def main():
    with PAGES_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        pages = json.load(file)

    tokenizer = AutoTokenizer.from_pretrained(EMB_MODEL)

    figure_data = {}

    for name, (size, overlap) in CHUNKS.items():
        chunks = make_chunks(
            pages,
            size,
            overlap,
            tokenizer,
        )

        output_path = save_chunks(name, chunks)

        lengths = print_statistics(
            name,
            size,
            overlap,
            chunks,
        )

        figure_data[name] = {
            "lengths": lengths,
            "size": size,
            "overlap": overlap,
        }

        print("Файл:", output_path)

    plt.figure(figsize=(11, 6))

    for name, values in figure_data.items():
        plt.hist(
            values["lengths"],
            bins=35,
            alpha=0.55,
            label=(
                f"{name}: "
                f"{values['size']}/"
                f"{values['overlap']}"
            ),
        )

    plt.axvline(
        256,
        color="red",
        linestyle="--",
        linewidth=1.2,
        label="max_seq_length = 256",
    )

    plt.xlabel("Довжина чанка, токенів")
    plt.ylabel("Кількість чанків")
    plt.title("Розподіл довжин чанків")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURE_PATH, dpi=200)
    plt.close()

    print("\nГрафік збережено:", FIGURE_PATH)


if __name__ == "__main__":
    main()
