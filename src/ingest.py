import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pypdf import PdfReader
from transformers import AutoTokenizer

from config import DOC_PATH, EMB_MODEL


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PDF_PATH = PROJECT_ROOT / DOC_PATH
PAGES_PATH = PROJECT_ROOT / "data" / "pages.json"
FIGURE_PATH = (
    PROJECT_ROOT
    / "reports"
    / "figures"
    / "01_tokens_per_page.png"
)


def normalize_text(text: str) -> str:
    """Нормалізує пробіли у вилученому тексті."""
    return re.sub(r"\s+", " ", text).strip()


def extract_pages():
    """Вилучає текст і рахує токени для кожної сторінки."""
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Документ не знайдено: {PDF_PATH}"
        )

    reader = PdfReader(str(PDF_PATH))
    tokenizer = AutoTokenizer.from_pretrained(EMB_MODEL)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        clean_text = normalize_text(raw_text)

        token_ids = tokenizer.encode(
            clean_text,
            add_special_tokens=False,
        )

        pages.append(
            {
                "page": page_number,
                "text": clean_text,
                "n_chars": len(clean_text),
                "n_tokens": len(token_ids),
            }
        )

        if page_number % 20 == 0:
            print(
                f"Оброблено сторінок: "
                f"{page_number}/{len(reader.pages)}"
            )

    return pages


def save_pages(pages):
    """Зберігає сторінки у форматі JSON."""
    PAGES_PATH.parent.mkdir(parents=True, exist_ok=True)

    with PAGES_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            pages,
            file,
            ensure_ascii=False,
            indent=2,
        )


def create_plot(pages):
    """Будує графік кількості токенів на сторінках."""
    page_numbers = [item["page"] for item in pages]
    token_counts = [item["n_tokens"] for item in pages]

    plt.figure(figsize=(12, 5))
    plt.plot(
        page_numbers,
        token_counts,
        linewidth=1.2,
        color="steelblue",
    )

    plt.axhline(
        256,
        color="red",
        linestyle="--",
        linewidth=1,
        label="max_seq_length = 256",
    )

    plt.xlabel("Номер сторінки робочого PDF")
    plt.ylabel("Кількість токенів")
    plt.title("Кількість токенів на сторінках документа")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURE_PATH, dpi=200)
    plt.close()


def print_statistics(pages):
    """Виводить описову статистику документа."""
    token_counts = np.array(
        [item["n_tokens"] for item in pages]
    )
    char_counts = np.array(
        [item["n_chars"] for item in pages]
    )

    empty_pages = sum(
        not item["text"] for item in pages
    )

    print("\nСтатистика документа:")
    print("Кількість сторінок:", len(pages))
    print("Порожніх сторінок:", empty_pages)
    print("Усього символів:", int(char_counts.sum()))
    print("Усього токенів:", int(token_counts.sum()))
    print(
        "Середня кількість токенів:",
        round(float(token_counts.mean()), 2),
    )
    print(
        "Медіана токенів:",
        round(float(np.median(token_counts)), 2),
    )
    print("Мінімум токенів:", int(token_counts.min()))
    print("Максимум токенів:", int(token_counts.max()))
    print("\nJSON збережено:", PAGES_PATH)
    print("Графік збережено:", FIGURE_PATH)


def main():
    pages = extract_pages()
    save_pages(pages)
    create_plot(pages)
    print_statistics(pages)


if __name__ == "__main__":
    main()
