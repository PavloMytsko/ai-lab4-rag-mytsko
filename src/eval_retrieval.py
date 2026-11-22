import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rank_bm25 import BM25Okapi

from config import CHUNKS
from index import (
    get_embeddings,
    load_chunks,
    load_store,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_PATH = (
    PROJECT_ROOT / "eval" / "questions.csv"
)
METRICS_PATH = (
    PROJECT_ROOT / "eval" / "retrieval_metrics.csv"
)
DETAILS_PATH = (
    PROJECT_ROOT / "eval" / "retrieval_details.csv"
)
TOP1_PATH = (
    PROJECT_ROOT / "eval" / "top1_scores.csv"
)

HIT_FIGURE_PATH = (
    PROJECT_ROOT
    / "reports"
    / "figures"
    / "03_hit_at_k.png"
)
SCORE_FIGURE_PATH = (
    PROJECT_ROOT
    / "reports"
    / "figures"
    / "04_top1_scores.png"
)

K_MAX = 10


def load_questions(path=QUESTIONS_PATH):
    """Завантажує еталонні запитання."""
    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        row["gold"] = {
            int(page)
            for page in row["pages"].split(";")
            if page.strip()
        }

    return rows


def tokenize(text):
    """Проста токенізація для BM25."""
    return re.findall(r"\w+", text.lower())


def bm25_ranking(bm25, chunk_ids, question, k=K_MAX):
    """Повертає top-k chunk_id за оцінкою BM25."""
    scores = bm25.get_scores(tokenize(question))
    order = np.argsort(scores)[::-1][:k]

    return [
        chunk_ids[index]
        for index in order
    ]


def rrf(*rankings, k=60):
    """Reciprocal Rank Fusion для кількох рейтингів."""
    scores = {}

    for ranking in rankings:
        for rank, chunk_id in enumerate(
            ranking,
            start=1,
        ):
            scores[chunk_id] = (
                scores.get(chunk_id, 0.0)
                + 1.0 / (k + rank)
            )

    return sorted(
        scores,
        key=scores.get,
        reverse=True,
    )


def hit_at_k(pages, gold_pages, k):
    """Чи є хоча б одна еталонна сторінка у top-k."""
    return float(
        any(
            page in gold_pages
            for page in pages[:k]
        )
    )


def reciprocal_rank(pages, gold_pages):
    """Обернений ранг першої релевантної сторінки."""
    return next(
        (
            1.0 / rank
            for rank, page in enumerate(
                pages,
                start=1,
            )
            if page in gold_pages
        ),
        0.0,
    )


def save_csv(path, fieldnames, rows):
    """Зберігає список словників у CSV."""
    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with Path(path).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    questions = load_questions()

    answerable = [
        question
        for question in questions
        if question["gold"]
    ]

    embeddings = get_embeddings()

    rankings = {}
    dense_top1_scores = []
    detail_rows = []

    for config_name in CHUNKS:
        print(
            f"\nОпрацювання конфігурації "
            f"{config_name}..."
        )

        chunks = load_chunks(config_name)

        page_of = {
            chunk["chunk_id"]: chunk["page"]
            for chunk in chunks
        }

        chunk_ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        tokenized_corpus = [
            tokenize(chunk["text"])
            for chunk in chunks
        ]

        bm25 = BM25Okapi(tokenized_corpus)
        store = load_store(
            config_name,
            embeddings,
        )

        for question in questions:
            dense_hits = (
                store.similarity_search_with_score(
                    question["question"],
                    k=K_MAX,
                )
            )

            dense_ranking = [
                document.metadata["chunk_id"]
                for document, _ in dense_hits
            ]

            lexical_ranking = bm25_ranking(
                bm25,
                chunk_ids,
                question["question"],
            )

            hybrid_ranking = rrf(
                dense_ranking,
                lexical_ranking,
            )[:K_MAX]

            if config_name == "A":
                dense_top1_scores.append(
                    {
                        "qid": question["qid"],
                        "group": (
                            "answerable"
                            if question["gold"]
                            else "unanswerable"
                        ),
                        "score": dense_hits[0][1],
                    }
                )

            method_rankings = {
                "dense": dense_ranking,
                "bm25": lexical_ranking,
                "hybrid": hybrid_ranking,
            }

            for method, ranking in method_rankings.items():
                system_name = (
                    f"{config_name}-{method}"
                )

                pages = [
                    page_of[chunk_id]
                    for chunk_id in ranking
                ]

                rankings[
                    (system_name, question["qid"])
                ] = pages

                detail_rows.append(
                    {
                        "system": system_name,
                        "qid": question["qid"],
                        "type": question["type"],
                        "gold_pages": ";".join(
                            map(
                                str,
                                sorted(question["gold"]),
                            )
                        ),
                        "top10_pages": ";".join(
                            map(str, pages)
                        ),
                        "Hit@1": hit_at_k(
                            pages,
                            question["gold"],
                            1,
                        ),
                        "Hit@3": hit_at_k(
                            pages,
                            question["gold"],
                            3,
                        ),
                        "Hit@5": hit_at_k(
                            pages,
                            question["gold"],
                            5,
                        ),
                        "RR": reciprocal_rank(
                            pages,
                            question["gold"],
                        ),
                    }
                )

    systems = sorted(
        {
            system
            for system, _ in rankings
        }
    )

    ks = list(range(1, K_MAX + 1))
    metric_rows = []

    plt.figure(figsize=(11, 6))

    for system in systems:
        curve = [
            float(
                np.mean(
                    [
                        hit_at_k(
                            rankings[
                                (
                                    system,
                                    question["qid"],
                                )
                            ],
                            question["gold"],
                            k,
                        )
                        for question in answerable
                    ]
                )
            )
            for k in ks
        ]

        mrr = float(
            np.mean(
                [
                    reciprocal_rank(
                        rankings[
                            (
                                system,
                                question["qid"],
                            )
                        ],
                        question["gold"],
                    )
                    for question in answerable
                ]
            )
        )

        metric_rows.append(
            {
                "system": system,
                "Hit@1": curve[0],
                "Hit@3": curve[2],
                "Hit@5": curve[4],
                "Hit@10": curve[9],
                "MRR": mrr,
            }
        )

        plt.plot(
            ks,
            curve,
            marker="o",
            label=system,
        )

    save_csv(
        METRICS_PATH,
        [
            "system",
            "Hit@1",
            "Hit@3",
            "Hit@5",
            "Hit@10",
            "MRR",
        ],
        metric_rows,
    )

    save_csv(
        DETAILS_PATH,
        [
            "system",
            "qid",
            "type",
            "gold_pages",
            "top10_pages",
            "Hit@1",
            "Hit@3",
            "Hit@5",
            "RR",
        ],
        detail_rows,
    )

    save_csv(
        TOP1_PATH,
        ["qid", "group", "score"],
        dense_top1_scores,
    )

    plt.xlabel("k")
    plt.ylabel("Hit@k")
    plt.title("Якість пошуку залежно від k")
    plt.xticks(ks)
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(HIT_FIGURE_PATH, dpi=200)
    plt.close()

    answerable_scores = [
        row["score"]
        for row in dense_top1_scores
        if row["group"] == "answerable"
    ]
    unanswerable_scores = [
        row["score"]
        for row in dense_top1_scores
        if row["group"] == "unanswerable"
    ]

    plt.figure(figsize=(9, 5))
    plt.hist(
        answerable_scores,
        bins=8,
        alpha=0.65,
        label="є відповідь",
    )
    plt.hist(
        unanswerable_scores,
        bins=8,
        alpha=0.65,
        label="немає відповіді",
    )
    plt.xlabel("Косинусна схожість top-1 чанка")
    plt.ylabel("Кількість запитань")
    plt.title("Розподіл top-1 схожості для dense A")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(SCORE_FIGURE_PATH, dpi=200)
    plt.close()

    print("\nМетрики пошуку:")

    for row in metric_rows:
        print(
            row["system"],
            f"Hit@1={row['Hit@1']:.3f}",
            f"Hit@3={row['Hit@3']:.3f}",
            f"Hit@5={row['Hit@5']:.3f}",
            f"Hit@10={row['Hit@10']:.3f}",
            f"MRR={row['MRR']:.3f}",
        )

    print("\nЗбережено:")
    print(METRICS_PATH)
    print(DETAILS_PATH)
    print(TOP1_PATH)
    print(HIT_FIGURE_PATH)
    print(SCORE_FIGURE_PATH)


if __name__ == "__main__":
    main()
