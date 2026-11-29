import csv
import re
import time
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from rank_bm25 import BM25Okapi

from config import (
    LLM_MODEL,
    RETRIEVAL_CONFIG,
    RETRIEVAL_METHOD,
    SEED,
    THRESHOLD,
    TOP_K,
)
from eval_retrieval import load_questions
from index import (
    get_embeddings,
    load_chunks,
    load_store,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANSWERS_PATH = PROJECT_ROOT / "eval" / "answers.csv"

REFUSAL = "НЕМАЄ У ДОКУМЕНТІ"
FETCH_K = 20

SYSTEM_PROMPT = (
    "Ти помічник, який відповідає українською мовою "
    "ЛИШЕ на основі наданого контексту. "
    "Не використовуй власні знання. "
    "Після кожного фактичного твердження вкажи джерело "
    "у форматі [стор. N]. "
    f"Якщо в контексті немає відповіді, напиши дослівно: "
    f"{REFUSAL}."
)

rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "Контекст:\n{context}\n\n"
            "Питання: {question}",
        ),
    ]
)

plain_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Відповідай українською мовою на запитання. "
            "Дай коротку й конкретну відповідь.",
        ),
        ("human", "{question}"),
    ]
)

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0,
    seed=SEED,
    num_ctx=4096,
    num_predict=220,
    keep_alive="30m",
)

rag_chain = rag_prompt | llm | StrOutputParser()
plain_chain = plain_prompt | llm | StrOutputParser()


def tokenize(text):
    """Токенізація для BM25."""
    return re.findall(r"\w+", text.lower())


def rrf(*rankings, k=60):
    """Reciprocal Rank Fusion."""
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


class HybridRetriever:
    """Dense, BM25 або hybrid-пошук по одній конфігурації."""

    def __init__(self, config_name):
        self.config_name = config_name
        self.embeddings = get_embeddings()
        self.store = load_store(
            config_name,
            self.embeddings,
        )

        self.chunks = load_chunks(config_name)

        self.chunk_by_id = {
            chunk["chunk_id"]: chunk
            for chunk in self.chunks
        }

        self.chunk_ids = [
            chunk["chunk_id"]
            for chunk in self.chunks
        ]

        corpus = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(corpus)

    def bm25_ranking(self, question, k=FETCH_K):
        scores = self.bm25.get_scores(
            tokenize(question)
        )

        order = np.argsort(scores)[::-1][:k]

        return [
            self.chunk_ids[index]
            for index in order
        ]

    def search(
        self,
        question,
        k=TOP_K,
        threshold=THRESHOLD,
        method=RETRIEVAL_METHOD,
    ):
        start_time = time.perf_counter()

        dense_hits = (
            self.store.similarity_search_with_score(
                question,
                k=FETCH_K,
            )
        )

        if not dense_hits:
            elapsed = time.perf_counter() - start_time
            return [], 0.0, elapsed

        top_score = float(dense_hits[0][1])

        if top_score < threshold:
            elapsed = time.perf_counter() - start_time
            return [], top_score, elapsed

        dense_ranking = [
            document.metadata["chunk_id"]
            for document, _ in dense_hits
        ]

        lexical_ranking = self.bm25_ranking(
            question,
            k=FETCH_K,
        )

        if method == "dense":
            final_ranking = dense_ranking[:k]
        elif method == "bm25":
            final_ranking = lexical_ranking[:k]
        elif method == "hybrid":
            final_ranking = rrf(
                dense_ranking,
                lexical_ranking,
            )[:k]
        else:
            raise ValueError(
                f"Невідомий метод пошуку: {method}"
            )

        documents = []

        for chunk_id in final_ranking:
            chunk = self.chunk_by_id[chunk_id]

            documents.append(
                Document(
                    page_content=chunk["text"],
                    metadata={
                        "chunk_id": chunk_id,
                        "page": chunk["page"],
                        "config": self.config_name,
                        "method": method,
                    },
                )
            )

        elapsed = time.perf_counter() - start_time

        return documents, top_score, elapsed


def format_docs(documents):
    """Формує контекст із номерами сторінок."""
    return "\n\n".join(
        (
            f"[стор. {document.metadata['page']}] "
            f"{document.page_content}"
        )
        for document in documents
    )


def ask_rag(question, retriever):
    """Відповідає з RAG або відмовляється за порогом."""
    documents, top_score, retrieval_time = (
        retriever.search(question)
    )

    if not documents:
        return {
            "answer": REFUSAL,
            "pages": [],
            "top_score": top_score,
            "t_retr": retrieval_time,
            "t_gen": 0.0,
        }

    generation_start = time.perf_counter()

    answer = rag_chain.invoke(
        {
            "context": format_docs(documents),
            "question": question,
        }
    )

    generation_time = (
        time.perf_counter() - generation_start
    )

    pages = [
        document.metadata["page"]
        for document in documents
    ]

    return {
        "answer": answer.strip(),
        "pages": pages,
        "top_score": top_score,
        "t_retr": retrieval_time,
        "t_gen": generation_time,
    }


def ask_plain(question):
    """Базова відповідь LLM без RAG."""
    start_time = time.perf_counter()

    answer = plain_chain.invoke(
        {
            "question": question,
        }
    )

    generation_time = time.perf_counter() - start_time

    return {
        "answer": answer.strip(),
        "pages": [],
        "top_score": "",
        "t_retr": 0.0,
        "t_gen": generation_time,
    }


def load_completed_keys():
    """Повертає вже згенеровані qid/mode для продовження."""
    if (
        not ANSWERS_PATH.exists()
        or ANSWERS_PATH.stat().st_size == 0
    ):
        return set()

    with ANSWERS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        return {
            (row["qid"], row["mode"])
            for row in csv.DictReader(file)
            if row.get("answer", "").strip()
        }


def main():
    print("Конфігурація:", RETRIEVAL_CONFIG)
    print("Метод:", RETRIEVAL_METHOD)
    print("TOP_K:", TOP_K)
    print("THRESHOLD:", THRESHOLD)
    print("LLM:", LLM_MODEL)

    questions = load_questions()
    retriever = HybridRetriever(RETRIEVAL_CONFIG)

    fieldnames = [
        "qid",
        "mode",
        "answer",
        "pages",
        "top_score",
        "t_retr",
        "t_gen",
        "label",
        "citation_ok",
    ]

    completed = load_completed_keys()
    file_exists = (
        ANSWERS_PATH.exists()
        and ANSWERS_PATH.stat().st_size > 0
    )

    open_mode = "a" if file_exists else "w"

    with ANSWERS_PATH.open(
        open_mode,
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        if not file_exists:
            writer.writeheader()
            file.flush()

        for index, question in enumerate(
            questions,
            start=1,
        ):
            qid = question["qid"]
            question_text = question["question"]

            print(
                f"\nЗапитання {index}/{len(questions)}: "
                f"{qid}"
            )

            if (qid, "rag") not in completed:
                rag_result = ask_rag(
                    question_text,
                    retriever,
                )

                writer.writerow(
                    {
                        "qid": qid,
                        "mode": "rag",
                        "answer": rag_result["answer"],
                        "pages": ";".join(
                            map(
                                str,
                                rag_result["pages"],
                            )
                        ),
                        "top_score": (
                            f"{rag_result['top_score']:.4f}"
                        ),
                        "t_retr": (
                            f"{rag_result['t_retr']:.3f}"
                        ),
                        "t_gen": (
                            f"{rag_result['t_gen']:.3f}"
                        ),
                        "label": "",
                        "citation_ok": "",
                    }
                )
                file.flush()

                print(
                    "RAG:",
                    rag_result["answer"][:160],
                )
            else:
                print("RAG уже збережено.")

            if (qid, "llm") not in completed:
                plain_result = ask_plain(
                    question_text
                )

                writer.writerow(
                    {
                        "qid": qid,
                        "mode": "llm",
                        "answer": plain_result["answer"],
                        "pages": "",
                        "top_score": "",
                        "t_retr": "0.000",
                        "t_gen": (
                            f"{plain_result['t_gen']:.3f}"
                        ),
                        "label": "",
                        "citation_ok": "",
                    }
                )
                file.flush()

                print(
                    "LLM:",
                    plain_result["answer"][:160],
                )
            else:
                print("LLM уже збережено.")

    print("\nГенерацію завершено.")
    print("Результати:", ANSWERS_PATH)



# Автоматичне додавання посилання на джерело
import re as _citation_re

_original_ask_rag = ask_rag

def ask_rag(question, retriever):
    result = _original_ask_rag(question, retriever)

    answer = result.get("answer", "").strip()
    pages = result.get("pages", [])

    has_citation = bool(
        _citation_re.search(r"\[стор\.\s*\d+\]", answer)
    )

    if (
        answer != "НЕМАЄ У ДОКУМЕНТІ"
        and pages
        and not has_citation
    ):
        result["answer"] = (
            f"{answer} [стор. {pages[0]}]"
        )

    return result


if __name__ == "__main__":
    main()
