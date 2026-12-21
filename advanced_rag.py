"""
ADVANCED RAG ENTRY POINT (CLI Menu)
Saara code chhote, easy-to-read modules me 'rag_modules/' folder ke andar hai.
Yahan se aap poora pipeline run kar sakte hain (aur sabhi 28 functions re-exported hain).
"""

import json
from pathlib import Path

from rag_modules.config import DEFAULT_RAW, EVAL_FILE, call_llm, get_clients
from rag_modules.evaluation import run_eval_suite, score_answer
from rag_modules.helpers import (
    clean_for_pdf,
    detect_query_year_filter,
    estimate_tokens,
    extract_codes,
    extract_years,
    normalize_text,
    parse_json_safe,
    tokenize_bm25,
)
from rag_modules.ingestion import (
    build_parent_child_chunks,
    build_toc_tree,
    generate_llm_context_prefix,
    ingest_file,
    load_local_chunks,
)
from rag_modules.memory import SurgicalMemory
from rag_modules.parsing import (
    convert_raw_to_clean_pdf,
    parse_pdf_lines,
    reconstruct_sections,
)
from rag_modules.retrieval import (
    compress_contexts,
    pageindex_select_parents,
    print_result,
    retrieve_and_generate,
    rrf_fuse,
    self_verify_answer,
    transform_query_hyde,
)

# Public exports list (saare 28 core symbols yahan se bhi import ho sakte hain)
__all__ = [
    "get_clients",
    "call_llm",
    "SurgicalMemory",
    "clean_for_pdf",
    "normalize_text",
    "tokenize_bm25",
    "extract_codes",
    "extract_years",
    "detect_query_year_filter",
    "estimate_tokens",
    "parse_json_safe",
    "convert_raw_to_clean_pdf",
    "parse_pdf_lines",
    "reconstruct_sections",
    "generate_llm_context_prefix",
    "build_parent_child_chunks",
    "ingest_file",
    "load_local_chunks",
    "build_toc_tree",
    "transform_query_hyde",
    "pageindex_select_parents",
    "rrf_fuse",
    "compress_contexts",
    "self_verify_answer",
    "retrieve_and_generate",
    "print_result",
    "score_answer",
    "run_eval_suite",
]


def main():
    """Simple 4-option CLI menu: Ingest, Ask, Accuracy Eval, Exit."""
    records = load_local_chunks()
    if records:
        toc = build_toc_tree(records)
    else:
        toc = []

    memory = SurgicalMemory()

    if EVAL_FILE.is_file():
        eval_count = len(json.loads(EVAL_FILE.read_text(encoding="utf-8")))
    else:
        eval_count = 0

    print(f"Advanced RAG Ready | Local chunks: {len(records)} | TOC nodes: {len(toc)} | Eval QAs: {eval_count}")

    while True:
        print("\n=== Production Advanced RAG ===")
        print("1. Ingest raw data (.md/.txt/.pdf -> Clean PDF -> JSONL -> Pinecone)")
        print("2. Ask a single question (Full Pipeline + Trace + Verification)")
        print("3. Run pure accuracy eval (eval_qa.json -> Accuracy % Table)")
        print("4. Exit")
        choice = input("Choose (1/2/3/4): ").strip()

        if choice == "1":
            p_in = input(f"Enter raw file path (Enter for {DEFAULT_RAW}): ").strip().strip("'\"")
            if p_in:
                file_path = Path(p_in)
            else:
                file_path = DEFAULT_RAW

            llm_answer = input("Add LLM Contextual Prefix per chunk? (y/N): ").strip().lower()
            use_prefix = (llm_answer == "y" or llm_answer == "yes")

            records = ingest_file(file_path, use_llm_prefix=use_prefix)
            if records:
                toc = build_toc_tree(records)
                memory.reset()
        elif choice == "2":
            if not records:
                print("Run option 1 first to ingest a file.\n")
                continue
            question = input("Your question: ").strip()
            if question:
                result = retrieve_and_generate(question, records, toc, memory=memory)
                print_result(result)
        elif choice == "3":
            if not records:
                print("Run option 1 first to ingest a file.\n")
                continue
            run_eval_suite(records, toc)
        elif choice == "4":
            print("Bye!")
            break
        else:
            print("Invalid choice. Enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()
