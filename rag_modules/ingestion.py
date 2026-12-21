"""
MODULE 5: INGESTION (PARENT-CHILD + CONTEXTUAL RETRIEVAL + PINECONE + TOC)
Search ke liye chhota contextual child chunk, aur LLM ke liye poora parent section.
"""

import json
import re
import time

from .config import CHUNKS_FILE, NAMESPACE, call_llm, get_clients
from .helpers import extract_codes, extract_years
from .parsing import convert_raw_to_clean_pdf, parse_pdf_lines, reconstruct_sections


def generate_llm_context_prefix(doc_label, chapter, section, chunk_text):
    """Optional Anthropic-style 1-line LLM context jo chunk ko standalone banata hai."""
    prompt = (
        f"Document: {doc_label}\n"
        f"Chapter: {chapter}\n"
        f"Section: {section}\n"
        f"Chunk:\n{chunk_text}\n\n"
        "Write 1 short sentence (max 25 words) explaining who/what/which year/section "
        "this chunk refers to so it makes complete sense standalone. Return ONLY that sentence."
    )
    prefix = call_llm(prompt, temperature=0.0).replace("\n", " ").strip()
    if prefix.startswith("[Groq Error"):
        return ""
    return prefix


def build_parent_child_chunks(pdf_path, use_llm_prefix=False):
    """
    Search ke liye chhota child_text (with contextual header) banata hai,
    aur LLM ko dene ke liye poora parent_text (ya isolated AMD override row) rakhta hai.
    """
    num_pages, lines = parse_pdf_lines(pdf_path)
    sections = reconstruct_sections(lines)
    doc_label = pdf_path.stem.replace("_", " ")

    records = []

    def save_chunk(parent_id, chap, sec, chunk_type, body, codes, years, parent_text, all_codes):
        extra_prefix = ""
        if use_llm_prefix:
            extra_prefix = generate_llm_context_prefix(doc_label, chap, sec, body)
            time.sleep(0.3)

        header = f"{doc_label} | {chap} | {sec}"
        if codes:
            header = f"{header} | Codes: {', '.join(codes)}"
        if extra_prefix:
            header = f"{header} | {extra_prefix}"

        record = {
            "id": f"adv_{len(records)}",
            "parent_id": parent_id,
            "source": pdf_path.name,
            "chapter": chap,
            "section": sec,
            "chunk_type": chunk_type,
            "codes": sorted(set(all_codes)),
            "years": years,
            "child_text": f"[{header}] {body}",
            "parent_text": parent_text,
        }
        records.append(record)

    for chap, sec, blocks in sections:
        # Poore section ko jod kar parent_text banate hain
        parent_parts = []
        for block_type, block_data in blocks:
            if block_type == "table":
                _, hdr_line, sep_line, data_rows = block_data
                table_text = "\n".join([hdr_line, sep_line] + data_rows)
                parent_parts.append(table_text)
            else:
                parent_parts.append(str(block_data))

        parent_text = f"[{chap} | {sec}]\n" + "\n\n".join(parent_parts)
        if len(parent_text) > 3600:
            parent_text = parent_text[:3600] + "..."

        parent_id = f"{chap[:25]}::{sec[:40]}"
        parent_codes = extract_codes(parent_text)
        section_years = extract_years(f"{chap} {sec}")
        is_appendix_a = "APPENDIX A" in chap.upper()

        for block_type, block_data in blocks:
            if block_type == "table":
                headers, hdr_line, sep_line, data_rows = block_data
                for row in data_rows:
                    values = []
                    for col in row.strip("|").split("|"):
                        values.append(col.strip())

                    kv_pairs = []
                    for h, v in zip(headers, values):
                        if v:
                            kv_pairs.append(f"{h}: {v}")
                    row_text = " | ".join(kv_pairs)

                    row_codes = extract_codes(row_text)
                    row_years = extract_years(row_text)
                    if not row_years:
                        if len(section_years) == 1:
                            row_years = section_years
                        else:
                            row_years = ["all"]

                    # Appendix A ke AMD override rows ko alag parent banate hain taaki clash na ho
                    amd_ids = []
                    for code in row_codes:
                        if code.startswith("AMD-"):
                            amd_ids.append(code)

                    if is_appendix_a and amd_ids:
                        pid = f"amd_{amd_ids[0]}"
                        row_parent = (
                            f"[{chap} | Precedence: Overrides earlier chapters]\n"
                            f"{hdr_line}\n{sep_line}\n{row}"
                        )
                        all_codes = row_codes
                    else:
                        pid = parent_id
                        row_parent = parent_text
                        all_codes = row_codes + parent_codes

                    save_chunk(pid, chap, sec, "table_row", row_text, row_codes, row_years, row_parent, all_codes)
            else:
                text = str(block_data)
                if len(text) > 650:
                    sentences = re.split(r"(?<=\.)\s+(?=[A-Z0-9\-\[*])|\n", text)
                else:
                    sentences = [text]

                sub_chunks = []
                current_chunk = ""
                for sent in sentences:
                    sent = sent.strip()
                    if not sent:
                        continue
                    if len(current_chunk) + len(sent) <= 600:
                        current_chunk = f"{current_chunk} {sent}".strip()
                    else:
                        if current_chunk:
                            sub_chunks.append(current_chunk)
                        current_chunk = sent
                if current_chunk:
                    sub_chunks.append(current_chunk)

                for sc in sub_chunks:
                    sc_codes = extract_codes(sc)
                    sc_years = extract_years(sc)
                    if not sc_years:
                        if len(section_years) == 1:
                            sc_years = section_years
                        else:
                            sc_years = ["all"]

                    save_chunk(parent_id, chap, sec, "prose", sc, sc_codes, sc_years, parent_text, sc_codes)

    return num_pages, records


def ingest_file(input_path, use_llm_prefix=False):
    """Full ingestion: Raw file -> Clean PDF -> JSONL -> Pinecone vectors."""
    if not input_path.is_file():
        print(f"File not found: {input_path}\n")
        return []

    ext = input_path.suffix.lower()
    if ext == ".md" or ext == ".txt":
        pdf_path = convert_raw_to_clean_pdf(input_path)
    elif ext == ".pdf":
        pdf_path = input_path
        print(f"Step 1/4: Using PDF directly: {pdf_path.name}")
    else:
        print("Supported formats: .md, .txt, or .pdf\n")
        return []

    num_pages, records = build_parent_child_chunks(pdf_path, use_llm_prefix=use_llm_prefix)

    prose_count = 0
    parent_ids = set()
    for r in records:
        parent_ids.add(r["parent_id"])
        if r["chunk_type"] == "prose":
            prose_count += 1
    row_count = len(records) - prose_count
    print(f"Step 2/4: Parsed {pdf_path.name} ({num_pages}p) -> {len(parent_ids)} parents, {len(records)} chunks ({prose_count} prose, {row_count} rows)")

    # Local JSONL me save karte hain (BM25 aur parent lookup ke liye)
    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Step 3/4: Saved local chunks -> {CHUNKS_FILE}")

    # Dense vectors bana kar Pinecone me 50-50 ke batch me upload karte hain
    _, index, embedder, _ = get_clients()
    child_texts = []
    for r in records:
        child_texts.append(r["child_text"])

    vectors = embedder.encode(child_texts, normalize_embeddings=True)

    pinecone_records = []
    for r, vec in zip(records, vectors):
        pinecone_records.append({
            "id": r["id"],
            "values": vec.tolist(),
            "metadata": {
                "source": r["source"],
                "section": r["section"][:120],
                "parent_id": r["parent_id"][:120],
                "years": r["years"],
                "text": r["child_text"][:1000],
            },
        })

    try:
        index.delete(delete_all=True, namespace=NAMESPACE)
    except Exception:
        pass

    batch_size = 50
    for i in range(0, len(pinecone_records), batch_size):
        batch = pinecone_records[i : i + batch_size]
        index.upsert(vectors=batch, namespace=NAMESPACE)
        print(f"  -> Uploaded vectors {i + 1} to {i + len(batch)}")

    print(f"Step 4/4: Done! Stored {len(records)} vectors in Pinecone namespace='{NAMESPACE}'.\n")
    return records


def load_local_chunks():
    """Saved advanced_chunks.jsonl file se chunks load karta hai."""
    if not CHUNKS_FILE.is_file():
        return []

    records = []
    text = CHUNKS_FILE.read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def build_toc_tree(records):
    """PageIndex ke liye unique parent sections ka lightweight Table of Contents banata hai."""
    toc = []
    seen_parent_ids = set()

    for r in records:
        pid = r["parent_id"]
        if pid in seen_parent_ids:
            continue
        seen_parent_ids.add(pid)

        preview_text = r["child_text"].split("]", 1)[-1].strip()[:140]
        toc.append({
            "parent_id": pid,
            "section": r["section"][:80],
            "preview": preview_text,
        })

    return toc[:60]
