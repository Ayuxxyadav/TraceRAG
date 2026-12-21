"""
MODULE 6: RETRIEVAL, RERANKING, PAGEINDEX, COMPRESSION & SELF-VERIFY
Flow: Filter -> HyDE -> Hybrid (Dense + BM25) -> RRF -> Rerank -> PageIndex ->
      Auto AMD Cross-Ref -> Compress -> Grounded Answer -> Self-Verify
"""

import json
import re

from rank_bm25 import BM25Okapi

from .config import NAMESPACE, call_llm, get_clients
from .helpers import (
    detect_query_year_filter,
    estimate_tokens,
    parse_json_safe,
    tokenize_bm25,
)


def transform_query_hyde(query, recent_context=""):
    """
    Query Rewrite + HyDE (ek hi LLM call me):
    - rewritten_query: standalone clean search query (codes/years safe rakh kar)
    - hyde_passage: hypothetical 2-line answer taaki dense search answer-to-answer match kare
    """
    history_block = ""
    if recent_context:
        history_block = f"Recent Chat (pronouns only):\n{recent_context}\n\n"

    prompt = (
        f"{history_block}User Question: {query}\n"
        'Return strict JSON: {"rewritten_query": "standalone query keeping codes/IDs/years", '
        '"hyde_passage": "2-sentence factual hypothetical excerpt directly answering the question"}'
    )
    raw_response = call_llm(prompt, json_mode=True, temperature=0.1)
    parsed_data = parse_json_safe(raw_response)

    rewritten_query = str(parsed_data.get("rewritten_query") or query).strip()
    hyde_passage = str(parsed_data.get("hyde_passage") or rewritten_query).strip()
    return rewritten_query, hyde_passage


def pageindex_select_parents(query, toc, max_nodes=2):
    """Vector search ke bina seedha TOC tree padh kar multi-hop ya override sections chunta hai."""
    if not toc:
        return []

    prompt = (
        f"Question: {query}\n"
        f"TOC:\n{json.dumps(toc, ensure_ascii=False)}\n"
        f"Select up to {max_nodes} parent_id entries for rules/amendments (prefer overrides if dates apply). "
        'Return strict JSON: {"selected_parent_ids": ["..."]}'
    )
    raw_response = call_llm(prompt, json_mode=True, temperature=0.0)
    parsed_data = parse_json_safe(raw_response)

    valid_ids = set()
    for node in toc:
        valid_ids.add(node["parent_id"])

    selected_ids = []
    for pid in parsed_data.get("selected_parent_ids", []):
        if isinstance(pid, str) and pid in valid_ids:
            selected_ids.append(pid)

    return selected_ids[:max_nodes]


def rrf_fuse(rank_lists, k=60):
    """Reciprocal Rank Fusion: Dense aur BM25 rankings ko formula 1 / (k + rank) se merge karta hai."""
    scores = {}
    for rank_list in rank_lists:
        for rank, chunk_id in enumerate(rank_list, start=1):
            old_score = scores.get(chunk_id, 0.0)
            scores[chunk_id] = old_score + (1.0 / (k + rank))

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def compress_contexts(query, selected_chunks):
    """Context Rot hatane ke liye ek batched LLM call me sirf relevant lines/formulas rakhta hai."""
    if not selected_chunks:
        return selected_chunks

    block_list = []
    for item in selected_chunks:
        block_list.append(f"ID={item['id']} | SECTION={item['section']}\n{item['text']}")
    blocks_text = "\n\n".join(block_list)

    prompt = (
        f"Question: {query}\n\n"
        f"Sections:\n{blocks_text}\n\n"
        "For EACH ID copy ONLY verbatim sentences/formulas/thresholds/dates/exceptions/"
        'clause IDs/table rows relevant to Question (or "NONE"). '
        'Return strict JSON: {"compressed": {"<ID>": "<extract or NONE>"}}'
    )
    raw_response = call_llm(prompt, json_mode=True, temperature=0.0)
    mapping = parse_json_safe(raw_response).get("compressed", {})

    if not isinstance(mapping, dict) or not mapping:
        fallback = []
        for item in selected_chunks:
            fallback.append({**item, "compressed_text": item["text"]})
        return fallback

    compressed_list = []
    for item in selected_chunks:
        extracted = str(mapping.get(item["id"], "")).strip()
        if extracted and extracted.upper() != "NONE":
            compressed_list.append({**item, "compressed_text": extracted})

    if compressed_list:
        return compressed_list

    fallback = []
    for item in selected_chunks:
        fallback.append({**item, "compressed_text": item["text"]})
    return fallback


def self_verify_answer(query, context_blocks, answer):
    """Check karta hai ki answer ka har claim aur number CONTEXT me hai ya nahi."""
    prompt = (
        f"QUESTION: {query}\n\n"
        f"CONTEXT:\n{context_blocks}\n\n"
        f"ANSWER:\n{answer}\n\n"
        "Check every claim/number is strictly supported by CONTEXT "
        "(formula arithmetic and honest 'I don't know from the provided document.' count as supported=true). "
        'Return strict JSON: {"supported": true, "unsupported_claims": []}'
    )
    raw_response = call_llm(prompt, json_mode=True, temperature=0.0)
    parsed_data = parse_json_safe(raw_response)

    if "supported" not in parsed_data:
        return {"supported": None, "unsupported_claims": []}

    return {
        "supported": bool(parsed_data["supported"]),
        "unsupported_claims": list(parsed_data.get("unsupported_claims") or []),
    }


def _get_pinecone_matches(response):
    """Pinecone SDK object ya dict dono se matches list safe tarike se nikaalta hai."""
    matches = getattr(response, "matches", None)
    if matches is not None:
        return matches
    return response["matches"]


def retrieve_and_generate(query, records, toc, memory=None, year_filter=None, top_candidates=20, top_final=5):
    """Poora Advanced RAG pipeline chalata hai aur answer + trace + verification deta hai."""
    _, index, embedder, reranker = get_clients()

    # Step 1: Metadata Pre-Filtering (Pinecone aur BM25 dono par; "all" chunks safe rehte hain)
    if year_filter is not None:
        active_year = year_filter
    else:
        active_year = detect_query_year_filter(query)

    if active_year:
        filtered_chunks = []
        for r in records:
            years = r.get("years", ["all"])
            if active_year in years or "all" in years:
                filtered_chunks.append(r)
        if not filtered_chunks:
            filtered_chunks = records
            active_year = None
    else:
        filtered_chunks = records

    chunk_map = {}
    for r in filtered_chunks:
        chunk_map[r["id"]] = r

    # Step 2: Query Rewrite + HyDE
    recent_ctx = ""
    if memory is not None:
        recent_ctx = memory.recent_context_text()
    rewritten_query, hyde_passage = transform_query_hyde(query, recent_ctx)

    # Step 3: Dense Vector Search (Pinecone)
    search_text = f"{rewritten_query} {hyde_passage}"
    query_vector = embedder.encode(search_text, normalize_embeddings=True).tolist()

    query_kwargs = {
        "vector": query_vector,
        "top_k": top_candidates,
        "include_metadata": True,
        "namespace": NAMESPACE,
    }
    if active_year:
        query_kwargs["filter"] = {"years": {"$in": [active_year, "all"]}}

    matches = _get_pinecone_matches(index.query(**query_kwargs))

    # Agar purane vectors me 'years' metadata nahi tha to bina filter retry karo
    if not matches and active_year:
        query_kwargs.pop("filter", None)
        matches = _get_pinecone_matches(index.query(**query_kwargs))
        active_year = None
        filtered_chunks = records
        chunk_map = {}
        for r in records:
            chunk_map[r["id"]] = r

    dense_ids = []
    for m in matches:
        match_id = getattr(m, "id", None)
        if not match_id:
            match_id = m.get("id", "")
        if match_id in chunk_map:
            dense_ids.append(match_id)

    # Step 4: Sparse BM25 Search (exact original query par, codes safe rakhne ke liye)
    corpus_tokens = []
    for r in filtered_chunks:
        corpus_tokens.append(tokenize_bm25(r["child_text"]))
    bm25 = BM25Okapi(corpus_tokens)
    bm25_scores = bm25.get_scores(tokenize_bm25(query))

    ranked_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
    sparse_ids = []
    for i in ranked_indices[:top_candidates]:
        if bm25_scores[i] > 0:
            sparse_ids.append(filtered_chunks[i]["id"])

    # Step 5: RRF Fusion (Dense + BM25 rankings merge)
    fused_results = rrf_fuse([dense_ids, sparse_ids], k=60)[:top_candidates]
    rrf_map = dict(fused_results)

    candidates = []
    for cid, _ in fused_results:
        candidates.append(chunk_map[cid])

    # Step 6: Two-Pass Cross-Encoder Reranking (duplicate parent hata kar)
    selected_chunks = []
    seen_parent_ids = set()

    if candidates:
        pairs = []
        for c in candidates:
            pairs.append((query, c["child_text"]))
        ce_scores = reranker.predict(pairs)

        scored_candidates = sorted(zip(candidates, ce_scores), key=lambda x: float(x[1]), reverse=True)
        for c, ce_score in scored_candidates:
            if c["parent_id"] in seen_parent_ids:
                continue
            seen_parent_ids.add(c["parent_id"])
            selected_chunks.append({
                "id": c["id"],
                "parent_id": c["parent_id"],
                "section": c["section"],
                "chunk_type": c.get("chunk_type", "prose"),
                "rrf_score": round(rrf_map.get(c["id"], 0.0), 4),
                "ce_score": round(float(ce_score), 3),
                "text": c["parent_text"],
            })
            if len(selected_chunks) >= top_final:
                break

    # Step 7: PageIndex Tree Navigation (multi-hop TOC sections)
    toc_hits = pageindex_select_parents(query, toc, max_nodes=2)
    parent_lookup = {}
    for r in records:
        parent_lookup.setdefault(r["parent_id"], r)

    for pid in toc_hits:
        if pid in parent_lookup and pid not in seen_parent_ids:
            r = parent_lookup[pid]
            selected_chunks.append({
                "id": f"{r['id']}_toc",
                "parent_id": pid,
                "section": f"{r['section']} [PageIndex]",
                "chunk_type": "pageindex",
                "rrf_score": 0.0,
                "ce_score": 0.0,
                "text": r["parent_text"],
            })
            seen_parent_ids.add(pid)

    # Step 8: Auto Cross-Reference (AMD-2026-XX ka zikr ho to uska override row bhi laao)
    amd_map = {}
    for r in records:
        if r["parent_id"].startswith("amd_"):
            amd_map[r["parent_id"]] = r

    referenced_amds = set()
    for s in selected_chunks:
        found = re.findall(r"AMD-\d{4}-\d{2}", s["text"].upper())
        for code in found:
            referenced_amds.add(f"amd_{code}")

    for apid in sorted(referenced_amds):
        if apid in amd_map and apid not in seen_parent_ids:
            r = amd_map[apid]
            selected_chunks.append({
                "id": f"{r['id']}_xref",
                "parent_id": apid,
                "section": f"{r['section']} [Auto Cross-Ref]",
                "chunk_type": "override",
                "rrf_score": 0.0,
                "ce_score": 0.0,
                "text": r["parent_text"],
            })
            seen_parent_ids.add(apid)

    if not selected_chunks:
        return {
            "answer": "I don't know from the provided document.",
            "chunks": [],
            "verification": {"supported": True, "unsupported_claims": []},
            "stats": {},
        }

    # Step 9: Context Compression (filler hatao, token saving % nikalo)
    raw_tokens = 0
    for s in selected_chunks:
        raw_tokens += estimate_tokens(s["text"])

    compressed_chunks = compress_contexts(query, selected_chunks)
    ctx_parts = []
    for s in compressed_chunks:
        body = s.get("compressed_text", s["text"])
        ctx_parts.append(f"[{s['id']} | {s['section']}]\n{body}")
    context_blocks = "\n\n===\n\n".join(ctx_parts)
    compressed_tokens = estimate_tokens(context_blocks)

    if raw_tokens > 0:
        tokens_saved_pct = round((1 - compressed_tokens / raw_tokens) * 100, 1)
    else:
        tokens_saved_pct = 0.0

    # Step 10: Grounded Answer Generation (4 strict rules + inline citations)
    system_prompt = (
        "You are a precise document assistant. Follow these 4 rules strictly:\n"
        "1. Answer ONLY using facts explicitly present in CONTEXT.\n"
        "2. If a newer amendment/override (Appendix A / AMD-2026-XX) overrides an older rule, "
        "apply the override and cite the AMD ID.\n"
        '3. If the answer is missing from CONTEXT, respond exactly: "I don\'t know from the provided document."\n'
        "4. Cite clauses inline as [section/clause]. Never treat USER_MEMORY as factual document evidence. "
        "If a prerequisite like Tier-1 uptime >= 99.9% is not stated in the question, note the assumption explicitly."
    )

    if memory is not None:
        memory_block = memory.format_for_prompt()
    else:
        memory_block = "None"

    user_prompt = (
        f"USER_MEMORY:\n{memory_block}\n\n"
        f"CONTEXT:\n{context_blocks}\n\n"
        f"QUESTION: {query}"
    )
    final_answer = call_llm(user_prompt, system=system_prompt, temperature=0.0)

    # Step 11: Self-Verification Pass
    verification = self_verify_answer(query, context_blocks, final_answer)

    if memory is not None:
        memory.record_turn(query, final_answer)

    return {
        "answer": final_answer,
        "chunks": compressed_chunks,
        "verification": verification,
        "stats": {
            "year_filter": active_year or "All",
            "rewritten_query": rewritten_query,
            "dense_hits": len(dense_ids),
            "bm25_hits": len(sparse_ids),
            "pageindex_adds": len(toc_hits),
            "final_chunks": len(compressed_chunks),
            "raw_tokens": raw_tokens,
            "comp_tokens": compressed_tokens,
            "tokens_saved_pct": tokens_saved_pct,
        },
    }


def print_result(result):
    """Pipeline ka trace, token saving, answer aur verification status cleanly print karta hai."""
    stats = result.get("stats", {})
    ver = result.get("verification", {})

    print("\n--- Pipeline Trace ---")
    if stats:
        print(f"Year Filter     : {stats['year_filter']} | Rewritten: {stats['rewritten_query']}")
        print(f"Retrieval       : Dense={stats['dense_hits']} | BM25={stats['bm25_hits']} | PageIndex={stats['pageindex_adds']} -> Compressed Chunks={stats['final_chunks']}")
        print(f"Context Tokens  : ~{stats['raw_tokens']} -> ~{stats['comp_tokens']} ({stats['tokens_saved_pct']:+.1f}% saved)")

    for i, c in enumerate(result["chunks"], start=1):
        print(f"  [{i}] {c['id']} | {c['chunk_type']:<9} | RRF={c['rrf_score']:.4f} | CE={c['ce_score']:>6.3f} | {c['section'][:54]}")

    supported = ver.get("supported")
    if supported is True:
        badge = "PASS (Grounded)"
    elif supported is False:
        badge = "FLAGGED"
    else:
        badge = "SKIPPED"

    print("\n--- Answer ---")
    print(result["answer"])
    print(f"\n--- Self-Verification: {badge} ---")
    if ver.get("unsupported_claims"):
        print(f"Unsupported claims: {ver['unsupported_claims']}")
    print()
