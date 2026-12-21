"""
rag_modules package:
Advanced RAG pipeline ko chhote, easy-to-read aur easy-to-revise modules me split kiya gaya hai.

Order to read & memorize:
1. config.py     -> .env keys, clients (Groq, Pinecone, models), aur call_llm()
2. memory.py     -> 4-Layer SurgicalMemory (chat history)
3. helpers.py    -> text cleaning, codes/years extraction, safe JSON parsing
4. parsing.py    -> raw file -> clean PDF -> intact tables & prose blocks
5. ingestion.py  -> Parent-Child chunking, Contextual Retrieval, Pinecone upload, TOC tree
6. retrieval.py  -> Filter -> HyDE -> Hybrid Search -> RRF -> Rerank -> PageIndex -> Compress -> Answer -> Verify
7. evaluation.py -> eval_qa.json accuracy scoring & table (memory=None)
"""
