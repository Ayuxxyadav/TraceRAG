"""
MODULE 3: CHHOTE HELPER FUNCTIONS
Text cleaning, BM25 tokenization, code/year extraction, token counting, aur safe JSON parse.
"""

import json
import re


def clean_for_pdf(text):
    """PDF library (fpdf2) latin-1 support karti hai, isliye fancy symbols simple banate hain."""
    text = text.replace("—", "-").replace("–", "-").replace("−", "-")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("₹", "INR ")
    text = text.replace("≥", ">=").replace("≤", "<=")
    text = text.replace("**", "").replace("`", "")
    return text.encode("latin-1", "replace").decode("latin-1")


def normalize_text(text):
    """Search aur evaluation matching ke liye text lowercase aur clean karta hai."""
    text = text.lower()

    weird_spaces = ["\u202f", "\u00a0", "\u2009", "\u200b"]
    for ch in weird_spaces:
        text = text.replace(ch, " ")

    weird_dashes = ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "−"]
    for ch in weird_dashes:
        text = text.replace(ch, "-")

    text = text.replace("₹", "inr ")
    text = text.replace("**", "").replace("`", "")
    # 1,00,000 ko 100000 banata hai taaki number match fail na ho
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize_bm25(text):
    """BM25 ke liye hyphenated codes (ERR-PAY-302) poora bhi rakhta hai aur tod kar bhi."""
    cleaned = normalize_text(text)
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", cleaned)

    all_tokens = list(tokens)
    for tok in tokens:
        if "-" in tok:
            parts = tok.split("-")
            all_tokens.extend(parts)

    return all_tokens


def extract_codes(text):
    """Text se codes nikaalta hai jisme kam se kam ek digit ho (e.g., AMD-2026-06, ERR-PAY-302)."""
    candidates = re.findall(r"\b[A-Z]{2,6}(?:-[A-Z0-9]{2,6}){1,3}\b", text.upper())
    codes = set()
    for code in candidates:
        if any(ch.isdigit() for ch in code):
            codes.add(code)
    return sorted(codes)


def extract_years(text):
    """Text se 20xx saal nikaalta hai. Fiscal year '2026-27' ko ['2026', '2027'] bana deta hai."""
    upper_text = text.upper()
    years = set(re.findall(r"(?<![A-Z0-9-])(20\d{2})(?![0-9A-Z])", upper_text))

    fiscal_matches = re.findall(r"(?<![A-Z0-9-])(20\d{2})-(\d{2})(?![0-9A-Z])", upper_text)
    for y1, y2_short in fiscal_matches:
        years.add(y1)
        full_y2 = y1[:2] + y2_short
        years.add(full_y2)

    return sorted(years)


def detect_query_year_filter(query):
    """Sirf tab year filter lagata hai jab question me EK hi saal pucha ho (comparison me nahi)."""
    q_low = query.lower()
    compare_words = [" vs ", "versus", "compare", "comparison", "between"]
    for word in compare_words:
        if word in q_low:
            return None

    years = sorted(set(re.findall(r"(?<![A-Z0-9-])(20\d{2})(?![0-9A-Z])", query.upper())))
    if len(years) == 1:
        return years[0]
    return None


def estimate_tokens(text):
    """Simple andaza: lagbhag 4 characters = 1 token."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def parse_json_safe(raw_response):
    """LLM ka output string hota hai (kabhi ```json ke andar). Safe tarike se dict banata hai."""
    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    # Agar aage-peeche extra text aa gaya ho to sirf { ... } wala hissa nikaalo
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}

    return {}
