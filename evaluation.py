"""Offline audit of saved answers against the canonical chunk and page records."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "research"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalized(text):
    return " ".join(text.split())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def figures(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))


def audit_claim(claim, answer, chunks, pages):
    number = claim["source"]
    valid = type(number) is int and 1 <= number <= len(answer["sources"])
    cited = answer["sources"][number-1] if valid else {}
    record = chunks.get(claim["chunk_id"], {})
    meta = record.get("meta", {})
    page = pages.get((meta.get("file"), meta.get("pdf_page")), "")
    text = normalized(record.get("text", ""))
    quote = normalized(claim["quote"])
    label = f"{meta.get('file')} p.{meta.get('pdf_page')}"
    checks = {
        "source_id": bool(record and valid and cited["id"] == claim["chunk_id"]),
        "page_label": bool(record and claim["citation"] == cited.get("label") == label),
        "source_url": bool(record and claim["url"] == cited.get("url") == meta["url"]),
        "passage": bool(text and text == cited.get("text") and text in normalized(page)),
        "quote_match": bool(quote and quote in text and quote in normalized(page)),
        "date_valid": bool(record and meta["published"] == cited.get("published")
                           and meta["published"] <= answer["as_of"]),
    }
    extra = figures(claim["statement"]) - figures(quote)
    return dict(**checks, traceable=all(checks.values()), ticker=meta.get("ticker"),
                outside_quote=" | ".join(sorted(extra)),
                outside_passage=" | ".join(sorted(extra - figures(text))))


def review_answers(answers, chunks, pages, rubric):
    rows = []
    for case, answer in answers.items():
        for n, claim in enumerate(answer["claims"], 1):
            checks = audit_claim(claim, answer, chunks, pages)
            key = f"{case}-{n}"
            review = rubric.get(key, {})
            signature = digest([answer["question"], answer["as_of"], claim, chunks.get(claim["chunk_id"])])
            current = review.get("signature") == signature and checks["traceable"]
            rows.append(dict(case=case, claim_id=key, statement=claim["statement"],
                             quote=claim["quote"], citation=claim["citation"], **checks,
                             support=review["support"] if current else "unreviewed",
                             note=review["note"] if current else "Review the claim against the current evidence.",
                             signature=signature))
    return rows
