"""
Evidence auditing utilities for MediLit Intelligence.

The verifier is deliberately independent of the answer-generation LLM:
it compares answer claims with retrieved passages using lexical coverage,
numeric consistency, and citation checks. It is a transparent heuristic,
not a clinically validated fact checker.
"""
from __future__ import annotations
import re
from collections import defaultdict

STOP = {
    "the","a","an","is","are","was","were","be","been","being","of","to","in",
    "on","for","with","and","or","that","this","these","those","it","as","by",
    "from","which","what","how","does","do","did","using","used","reported",
    "study","paper","model","models","result","results"
}

def _tokens(text):
    return {
        t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9-]*", (text or "").lower())
        if len(t) > 2 and t not in STOP
    }

def split_claims(answer):
    """Split generated prose into auditable sentence-level claims."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", answer or "")
    claims=[]
    for part in parts:
        cleaned=re.sub(r"\[(?:S\d+|source\s*\d+)\]", "", part).strip(" -*\t")
        if len(_tokens(cleaned)) >= 2:
            claims.append(cleaned)
    return claims

def verify_claims(answer, evidence, min_overlap=0.28):
    """
    Return claim-level lexical evidence checks.
    evidence: list of dicts with title, page_number/page, text.
    """
    claims=split_claims(answer)
    output=[]
    for claim in claims:
        ct=_tokens(claim)
        nums=set(re.findall(r"\b\d+(?:\.\d+)?%?\b",claim))
        best=None
        for idx,item in enumerate(evidence or [],1):
            body=item.get("text","")
            et=_tokens(body)
            overlap=len(ct & et)/max(1,len(ct))
            evidence_nums=set(re.findall(r"\b\d+(?:\.\d+)?%?\b",body))
            number_match=not nums or nums.issubset(evidence_nums)
            score=overlap + (0.25 if nums and number_match else 0)
            if best is None or score>best["score"]:
                best={"source":f"S{idx}","title":item.get("title","Unknown"),
                      "page":item.get("page_number",item.get("page","?")),
                      "score":round(score,3),"token_overlap":round(overlap,3),
                      "numbers_supported":number_match,"text":body}
        supported=bool(best and best["token_overlap"]>=min_overlap and best["numbers_supported"])
        output.append({
            "claim":claim,
            "status":"SUPPORTED (heuristic)" if supported else "UNSUPPORTED / NEEDS REVIEW",
            "best_evidence":None if best is None else {
                k:v for k,v in best.items() if k!="text"
            }
        })
    unsupported=[x for x in output if x["status"]!="SUPPORTED (heuristic)"]
    return {
        "claims":output,
        "supported_count":len(output)-len(unsupported),
        "unsupported_count":len(unsupported),
        "overall":"PASS (heuristic)" if output and not unsupported else "REVIEW / ABSTAIN",
        "note":"Independent lexical/numeric audit; not a semantic proof of entailment."
    }

def _year(text):
    m=re.search(r"\b(?:19|20)\d{2}\b",text or "")
    return int(m.group()) if m else None

def _metric(text):
    patterns=[
        r"\baccuracy\b",r"\bprecision\b",r"\brecall\b",r"\bf1(?:[- ]score)?\b",
        r"\bauroc\b",r"\bdice(?: coefficient)?\b",r"\bmiou\b",r"\bsensitivity\b",
        r"\bspecificity\b"
    ]
    for p in patterns:
        m = re.search(p, text or "", re.I)
        if m:
            return m.group(0).lower()
    return None

def detect_contradictions(evidence):
    """
    Detect candidate numerical conflicts only when passages share a metric
    and overlapping scope. Different years or different named entities are
    labelled as scope differences rather than direct contradictions.
    """
    rows=[]
    for i,a in enumerate(evidence or []):
        for j in range(i+1,len(evidence or [])):
            b=evidence[j]
            ta=a.get("text",""); tb=b.get("text","")
            ma=_metric(ta); mb=_metric(tb)
            if not ma or ma!=mb: continue
            na=re.findall(r"\b\d+(?:\.\d+)?%?\b",ta)
            nb=re.findall(r"\b\d+(?:\.\d+)?%?\b",tb)
            if not na or not nb: continue
            ya,yb=_year(ta),_year(tb)
            ea,eb=_tokens(ta),_tokens(tb)
            shared=len(ea&eb)/max(1,len(ea|eb))
            if ya and yb and ya!=yb:
                label="DIFFERENT TIME PERIODS — not automatically contradictory"
            elif shared < 0.18:
                label="POSSIBLY DIFFERENT ENTITY / DATASET / SCOPE"
            elif set(na)!=set(nb):
                label="POTENTIAL NUMERICAL CONFLICT — manual scope check required"
            else:
                label="NO NUMERICAL CONFLICT DETECTED"
            rows.append({
                "source_a":a.get("title","Unknown"),"page_a":a.get("page_number",a.get("page","?")),
                "source_b":b.get("title","Unknown"),"page_b":b.get("page_number",b.get("page","?")),
                "metric":ma,"values_a":na[:8],"values_b":nb[:8],
                "year_a":ya,"year_b":yb,"classification":label
            })
    return rows

def audit_evidence(answer,evidence):
    return {
        "verification":verify_claims(answer,evidence),
        "contradictions":detect_contradictions(evidence)
    }
