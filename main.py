"""FastAPI app for NBME Pattern Retrieval API.

This API is designed to be used as a Custom GPT Action backend.
Version 1 uses a local JSON corpus and simple keyword/concept overlap retrieval
so it works immediately without external services.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    """Request model for NBME pattern analysis."""

    question_text: str = Field(..., description="NBME-style question stem")
    answer_choices: List[str] = Field(
        default_factory=list,
        description="Optional answer choice strings",
    )
    user_explanation: Optional[str] = Field(
        default=None,
        description="Optional user-written rationale",
    )
    top_k: int = Field(default=5, ge=1, le=10)
    include_pivots: bool = Field(default=True)
    include_same_rule_examples: bool = Field(default=True)


class CloseCousin(BaseModel):
    """Represents a close clinical scenario with a different best answer."""

    scenario: str
    different_answer: str
    why: str


class RetrievedPattern(BaseModel):
    """Represents one retrieved corpus item and key comparison fields."""

    source_id: str
    similarity: float
    pattern_summary: str
    same_rule: str
    pivot_details: List[str]
    common_traps: List[str]


class AnalyzeResponse(BaseModel):
    """Response model for NBME pattern analysis output."""

    task_type: str
    primary_concepts: List[str]
    retrieved_patterns: List[RetrievedPattern]
    same_answer_contexts: List[str]
    close_cousins_different_answer: List[CloseCousin]
    draft_decision_rule: str
    confidence: float


app = FastAPI(title="NBME Pattern Retrieval API", version="1.0.0")

# Allow all origins for easy GPT Action and local testing setup.
# For stricter production security, replace "*" with specific origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


CORPUS_PATH = Path(__file__).parent / "sample_corpus.json"


def _load_corpus() -> List[dict]:
    """Load local sample corpus.

    In a future version, this can be replaced by a vector database query layer.
    """
    with CORPUS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def _tokenize(text: str) -> set[str]:
    """Very simple tokenizer for local keyword overlap scoring."""
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    return {tok for tok in cleaned.split() if len(tok) > 2}


def _score_item(query_tokens: set[str], item: dict) -> tuple[float, set[str]]:
    """Compute overlap score between query and corpus item."""
    combined_text = " ".join(
        [
            item.get("title", ""),
            item.get("task_type", ""),
            item.get("pattern_summary", ""),
            item.get("same_rule", ""),
            " ".join(item.get("concepts", [])),
            " ".join(item.get("keywords", [])),
        ]
    )
    item_tokens = _tokenize(combined_text)
    overlap = query_tokens & item_tokens
    if not query_tokens:
        return 0.0, set()

    # Simple recall-like overlap score for mock retrieval.
    score = len(overlap) / max(len(query_tokens), 1)
    return score, overlap


def _build_decision_rule(task_type: str, top_pattern: Optional[dict], concepts: List[str]) -> str:
    """Create a concise draft decision rule from top retrieval signal."""
    if not top_pattern:
        return (
            "Identify stability first, then apply the highest-yield next-best-step "
            "rule for the leading diagnosis."
        )

    pivot_text = "; ".join(top_pattern.get("pivot_details", [])[:2])
    concept_text = ", ".join(concepts[:3]) if concepts else "core diagnosis"
    return (
        f"For {task_type} questions, prioritize {concept_text}. "
        f"Then apply: {top_pattern.get('same_rule', 'stability-first rule')}. "
        f"Key pivots: {pivot_text or 'hemodynamic stability, contraindications, and timing.'}"
    )


@app.get("/health")
def health() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/analyze-nbme-patterns", response_model=AnalyzeResponse, operation_id="analyzeNbmePatterns")
def analyze_nbme_patterns(payload: AnalyzeRequest) -> AnalyzeResponse:
    """Analyze an NBME-style prompt and retrieve comparable pattern snippets.

    Current retrieval flow (v1):
    1) Token overlap against local JSON corpus
    2) Rank by overlap score

    Future retrieval flow (v2+):
    - Replace token overlap with embedding search + vector database retrieval.
    """
    corpus = _load_corpus()

    query_parts = [payload.question_text]
    if payload.answer_choices:
        query_parts.append(" ".join(payload.answer_choices))
    if payload.user_explanation:
        query_parts.append(payload.user_explanation)

    query_tokens = _tokenize(" ".join(query_parts))

    scored = []
    for item in corpus:
        score, overlap = _score_item(query_tokens, item)
        if score > 0:
            scored.append((score, item, overlap))

    if not scored:
        # Fallback: return first N examples so API always returns usable structure.
        for item in corpus[: payload.top_k]:
            scored.append((0.05, item, set()))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_scored = scored[: payload.top_k]

    primary_concepts = []
    seen = set()
    for _, item, overlap in top_scored:
        for concept in item.get("concepts", []):
            if concept not in seen and (concept in overlap or len(primary_concepts) < 5):
                primary_concepts.append(concept)
                seen.add(concept)

    retrieved_patterns: List[RetrievedPattern] = []
    same_answer_contexts: List[str] = []
    close_cousins: List[CloseCousin] = []

    for score, item, _ in top_scored:
        pivots = item.get("pivot_details", []) if payload.include_pivots else []
        retrieved_patterns.append(
            RetrievedPattern(
                source_id=item["source_id"],
                similarity=round(min(score * 1.4, 0.99), 3),
                pattern_summary=item.get("pattern_summary", ""),
                same_rule=item.get("same_rule", ""),
                pivot_details=pivots,
                common_traps=item.get("common_traps", []),
            )
        )

        if payload.include_same_rule_examples:
            same_answer_contexts.extend(item.get("same_answer_contexts", []))

        for cousin in item.get("close_cousins_different_answer", []):
            close_cousins.append(CloseCousin(**cousin))

    task_type = top_scored[0][1].get("task_type", "next_best_step") if top_scored else "next_best_step"
    top_pattern = top_scored[0][1] if top_scored else None
    confidence = round(min(0.35 + sum(s for s, _, _ in top_scored) / max(len(top_scored), 1), 0.95), 3)

    return AnalyzeResponse(
        task_type=task_type,
        primary_concepts=primary_concepts[:6],
        retrieved_patterns=retrieved_patterns,
        same_answer_contexts=same_answer_contexts[:10],
        close_cousins_different_answer=close_cousins[:10],
        draft_decision_rule=_build_decision_rule(task_type, top_pattern, primary_concepts),
        confidence=confidence,
    )
