#!/usr/bin/env python3
"""Submission acceptance checks that require only the Python standard library."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REQUIRED_CODE = [
    "main.py", "master_agent.py", "retrieval_tool.py", "extraction_tool.py",
    "topic_tool.py", "review_tool.py", "offline_demo.py", "requirements.txt",
    ".env.example", "README.md", "技术报告_文献综述智能体.docx",
    "技术报告_文献综述智能体.pdf",
]
RESULTS = [
    "uav_path_planning_complete.json",
    "medical_imaging_deep_learning_complete.json",
]


def fail(messages):
    for message in messages:
        print(f"FAIL: {message}")
    return 1


def validate_result(path: Path):
    errors = []
    data = json.loads(path.read_text(encoding="utf-8"))
    candidate_count = len(data.get("retrieval", {}).get("papers", []))
    selected = data.get("selected_papers", [])
    topics = data.get("topics", {}).get("topics", [])
    review = data.get("review", {})
    keywords = data.get("retrieval", {}).get("search_keywords", {})
    if candidate_count < 40:
        errors.append(f"{path.name}: candidate papers < 40")
    if len(selected) != 30:
        errors.append(f"{path.name}: selected papers must equal 30")
    if not 3 <= len(topics) <= 6:
        errors.append(f"{path.name}: topic count outside 3-6")
    selected_ids = {paper.get("id") for paper in selected}
    assignments = [
        paper
        for topic in topics
        for paper in topic.get("papers", [])
    ]
    assigned_ids = [paper.get("paper_id") or paper.get("id") for paper in assignments]
    if len(assigned_ids) != len(selected_ids) or set(assigned_ids) != selected_ids:
        errors.append(f"{path.name}: topic assignment is not complete and unique")
    if any(not str(paper.get("reason", "")).strip() for paper in assignments):
        errors.append(f"{path.name}: topic assignment reason missing")
    if not keywords.get("concepts_zh") or not keywords.get("concepts_en"):
        errors.append(f"{path.name}: bilingual keyword concepts missing")
    relation_count = sum(len(topic.get("paper_relations", [])) for topic in topics)
    if relation_count == 0:
        errors.append(f"{path.name}: no paper relationships")
    if len(review.get("review_text", "")) < 1500:
        errors.append(f"{path.name}: review text too short")
    if len(review.get("references", [])) != len(selected):
        errors.append(f"{path.name}: reference count mismatch")
    missing_citations = [
        reference.get("id")
        for reference in review.get("references", [])
        if f"[{reference.get('id')}]" not in review.get("review_text", "")
    ]
    if missing_citations:
        errors.append(f"{path.name}: {len(missing_citations)} selected papers are not cited in review text")
    low_quality = [
        paper.get("id")
        for paper in selected
        if paper.get("_original", {}).get("relevance", {}).get("score", 0) < 0.75
    ]
    if low_quality:
        errors.append(f"{path.name}: selected paper relevance score below 0.75")
    return errors


def main():
    errors = []
    for name in REQUIRED_CODE:
        if not (ROOT / name).is_file():
            errors.append(f"missing {name}")

    for name in RESULTS:
        path = ROOT / "results" / name
        if not path.is_file():
            errors.append(f"missing results/{name}")
        else:
            errors.extend(validate_result(path))

    medical_path = ROOT / "results" / "medical_imaging_deep_learning_complete.json"
    if medical_path.is_file():
        medical = json.loads(medical_path.read_text(encoding="utf-8"))
        history = medical.get("supplementary_history", [])
        if medical.get("supplementary_rounds", 0) < 1 or not history:
            errors.append("medical result does not record a completed supplementary loop")
        elif not history[0].get("keywords") or not history[0].get("included_paper_ids"):
            errors.append("medical supplementary history lacks keywords or included paper IDs")

    master = (ROOT / "master_agent.py").read_text(encoding="utf-8")
    retrieval = (ROOT / "retrieval_tool.py").read_text(encoding="utf-8")
    extraction = (ROOT / "extraction_tool.py").read_text(encoding="utf-8")
    if "paper_relation_analysis(topic_name, topic_papers)" not in master:
        errors.append("live pipeline does not call paper_relation_analysis")
    if "additional_queries=supplementary_keywords" not in master or "supplement_only=True" not in master:
        errors.append("live pipeline does not use reflection keywords for supplementary retrieval")
    if "additional_queries" not in retrieval or "supplement_only" not in retrieval:
        errors.append("retrieval tool lacks supplementary-query interface")
    if "MIN_PAPERS = 40" not in retrieval or "TARGET_PAPERS = 50" not in retrieval:
        errors.append("live retrieval does not preserve candidate quality margin for 30 selected papers")
    if '"target_count": 30' not in extraction or 'default=30' not in extraction:
        errors.append("live extraction target is not 30 papers")
    if 'len(analysis_results) < 30' not in master:
        errors.append("master agent does not enforce 30 selected papers")

    secret_pattern = re.compile(r"sk-[A-Za-z0-9_-]{16,}")
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in {"results", "demo_data"} for part in path.parts):
            continue
        if path.suffix not in {".py", ".md", ".txt", ".example"} and path.name != ".env.example":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if secret_pattern.search(text):
            errors.append(f"possible API key in {path.relative_to(ROOT)}")

    if errors:
        return fail(errors)
    print("PASS: source, two complete runs, hard constraints, closed loop, references, and secret scan")
    return 0


if __name__ == "__main__":
    sys.exit(main())
