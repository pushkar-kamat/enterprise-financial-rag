import json
import re
from pathlib import Path

INPUT = Path(
    "evals/results/citation_evaluation_v1/citation_review_queue_v1_frozen.json"
)

OUTPUT = Path("evals/results/citation_evaluation_v1/citation_review_normalized_v1.json")

SOURCE_PATTERN = re.compile(
    r"\bSource\s+(\d+)\b",
    re.IGNORECASE,
)

DOC_PATTERN = re.compile(
    r"([A-Za-z0-9_.-]+\.docx)"
    r"\s*\*?\s*,?\s*"
    r"(Section\s+\d+|Appendix\s+[A-Z])\b",
    re.IGNORECASE,
)


def normalize_section(section):
    section = section.strip().lower()

    # Convert "Section 20" and "20. Governance..."
    # into the same comparable identifier.
    match = re.match(
        r"^(?:section\s+)?(\d+)\b",
        section,
    )

    if match:
        return f"section {match.group(1)}"

    match = re.match(
        r"^appendix\s+([a-z])\b",
        section,
    )

    if match:
        return f"appendix {match.group(1)}"

    return section


def normalize_citations(claim, sources):
    text = claim["claim_text"]
    references = []

    # Modern source-index citations.
    for match in SOURCE_PATTERN.finditer(text):
        number = int(match.group(1))

        if 1 <= number <= len(sources):
            reference_validity = "valid"
            mapping_status = "unique"
            matched_sources = [number]
        else:
            reference_validity = "invalid"
            mapping_status = "unmapped"
            matched_sources = []

        references.append(
            {
                "format": "source_index",
                "reference": match.group(0),
                "reference_validity": reference_validity,
                "mapping_status": mapping_status,
                "matched_sources": matched_sources,
            }
        )

    # Legacy document + section citations.
    for match in DOC_PATTERN.finditer(text):
        document = match.group(1).lower()
        section = match.group(2).lower()

        matches = [
            i
            for i, source in enumerate(sources, 1)
            if source["document"].lower() == document
            and normalize_section(source["section"]) == normalize_section(section)
        ]

        if matches:
            validity = "valid"
            mapping_status = "unique" if len(matches) == 1 else "ambiguous"
        else:
            validity = "unresolved"
            mapping_status = "unmapped"

        references.append(
            {
                "format": "document_section",
                "reference": match.group(0),
                "reference_validity": validity,
                "mapping_status": mapping_status,
                "matched_sources": matches,
            }
        )

    return {
        "citation_present": bool(references),
        "references": references,
        "citation_support": None,
        "claim_accuracy": None,
        "reviewer_reason": None,
    }


def main():
    with INPUT.open() as f:
        records = json.load(f)

    for record in records:
        for claim in record["claims"]:
            claim["normalized_citations"] = normalize_citations(
                claim,
                record["sources"],
            )

    with OUTPUT.open("w") as f:
        json.dump(
            records,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("Review records:", len(records))
    print("Candidate claims:", sum(len(r["claims"]) for r in records))
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
