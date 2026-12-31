import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "evals/results/citation_evaluation_v1/citation_review_queue_v1.json"

OUTPUT_PATH = (
    ROOT / "evals/results/citation_evaluation_v1/citation_review_queue_v1.json"
)


SOURCE_PATTERN = re.compile(r"\[?\bSource\s+(\d+)\]?", re.IGNORECASE)
CHUNK_PATTERN = re.compile(r"\bChunks?\s+(\d+(?:\s*,\s*\d+)*)", re.IGNORECASE)


def extract_segments(answer):
    """Extract candidate policy claims, excluding framing and source-list entries."""
    segments = []

    framing_patterns = [
        r"^the following table\b",
        r"^the table below\b",
        r"^here is a summary\b",
        r"^the required approvals are as follows\b",
        r"^the following approval is required\b",
        r"^according to .+ the following approval is required\b",
        r"^the treatment requirements are as follows\b",
        r"^treatment of such applications is subject to the following requirements\b",
        r"^the following requirements apply\b",
        r"^the following approval requirements apply\b",
        r"^for a personal-loan applicant with a dti of .+ the following exception category and approval requirements apply\b",
        r"^for a personal-loan applicant with a dti of .+ the following exception requirements apply\b",
        r"^the personal-loan foir thresholds are as follows\b",
        r"^regarding the consideration of foir alongside dti\b",
        r"^the consideration of foir alongside dti\b",
        r"^the conditions for using the 50% threshold are as follows\b",
        r"^to utilize the former 50% standard\b",
        r"^to qualify for the 50% threshold\b",
        r"^the personal-loan fixed obligation income ratio \(foir\) thresholds are as follows\b",
        r"^according to the provided policies\b",
        r"^to qualify for the historical transition, an application must meet specific submission and approval criteria\b",
        r"^the standard approval limits for personal loans for ca1 and ca2 are as follows\b",
        r"^additionally, please note the following\b",
        r"^the requirements for exception approval are as follows\b",
        r"^to approve a credit exception, the following requirements must be met\b",
    ]

    structural_labels = {
        "general requirements",
        "required approvals",
        "approval requirements",
        "treatment requirements",
        "documentation requirements",
        "consideration alongside dti",
        "conditions for using the 50% dti threshold",
        "summary of dti standards",
        "summary of dti thresholds",
        "important notes",
        "important considerations",
    }

    header_cells = {
        "dti",
        "dti level",
        "dti range",
        "exception class",
        "exception band",
        "exception category",
        "minimum approval required",
        "required approval",
        "approval authority",
        "parameter",
        "metric",
        "source",
        "foir level",
        "foir threshold",
        "treatment",
        "policy status",
        "period",
        "personal-loan dti standard",
        "personal-loan dti rule",
        "dti limit",
        "condition",
        "requirement",
        "period / condition",
        "dti standard",
        "authority level",
        "standard personal loan limit",
        "policy source",
    }

    for line in answer.splitlines():
        line = line.strip()

        if not line:
            continue

        if re.match(r"^\*{0,2}(sources?|references?)\s*:", line, re.IGNORECASE):
            continue

        # Preserve the original line for output, but normalize its prefix for checks.
        normalized = re.sub(r"^\s*#+\s*", "", line)
        normalized = re.sub(r"^\s*[-*+]\s+", "", normalized)
        normalized = re.sub(r"^\s*\d+[.)]\s+", "", normalized)

        # Remove Markdown emphasis markers throughout the line.
        normalized = re.sub(r"[*_`]+", "", normalized)

        normalized = normalized.strip().rstrip(":").strip().lower()

        if normalized in structural_labels:
            continue

        if any(
            re.search(pattern, normalized, re.IGNORECASE)
            for pattern in framing_patterns
        ):
            continue

        if line.startswith("|"):
            cells = [
                cell.strip().strip("*_` ").lower()
                for cell in line.strip("|").split("|")
            ]

            if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells):
                continue

            if len(cells) >= 2 and sum(cell in header_cells for cell in cells) >= 2:
                continue

            segments.append({"text": line, "segment_type": "table_row"})
            continue

        # Remove Markdown bullet/number prefixes before sentence splitting.
        content = re.sub(r"^\s*[-*+]\s+", "", line)
        content = re.sub(r"^\s*\d+[.)]\s+", "", content)

        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z*])", content)

        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                segments.append(
                    {
                        "text": sentence,
                        "segment_type": "prose",
                    }
                )

    return segments


def map_source_numbers(text, sources):
    """Map [Source N] references to retrieved source records."""
    mapped = []

    for match in SOURCE_PATTERN.finditer(text):
        number = int(match.group(1))

        if 1 <= number <= len(sources):
            mapped.append(
                {
                    "source_number": number,
                    "source": sources[number - 1],
                    "reference_validity": "valid",
                }
            )
        else:
            mapped.append(
                {
                    "source_number": number,
                    "source": None,
                    "reference_validity": "invalid",
                }
            )

    return mapped


def map_chunk_references(text, sources):
    matches = []

    for match in CHUNK_PATTERN.finditer(text):
        chunk_ids = [int(value.strip()) for value in match.group(1).split(",")]

        for chunk_id in chunk_ids:
            matching_sources = [
                {"source_number": index, "source": source}
                for index, source in enumerate(sources, start=1)
                if str(source.get("chunk_id")) == str(chunk_id)
            ]

            matches.append(
                {
                    "chunk_id": chunk_id,
                    "matches": matching_sources,
                    "reference_validity": (
                        "valid"
                        if len(matching_sources) == 1
                        else "ambiguous"
                        if len(matching_sources) > 1
                        else "invalid"
                    ),
                }
            )

    return matches


def main():
    records = json.loads(INPUT_PATH.read_text(encoding="utf-8"))

    for record in records:
        segments = extract_segments(record["answer"])
        claims = []

        # Extract consolidated source lists, including multiline legacy references.
        lines = record["answer"].splitlines()
        source_list_lines = []
        inside_source_list = False

        for line in lines:
            stripped = line.strip()

            if re.match(
                r"^\*{0,2}(sources?|references?)\s*:",
                stripped,
                re.IGNORECASE,
            ):
                inside_source_list = True
                source_list_lines.append(stripped)
                continue

            if inside_source_list:
                # Stop at a new heading or a new substantive paragraph.
                if not stripped:
                    continue

                if stripped.startswith("#"):
                    inside_source_list = False
                    continue

                if stripped.startswith(("-", "*")) or re.search(
                    r"\bChunks?\s+\d+",
                    stripped,
                    re.IGNORECASE,
                ):
                    source_list_lines.append(stripped)
                    continue

                inside_source_list = False

        end_of_answer_sources = []

        for line in source_list_lines:
            end_of_answer_sources.extend(map_chunk_references(line, record["sources"]))
            end_of_answer_sources.extend(map_source_numbers(line, record["sources"]))

        record["end_of_answer_citations"] = end_of_answer_sources

        for index, segment in enumerate(segments, start=1):
            text = segment["text"]

            source_refs = map_source_numbers(text, record["sources"])

            chunk_refs = map_chunk_references(text, record["sources"])

            claims.append(
                {
                    "claim_id": (f"{record['question_id']}-C{index}"),
                    "claim_text": text,
                    "segment_type": segment["segment_type"],
                    "citation_present": bool(source_refs or chunk_refs),
                    "citation_placement": (
                        "inline" if source_refs or chunk_refs else "none"
                    ),
                    "cited_sources": source_refs,
                    "legacy_chunk_references": chunk_refs,
                    # Human adjudication fields: intentionally blank.
                    "citation_support": None,
                    "claim_accuracy": None,
                    "reviewer_reason": None,
                }
            )

        record["claims"] = claims

    OUTPUT_PATH.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    total_claims = sum(len(record["claims"]) for record in records)

    print("Review records:", len(records))
    print("Candidate claims:", total_claims)
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
