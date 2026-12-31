import json
from collections import Counter
from pathlib import Path

INPUT = Path("evals/results/citation_evaluation_v1/citation_review_normalized_v1.json")

with INPUT.open("r", encoding="utf-8") as f:
    records = json.load(f)

print("=" * 80)
print("CITATION NORMALIZATION AUDIT")
print("=" * 80)
print(f"Total answer records: {len(records)}")

overall_claims = 0

for version in ("paired_rag_v1", "paired_rag_v2"):
    version_records = [r for r in records if r["version"] == version]

    total_claims = 0
    cited_claims = 0
    uncited_claims = 0

    placement_counts = Counter()
    format_counts = Counter()
    validity_counts = Counter()
    mapping_counts = Counter()

    unmapped_examples = []
    ambiguous_examples = []

    for record in version_records:
        for claim in record.get("claims", []):
            total_claims += 1

            if claim.get("citation_present"):
                cited_claims += 1
            else:
                uncited_claims += 1

            placement_counts[claim.get("citation_placement", "unknown")] += 1

            normalized = claim.get("normalized_citations") or {}

            for ref in normalized.get("references", []):
                fmt = ref.get("format", "unknown")
                validity = ref.get("reference_validity", "unknown")
                mapping = ref.get("mapping_status", "unknown")
                matched = ref.get("matched_sources", [])

                format_counts[fmt] += 1
                validity_counts[validity] += 1
                mapping_counts[mapping] += 1

                if validity in ("invalid", "unresolved"):
                    if len(unmapped_examples) < 10:
                        unmapped_examples.append(
                            {
                                "review_id": record["review_id"],
                                "question_id": record["question_id"],
                                "claim_id": claim["claim_id"],
                                "reference": ref.get("reference"),
                                "reference_validity": validity,
                                "mapping_status": mapping,
                                "matched_sources": matched,
                            }
                        )

                if mapping == "ambiguous":
                    if len(ambiguous_examples) < 10:
                        ambiguous_examples.append(
                            {
                                "review_id": record["review_id"],
                                "question_id": record["question_id"],
                                "claim_id": claim["claim_id"],
                                "reference": ref.get("reference"),
                                "reference_validity": validity,
                                "mapping_status": mapping,
                                "matched_sources": matched,
                            }
                        )

    overall_claims += total_claims

    print("\n" + "=" * 80)
    print(version)
    print("=" * 80)

    print(f"Answer records: {len(version_records)}")
    print(f"Total claims: {total_claims}")
    print(f"Claims with citations: {cited_claims}")
    print(f"Claims without citations: {uncited_claims}")

    print("\nCitation placement:")
    for key, value in sorted(placement_counts.items()):
        print(f"  {key}: {value}")

    print("\nCitation formats:")
    for key, value in sorted(format_counts.items()):
        print(f"  {key}: {value}")

    print("\nReference validity:")
    for key, value in sorted(validity_counts.items()):
        print(f"  {key}: {value}")

    print("\nMapping status:")
    for key, value in sorted(mapping_counts.items()):
        print(f"  {key}: {value}")

    print("\nUnmapped / invalid examples:")
    print(json.dumps(unmapped_examples, indent=2, ensure_ascii=False))

    print("\nAmbiguous mapping examples:")
    print(json.dumps(ambiguous_examples, indent=2, ensure_ascii=False))

print("\n" + "=" * 80)
print("FINAL CHECKS")
print("=" * 80)

print(f"Total claims across both versions: {overall_claims}")
print("Expected claims: 423")
print("Claim count matches:", overall_claims == 423)
print("Audit completed. No files were modified.")
