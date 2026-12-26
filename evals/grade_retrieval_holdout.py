import json
import os
import random
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise RuntimeError("GOOGLE_API_KEY missing from .env")

MODEL_NAME = "gemini-3.5-flash-lite"

QUEUE_PATH = ROOT / "evals/datasets/retrieval_holdout_grading_queue_v1.json"
CHECKPOINT_PATH = ROOT / "evals/results/retrieval_holdout_grading_checkpoint_v1.json"
REPORT_PATH = ROOT / "evals/results/retrieval_holdout_grading_report_v1.json"

BATCH_SIZE = 4
MAX_ATTEMPTS = 5
BASE_BACKOFF = 5
MAX_BACKOFF = 120
COOLDOWN = 6

VALID_GRADES = {0, 1, 2}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp.replace(path)


def create_judge():
    return genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=1,
            )
        ),
    )


def parse_response(response):
    text = str(response).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    data = json.loads(text)

    if not isinstance(data, dict):
        raise ValueError("Response must be a JSON object")

    if set(data.keys()) != {"grade", "reason"}:
        raise ValueError("Expected exactly grade and reason")

    grade = data["grade"]
    reason = data["reason"]

    if isinstance(grade, bool) or grade not in VALID_GRADES:
        raise ValueError(f"Invalid grade: {grade!r}")

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Reason must be a non-empty string")

    return {
        "grade": grade,
        "reason": reason.strip(),
    }


def build_prompt(question, candidate):
    return f"""
You are evaluating evidence retrieval for a financial institution's
internal credit-policy question-answering system.

Your task is to judge whether ONE retrieved policy chunk is relevant
to answering the question.

QUESTION:
{question}

DOCUMENT:
{candidate["document"]}

SECTION:
{candidate["section"]}

CHUNK:
{candidate["text"]}

Assign exactly one relevance grade:

2 = Direct evidence. The chunk explicitly establishes a policy rule,
threshold, approval requirement, condition, definition, or other fact
that directly answers an important part of the question.

1 = Supporting evidence. The chunk is materially useful context,
answers only a minor part, or supports interpretation without directly
establishing the main answer.

0 = Not relevant. The chunk does not materially help answer the question.

IMPORTANT RULES:
- Judge the actual text, not its rank or similarity score.
- Do not assume content absent from the chunk.
- A related topic alone is not sufficient for grade 1.
- A chunk can receive grade 2 even if it does not answer every part
  of a multi-part question, provided it directly answers an important part.
- Do not reward document names or section titles without supporting text.
- Do not treat a missing section label as evidence of irrelevance.
- Be conservative when evidence is ambiguous.
- Give a concise reason grounded in the actual chunk.

Return ONLY valid JSON, with no markdown fences:
{{"grade": 0, "reason": "Short evidence-based explanation."}}
""".strip()


def grade_candidate(judge, question, candidate):
    prompt = build_prompt(question, candidate)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = judge.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                ),
            )

            if not response.text:
                raise ValueError("Gemini returned an empty response")

            result = parse_response(response.text)

            return {
                "status": "success",
                "relevance_grade": result["grade"],
                "reason": result["reason"],
                "judge_model": MODEL_NAME,
                "attempts": attempt,
                "review_status": "pending_human_review",
            }

        except Exception as error:
            message = str(error).lower()

            # Stop immediately when the daily API quota is exhausted.
            daily_quota_exceeded = (
                "generate_content_free_tier_requests" in message
                or "requests per day limit exceeded" in message
            )

            if daily_quota_exceeded:
                return {
                    "status": "quota_exhausted",
                    "error": str(error),
                    "attempts": attempt,
                    "review_status": "not_graded",
                }

            transient = any(
                token in message
                for token in (
                    "429",
                    "rate limit",
                    "resource_exhausted",
                    "quota exceeded",
                    "500",
                    "502",
                    "503",
                    "504",
                    "timeout",
                    "timed out",
                    "connection error",
                    "temporarily unavailable",
                    "internal server error",
                )
            )

            if not transient or attempt == MAX_ATTEMPTS:
                return {
                    "status": "error",
                    "error": str(error),
                    "attempts": attempt,
                    "review_status": "not_graded",
                }

            delay = min(
                BASE_BACKOFF * (2 ** (attempt - 1)),
                MAX_BACKOFF,
            ) + random.uniform(0, 2)

            error_text = str(error)
            retry_match = re.search(
                r"retry in ([0-9.]+)s|retryDelay['\"]?\s*:\s*['\"]([0-9.]+)s",
                error_text,
                flags=re.IGNORECASE,
            )

            if retry_match:
                provider_delay = next(
                    (float(value) for value in retry_match.groups() if value),
                    0,
                )
                delay = max(delay, provider_delay + 2)

            print(f"  Retry in {delay:.1f}s: {error}")
            time.sleep(delay)

    raise RuntimeError("Unexpected retry loop exit")


def candidate_key(candidate):
    return (
        candidate["document"],
        candidate["section"],
        str(candidate["chunk_id"]),
    )


def main():
    queue = load_json(QUEUE_PATH)
    questions = queue["questions"]

    if len(questions) != 24:
        raise ValueError(f"Expected 24 questions, found {len(questions)}")

    checkpoint = load_json(CHECKPOINT_PATH) if CHECKPOINT_PATH.exists() else {
        "metadata": {
            "version": "1.0",
            "model": MODEL_NAME,
            "grading_type": "LLM-assisted provisional relevance grading",
            "human_review_required": True,
            "batch_size": BATCH_SIZE,
        },
        "questions": {},
    }

    saved_questions = checkpoint["questions"]

    # Validate checkpoint against the immutable input queue.
    for question in questions:
        qid = question["id"]
        saved = saved_questions.get(qid, {})

        queue_keys = {
            candidate_key(candidate)
            for candidate in question["chunks"]
        }

        for key in saved:
            identity = tuple(key.split("|||"))

            if identity not in queue_keys:
                raise ValueError(
                    f"Checkpoint contains unknown candidate: {qid}/{key}"
                )

    judge = create_judge()

    total = sum(len(question["chunks"]) for question in questions)
    completed = 0
    errors = 0
    quota_exhausted = False

    print("=" * 65)
    print("HOLDOUT EVIDENCE GRADING")
    print("=" * 65)
    print(f"Questions: {len(questions)}")
    print(f"Candidates: {total}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Judge: {MODEL_NAME}")
    print("All AI grades require human review.")
    print("=" * 65)

    for batch_start in range(0, len(questions), BATCH_SIZE):
        batch = questions[batch_start:batch_start + BATCH_SIZE]

        print(
            f"\nBATCH {batch_start // BATCH_SIZE + 1}/6 "
            f"({batch[0]['id']} to {batch[-1]['id']})"
        )

        for question in batch:
            qid = question["id"]
            saved_questions.setdefault(qid, {})

            for index, candidate in enumerate(question["chunks"], start=1):
                identity = "|||".join(
                    str(value) for value in candidate_key(candidate)
                )

                existing = saved_questions[qid].get(identity)

                if existing and existing.get("status") == "success":
                    completed += 1
                    continue

                print(
                    f"{qid} | candidate {index}/50 | "
                    f"dense rank {candidate['dense_rank']}"
                )

                result = grade_candidate(
                    judge,
                    question["question"],
                    candidate,
                )

                saved_questions[qid][identity] = result

                # Save progress after every candidate.
                save_json_atomic(CHECKPOINT_PATH, checkpoint)

                if result["status"] == "quota_exhausted":
                    quota_exhausted = True
                    print("\nDAILY API QUOTA EXHAUSTED.")
                    print("Progress safely checkpointed.")
                    print("Stopping grading without losing previous judgments.")
                    break

                if result["status"] == "success":
                    completed += 1
                    print(
                        f"  Grade: {result['relevance_grade']} | "
                        f"{result['reason']}"
                    )
                else:
                    errors += 1
                    print(f"  ERROR: {result['error']}")

                time.sleep(COOLDOWN)

            if quota_exhausted:
                break

            print(
                f"Batch progress. Successful judgments: {completed}/{total}"
            )

        if quota_exhausted:
            print("\nGRADING PAUSED — DAILY QUOTA EXHAUSTED")
            print(f"Successful judgments: {completed}/{total}")
            print(f"Checkpoint preserved: {CHECKPOINT_PATH}")
            return

    # Build a separate report without modifying the original queue.
    report_questions = []

    for question in questions:
        qid = question["id"]
        graded_chunks = []

        for candidate in question["chunks"]:
            identity = "|||".join(
                str(value) for value in candidate_key(candidate)
            )

            judgment = saved_questions[qid].get(identity, {})

            graded_chunks.append({
                **candidate,
                "relevance_grade": (
                    judgment.get("relevance_grade")
                    if judgment.get("status") == "success"
                    else None
                ),
                "reason": judgment.get("reason", ""),
                "grading_status": judgment.get("status", "not_graded"),
                "review_status": judgment.get(
                    "review_status",
                    "not_graded",
                ),
                "judge_model": judgment.get("judge_model"),
            })

        report_questions.append({
            "id": qid,
            "question": question["question"],
            "chunks": graded_chunks,
        })

    successful = sum(
        chunk["grading_status"] == "success"
        for question in report_questions
        for chunk in question["chunks"]
    )

    failed = total - successful

    report = {
        "metadata": {
            "version": "1.0",
            "purpose": "LLM-assisted holdout evidence relevance judgments",
            "model": MODEL_NAME,
            "question_count": len(report_questions),
            "candidate_count": total,
            "successful_judgments": successful,
            "failed_judgments": failed,
            "human_review_required": True,
            "grades_are_provisional": True,
        },
        "questions": report_questions,
    }

    save_json_atomic(REPORT_PATH, report)
    save_json_atomic(CHECKPOINT_PATH, checkpoint)

    print("\n" + "=" * 65)
    print("GRADING RUN FINISHED")
    print("=" * 65)
    print(f"Total candidates: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Checkpoint: {CHECKPOINT_PATH.relative_to(ROOT)}")
    print(f"Report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()