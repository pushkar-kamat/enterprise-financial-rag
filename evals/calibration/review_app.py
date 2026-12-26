import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]

SAMPLE_PATH = (
    ROOT / "evals/datasets/judge_calibration_review_v1.json"
)

OUTPUT_PATH = (
    ROOT / "evals/results/judge_calibration_human_v1.json"
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(".tmp")

    temp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temp_path.replace(path)


def load_annotations():
    if OUTPUT_PATH.exists():
        return load_json(OUTPUT_PATH)

    return {}


def main():
    st.set_page_config(
        page_title="Northstar | Judge Calibration",
        layout="wide",
    )

    samples = load_json(SAMPLE_PATH)
    annotations = load_annotations()

    total = len(samples)
    reviewed = sum(
        sample["review_id"] in annotations
        for sample in samples
    )

    st.title("Evidence Judge Calibration")

    st.progress(reviewed / total)
    st.caption(f"Reviewed: {reviewed}/{total}")

    st.sidebar.header("Review Navigation")

    sample_ids = [
        sample["review_id"]
        for sample in samples
    ]

    pending = [
        review_id
        for review_id in sample_ids
        if review_id not in annotations
    ]

    if "current_index" not in st.session_state:
        st.session_state.current_index = (
            sample_ids.index(pending[0])
            if pending else 0
        )

    index = st.session_state.current_index
    sample = samples[index]

    review_id = sample["review_id"]
    existing = annotations.get(review_id, {})

    st.sidebar.metric("Reviewed", reviewed)
    st.sidebar.metric("Remaining", total - reviewed)

    selected = st.sidebar.selectbox(
        "Jump to sample",
        sample_ids,
        index=index,
    )

    if selected != review_id:
        st.session_state.current_index = sample_ids.index(
            selected
        )
        st.rerun()

    st.subheader(f"{review_id} | Sample {index + 1}/{total}")

    st.caption(f"Question ID: {sample['question_id']}")

    st.markdown("### Question")
    st.write(sample["question"])

    st.divider()

    st.markdown("### Retrieved evidence")

    st.write(f"**Document:** {sample['document']}")
    st.write(f"**Section:** {sample['section']}")
    st.write(f"**Chunk ID:** {sample['chunk_id']}")

    st.info(sample["text"])

    st.divider()

    st.markdown("### Human judgment")

    st.markdown(
        """
        - **0 — Irrelevant:** No useful evidence.
        - **1 — Supporting:** Relevant context, but not direct.
        - **2 — Direct:** Explicit evidence for the answer.
        """
    )

    grades = [0, 1, 2]

    previous_grade = existing.get("human_grade")

    grade = st.radio(
        "Select relevance grade",
        grades,
        index=(
            grades.index(previous_grade)
            if previous_grade in grades
            else None
        ),
        format_func=lambda x: {
            0: "0 — Irrelevant",
            1: "1 — Supporting",
            2: "2 — Direct",
        }[x],
        key=f"grade_{review_id}",
    )

    reason = st.text_area(
        "Reasoning (optional)",
        value=existing.get("human_reason", ""),
        key=f"reason_{review_id}",
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button(
            "Previous",
            disabled=index == 0,
        ):
            st.session_state.current_index -= 1
            st.rerun()

    with col2:
        if st.button(
            "Save & Next",
            type="primary",
            disabled=grade is None,
        ):
            annotations[review_id] = {
                "review_id": review_id,
                "question_id": sample["question_id"],
                "document": sample["document"],
                "section": sample["section"],
                "chunk_id": sample["chunk_id"],
                "human_grade": grade,
                "human_reason": reason,
            }

            save_json(OUTPUT_PATH, annotations)

            if index < total - 1:
                st.session_state.current_index += 1

            st.rerun()

    with col3:
        if st.button(
            "Next",
            disabled=index == total - 1,
        ):
            st.session_state.current_index += 1
            st.rerun()

    if existing:
        st.success("This sample has a saved judgment.")


if __name__ == "__main__":
    main()