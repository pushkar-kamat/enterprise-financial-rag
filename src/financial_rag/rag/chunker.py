
import re
from collections import Counter, defaultdict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Keep the exact splitter configuration from 02_text_splitting(6).ipynb
TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        "",
    ],
)


def record_to_document(record: dict) -> Document:
    """
    Convert one normalized record into a LangChain Document.
    """

    metadata = {
        "document": record.get("document"),
        "file_type": record.get("file_type"),
        "page": record.get("page"),
        "sheet": record.get("sheet"),
        "row_start": record.get("row_start"),
        "row_end": record.get("row_end"),
        "content_type": record.get("content_type"),
        "section": record.get("section"),
        "image_path": record.get("image_path"),
        "source_path": record.get("source_path"),
        "table_id": record.get("table_id"),
    }

    return Document(
        page_content=record["text"],
        metadata=metadata,
    )


def group_text_records(records: list[dict]) -> list[dict]:
    """
    Group text records belonging to the same document/section/page context.

    Structured records such as tables and rows remain intact.
    """

    grouped = defaultdict(list)
    structured_records = []

    for record in records:
        content_type = record.get("content_type")

        # Images are handled separately later.
        if content_type == "image":
            continue

        # Keep structured records intact.
        if content_type in {"table", "structured_row"}:
            structured_records.append(record)
            continue

        key = (
            record.get("document"),
            record.get("page"),
            record.get("section"),
        )

        grouped[key].append(record)

    grouped_records = []

    for key, group in grouped.items():
        group = sorted(
            group,
            key=lambda r: (
                r.get("page") or 0,
            ),
        )

        text = "\n\n".join(
            record["text"].strip()
            for record in group
            if record.get("text")
        )

        if not text:
            continue

        first = group[0]

        grouped_records.append(
            {
                "text": text,
                "document": first.get("document"),
                "file_type": first.get("file_type"),
                "page": first.get("page"),
                "sheet": first.get("sheet"),
                "row_start": first.get("row_start"),
                "row_end": first.get("row_end"),
                "content_type": "text",
                "section": first.get("section"),
                "image_path": first.get("image_path"),
                "source_path": first.get("source_path"),
                "table_id": first.get("table_id"),
            }
        )

    return grouped_records + structured_records


def split_table_document(document: Document) -> list[Document]:
    """
    Split tables into semantically related row groups.

    Rows sharing the same first-column label and value are grouped.
    Tables without repeated keys remain unchanged.
    """

    text = document.page_content

    row_matches = list(
        re.finditer(r"(?m)^Row \d+:\s*", text)
    )

    if len(row_matches) < 2:
        return [document]

    prefix = text[:row_matches[0].start()].strip()

    rows = []

    for index, match in enumerate(row_matches):
        end = (
            row_matches[index + 1].start()
            if index + 1 < len(row_matches)
            else len(text)
        )

        rows.append(text[match.start():end].strip())

    def get_row_key(row: str):
        match = re.match(
            r"Row \d+:\s*([^:|]+):\s*([^|]+)",
            row,
        )

        if not match:
            return None

        return (
            match.group(1).strip().lower(),
            match.group(2).strip().lower(),
        )

    keys = [get_row_key(row) for row in rows]

    key_counts = Counter(
        key for key in keys if key is not None
    )

    # Leave tables without repeated keys unchanged.
    if not any(count > 1 for count in key_counts.values()):
        return [document]

    # Group consecutive rows sharing the same key.
    groups = []

    for row, key in zip(rows, keys):
        if (
            groups
            and groups[-1]["key"] == key
            and key is not None
        ):
            groups[-1]["rows"].append(row)
        else:
            groups.append(
                {
                    "key": key,
                    "rows": [row],
                }
            )

    # Merge consecutive singleton groups.
    merged_groups = []
    pending_singletons = []

    for group in groups:
        if len(group["rows"]) == 1:
            pending_singletons.extend(group["rows"])
            continue

        if pending_singletons:
            merged_groups.append(
                {"rows": pending_singletons}
            )
            pending_singletons = []

        merged_groups.append(
            {"rows": list(group["rows"])}
        )

    # Flush remaining singleton rows.
    if pending_singletons:
        merged_groups.append(
            {"rows": pending_singletons}
        )


    # Generate final table chunks.
    chunks = []

    for index, group in enumerate(merged_groups, start=1):
        chunk_text = (
            f"{prefix}\n\n"
            + "\n".join(group["rows"])
        )

        metadata = dict(document.metadata)
        metadata["table_group"] = index

        chunks.append(
            Document(
                page_content=chunk_text,
                metadata=metadata,
            )
        )

    return chunks

def split_grouped_document(records: list[dict]) -> list[Document]:
    """
    Convert normalized records into final RAG chunks.
    """

    documents = []

    for record in records:
        content_type = record.get("content_type")

        # Apply table-aware chunking.
        if content_type == "table":
            document = record_to_document(record)
            documents.extend(
                split_table_document(document)
            )
            continue

        # Keep structured rows intact.
        if content_type == "structured_row":
            document = record_to_document(record)
            documents.append(document)
            continue

        # Apply the existing recursive text splitter.
        document = record_to_document(record)

        chunks = TEXT_SPLITTER.split_documents([document])
        documents.extend(chunks)

    # Add deterministic chunk IDs and character counts.
    final_chunks = []

    for index, chunk in enumerate(documents):
        chunk.metadata["chunk_id"] = index
        chunk.metadata["char_count"] = len(chunk.page_content)

        final_chunks.append(chunk)

    return final_chunks


def chunk_records(records: list[dict]) -> list[Document]:
    """
    Complete normalized-record → RAG-chunk pipeline.
    """

    grouped_records = group_text_records(records)

    chunks = split_grouped_document(grouped_records)

    return chunks
