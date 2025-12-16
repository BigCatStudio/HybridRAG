from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple


@dataclass
class Document:
    doc_id: str
    source_path: str
    metadata: Dict[str, str]


@dataclass
class PreparedDocument:
    doc: Document
    clean_text: str
    page_map: List[Tuple[int, int, int]]  # (page_no, start_char, end_char)
    stats: Dict[str, float]


def load_prepared_documents(json_input: str | Dict[str, Any]) -> List[PreparedDocument]:
    data: Dict[str, Any]
    if isinstance(json_input, str):
        data = json.loads(json_input)
    elif isinstance(json_input, dict):
        data = json_input
    else:
        raise TypeError("json_input must be a JSON string or a dict")

    docs = data.get("documents")
    if not isinstance(docs, list):
        raise ValueError("JSON must contain key 'documents' with a list value")

    out: List[PreparedDocument] = []

    for i, item in enumerate(docs):
        if not isinstance(item, dict):
            raise ValueError(f"documents[{i}] must be an object")

        doc_obj = item.get("doc")
        if not isinstance(doc_obj, dict):
            raise ValueError(f"documents[{i}].doc must be an object")

        doc_id = doc_obj.get("doc_id")
        source_path = doc_obj.get("source_path")
        if not isinstance(doc_id, str) or not isinstance(source_path, str):
            raise ValueError(f"documents[{i}].doc must contain 'doc_id' and 'source_path' as strings")

        metadata_list = doc_obj.get("metadata", [])
        if not isinstance(metadata_list, list):
            raise ValueError(f"documents[{i}].doc.metadata must be a list")

        metadata: Dict[str, str] = {}
        for j, pair in enumerate(metadata_list):
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not isinstance(pair[0], str)
                or not isinstance(pair[1], str)
            ):
                raise ValueError(f"documents[{i}].doc.metadata[{j}] must be [str, str]")
            metadata[pair[0]] = pair[1]

        page_map_raw = item.get("page_map", [])
        if not isinstance(page_map_raw, list):
            raise ValueError(f"documents[{i}].page_map must be a list")

        page_map: List[Tuple[int, int, int]] = []
        for j, triple in enumerate(page_map_raw):
            if (
                not isinstance(triple, list)
                or len(triple) != 3
                or not all(isinstance(x, (int, float)) for x in triple)
            ):
                raise ValueError(f"documents[{i}].page_map[{j}] must be [page_no, start_char, end_char]")
            page_no, start_char, end_char = (int(triple[0]), int(triple[1]), int(triple[2]))
            page_map.append((page_no, start_char, end_char))

        stats_raw = item.get("stats", [])
        if not isinstance(stats_raw, list):
            raise ValueError(f"documents[{i}].stats must be a list")

        stats: Dict[str, float] = {}
        for j, pair in enumerate(stats_raw):
            if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str):
                raise ValueError(f"documents[{i}].stats[{j}] must be [str, number]")
            val = pair[1]
            if not isinstance(val, (int, float)):
                raise ValueError(f"documents[{i}].stats[{j}][1] must be a number")
            stats[pair[0]] = float(val)

        out.append(
            PreparedDocument(
                doc=Document(doc_id=doc_id, source_path=source_path, metadata=metadata),
                clean_text="",  # will be loaded later
                page_map=page_map,
                stats=stats,
            )
        )

    return out


def load_prepared_documents_from_file(path: str | Path, encoding: str = "utf-8") -> List[PreparedDocument]:
    """
    Loads the JSON from a file and converts it to list[PreparedDocument].
    """
    p = Path(path)
    with p.open("r", encoding=encoding) as f:
        data = json.load(f)
    return load_prepared_documents(data)
