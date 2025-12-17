from __future__ import annotations

import json
import re
from typing import Optional, List, Dict, Any
from openai import OpenAI

from chunker import Chunk
from GraphRAG import ExtractedEntity, ExtractedRelation, ExtractionResult, ENTITY_TYPES, REL_TYPES
# Zakładamy, że masz:
# - Chunk
# - ExtractedEntity
# - ExtractedRelation
# - ExtractionResult
# - ENTITY_TYPES
# - REL_TYPES


schema = {
  "name": "graph_extraction",
  "schema": {
    "type": "object",
    "additionalProperties": False,
    "properties": {
      "entities": {
        "type": "array",
        "items": {
          "type": "object",
          "additionalProperties": False,
          "properties": {
            "type": {"type": "string"},
            "name": {"type": "string"},
            "aliases": {"type": "array", "items": {"type": "string"}}
          },
          "required": ["type", "name", "aliases"]
        }
      },
      "relations": {
        "type": "array",
        "items": {
          "type": "object",
          "additionalProperties": False,
          "properties": {
            "src_name": {"type": "string"},
            "src_type": {"type": ["string", "null"]},
            "rel_type": {"type": "string"},
            "dst_name": {"type": "string"},
            "dst_type": {"type": ["string", "null"]},
            "quote": {"type": "string"},
            "confidence": {"type": "number"}
          },
          "required": ["src_name", "src_type", "rel_type", "dst_name", "dst_type", "quote", "confidence"]
        }
      }
    },
    "required": ["entities", "relations"]
  }
}


class OpenAIExtractor:
    """
    LLM-based extractor using OpenAI ChatGPT (Responses API),
    with noise filtering and confidence thresholds.

    Key improvements:
      - stoplist for generic entity names (events, constraints, results, data, etc.)
      - min_confidence filtering for relations
      - quote must be present in chunk text and have minimum length
      - prompt strongly discourages generic entities/relations
    """

    def __init__(
        self,
        model: str = "gpt-5.2",
        api_key: Optional[str] = None,
        #temperature: float = 0.0,
        max_output_tokens: int = 10000,

        # quality gates
        min_relation_confidence: float = 0.65,
        min_quote_chars: int = 30,

        # entity noise control
        drop_generic_entities: bool = True,
        generic_entity_stoplist: Optional[List[str]] = None,
        drop_single_word_entities: bool = False,  # set True if you want stricter filtering
    ):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        #self.temperature = float(temperature)
        self.max_output_tokens = int(max_output_tokens)

        self.min_relation_confidence = float(min_relation_confidence)
        self.min_quote_chars = int(min_quote_chars)

        self.drop_generic_entities = bool(drop_generic_entities)
        self.drop_single_word_entities = bool(drop_single_word_entities)

        base_stop = [
            # very generic academic words
            "events", "event", "constraints", "constraint", "results", "result", "data",
            "model", "models", "method", "methods", "analysis", "observations",
            "measurement", "measurements", "properties", "property", "effects", "effect",
            "system", "systems", "process", "processes", "approach", "approaches",
            "study", "studies", "work", "works", "paper", "talk", "section",
            "figure", "figures", "table", "tables", "plot", "plots",
            # generic instrument phrases often too vague
            "current telescopes", "telescopes", "instruments", "experiments",
        ]
        self.generic_entity_stoplist = set(
            (generic_entity_stoplist or base_stop)
        )

        # regex for "too generic" patterns (optional)
        self._generic_pattern = re.compile(
            r"^(the\s+)?(this|these|those)\s+(results|data|constraints|models|methods)$",
            re.IGNORECASE
        )

    # -------------------------
    # Prompt
    # -------------------------

    def _system_prompt(self) -> str:
        return (
            "You are an expert scientific information extraction system.\n"
            "Extract ONLY information explicitly stated in the text.\n"
            "Do NOT guess, infer, or use outside knowledge.\n"
            "All relations MUST be supported by a direct quote from the text.\n"
            "Prefer specific domain terms and named items over generic words.\n"
        )

    def _user_prompt(self, chunk: Chunk) -> str:
        return f"""
You will be given a TEXT CHUNK from an astronomy / astrophysics document.

Your task:
1) Extract ENTITIES (domain-specific concepts or named items) and classify them using ONLY the allowed entity types.
2) Extract explicit RELATIONS between those entities using ONLY the allowed relation types.
3) Every relation MUST include a short verbatim QUOTE from the text as evidence.

ALLOWED ENTITY TYPES:
{sorted(ENTITY_TYPES)}

ALLOWED RELATION TYPES:
{sorted(REL_TYPES)}

CRITICAL RULES:
- Use ONLY information present in the text.
- If a relation is implied but not explicitly stated, DO NOT extract it.
- Do NOT output generic entities like "events", "constraints", "results", "data", "models", "methods"
  unless the text clearly refers to a specific, domain-distinct concept (e.g. "Lyman-alpha forest", "Fermi-LAT", "ΛCDM", "NFW profile").
- Prefer canonical names (e.g. "dark matter", not "DM"). Add aliases only if explicitly mentioned.
- Quotes must be verbatim substrings from the provided text.
- If nothing relevant is present, return empty lists.

OUTPUT FORMAT (JSON ONLY, no markdown, no commentary):

{{
  "entities": [
    {{
      "type": "...",
      "name": "...",
      "aliases": ["...", "..."]
    }}
  ],
  "relations": [
    {{
      "src_name": "...",
      "src_type": "...",
      "rel_type": "...",
      "dst_name": "...",
      "dst_type": "...",
      "quote": "...",
      "confidence": 0.0
    }}
  ]
}}

TEXT CHUNK:
<<<
{chunk.text}
>>>
""".strip()

    # -------------------------
    # Main extraction
    # -------------------------

    def extract(self, chunk: Chunk) -> ExtractionResult:
        resp = self.client.responses.create(
            model=self.model,
            # temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            text={"format": {"type": "json_object"}},
            reasoning={"effort": "low"},
            input=[
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": self._user_prompt(chunk)},
            ],
        )
        print("\n\n\n\n\n---------------------------\n------------------------\n----------------------------\n\n\n\n zwrotka z LLM:", resp.output_text)
        print("resp:", resp)
        print("resp.output:", getattr(resp, "output", None))
        print("resp.output_text:", repr(getattr(resp, "output_text", None)))
        raw = (resp.output_text or "").strip()

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return ExtractionResult()

        return self._parse_validate_and_filter(data, chunk_text=chunk.text)

    # -------------------------
    # Filtering helpers
    # -------------------------

    @staticmethod
    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", (s or "").strip())

    def _is_generic_entity(self, name: str) -> bool:
        n = self._norm(name).lower()
        if not n:
            return True
        if n in self.generic_entity_stoplist:
            return True
        if self._generic_pattern.match(n) is not None:
            return True
        # very short generic tokens
        if len(n) <= 2:
            return True
        return False

    def _quote_is_valid(self, quote: str, chunk_text: str) -> bool:
        q = self._norm(quote)
        if len(q) < self.min_quote_chars:
            return False
        # require the quote to be present in the chunk (verbatim substring)
        return q in chunk_text

    # -------------------------
    # Parse + validate + filter
    # -------------------------

    def _parse_validate_and_filter(self, data: Dict[str, Any], chunk_text: str) -> ExtractionResult:
        entities_out: List[ExtractedEntity] = []
        relations_out: List[ExtractedRelation] = []

        # --- Entities ---
        for e in data.get("entities", []) or []:
            etype = e.get("type")
            name = self._norm(e.get("name", ""))

            if etype not in ENTITY_TYPES or not name:
                continue

            if self.drop_generic_entities and self._is_generic_entity(name):
                continue

            if self.drop_single_word_entities and (" " not in name):
                # optional strict filter (beware: "WIMP", "Gaia" are single-word but important)
                # you can whitelist with extra logic if you enable this.
                continue

            aliases = e.get("aliases") or []
            aliases = [self._norm(a) for a in aliases if isinstance(a, str) and self._norm(a)]
            # remove aliases that are generic or identical
            aliases = [a for a in aliases if a.lower() != name.lower() and not self._is_generic_entity(a)]

            entities_out.append(ExtractedEntity(type=etype, name=name, aliases=aliases))

        # for quick linking, allow types to be missing/None later
        # but ensure rel_type & quote quality
        for r in data.get("relations", []) or []:
            rel_type = r.get("rel_type")
            src_name = self._norm(r.get("src_name", ""))
            dst_name = self._norm(r.get("dst_name", ""))
            quote = self._norm(r.get("quote", ""))

            if rel_type not in REL_TYPES:
                continue
            if not src_name or not dst_name or not quote:
                continue

            # Filter generic src/dst if enabled
            if self.drop_generic_entities and (self._is_generic_entity(src_name) or self._is_generic_entity(dst_name)):
                continue

            # confidence gate
            conf = r.get("confidence", 1.0)
            try:
                conf = float(conf)
            except Exception:
                conf = 1.0
            conf = max(0.0, min(1.0, conf))
            if conf < self.min_relation_confidence:
                continue

            # quote gate: must be real substring and long enough
            if not self._quote_is_valid(quote, chunk_text):
                continue

            src_type = r.get("src_type")
            dst_type = r.get("dst_type")
            if src_type is not None and src_type not in ENTITY_TYPES:
                src_type = None
            if dst_type is not None and dst_type not in ENTITY_TYPES:
                dst_type = None

            relations_out.append(
                ExtractedRelation(
                    src_name=src_name,
                    src_type=src_type,
                    rel_type=rel_type,
                    dst_name=dst_name,
                    dst_type=dst_type,
                    quote=quote,
                    confidence=conf,
                )
            )

        return ExtractionResult(entities=entities_out, relations=relations_out)


































# from __future__ import annotations

# import json
# from typing import Optional
# from openai import OpenAI

# from chunker import Chunk
# from GraphRAG import ExtractedEntity, ExtractedRelation, ExtractionResult, ENTITY_TYPES, REL_TYPES

# # Zakładamy, że masz:
# # - Chunk
# # - ExtractedEntity
# # - ExtractedRelation
# # - ExtractionResult
# # - ENTITY_TYPES
# # - REL_TYPES


# class OpenAIExtractor:
#     """
#     LLM-based extractor using OpenAI ChatGPT (Responses API).
#     Extracts astronomy knowledge graph facts from a single Chunk.
#     """

#     def __init__(
#         self,
#         model: str = "gpt-5.2",
#         api_key: Optional[str] = None,
#         temperature: float = 0.0,
#         max_output_tokens: int = 800,
#     ):
#         self.client = OpenAI(api_key=api_key)
#         self.model = model
#         self.temperature = temperature
#         self.max_output_tokens = max_output_tokens

#     # -------------------------
#     # Prompt
#     # -------------------------

#     def _system_prompt(self) -> str:
#         return (
#             "You are an expert scientific information extraction system.\n"
#             "Extract ONLY information explicitly stated in the text.\n"
#             "Do NOT guess, infer, or use outside knowledge.\n"
#             "All relations MUST be supported by a direct quote from the text.\n"
#         )

#     def _user_prompt(self, chunk: Chunk) -> str:
#         return f"""
# You will be given a TEXT CHUNK from an astronomy / astrophysics document.

# Your task:
# 1) Extract named ENTITIES and classify them using ONLY the allowed entity types.
# 2) Extract explicit RELATIONS between those entities using ONLY the allowed relation types.
# 3) Every relation MUST include a short verbatim QUOTE from the text as evidence.

# ALLOWED ENTITY TYPES:
# {sorted(ENTITY_TYPES)}

# ALLOWED RELATION TYPES:
# {sorted(REL_TYPES)}

# RULES:
# - Use only information present in the text.
# - If a relation is implied but not explicitly stated, DO NOT extract it.
# - Prefer canonical names (e.g. "dark matter", not "DM").
# - Include aliases only if explicitly mentioned.
# - Confidence must be between 0 and 1.
# - If nothing relevant is present, return empty lists.

# OUTPUT FORMAT (JSON ONLY, no markdown, no commentary):

# {{
#   "entities": [
#     {{
#       "type": "...",
#       "name": "...",
#       "aliases": ["...", "..."]
#     }}
#   ],
#   "relations": [
#     {{
#       "src_name": "...",
#       "src_type": "...",
#       "rel_type": "...",
#       "dst_name": "...",
#       "dst_type": "...",
#       "quote": "...",
#       "confidence": 0.0
#     }}
#   ]
# }}

# TEXT CHUNK:
# <<<
# {chunk.text}
# >>>
# """.strip()

#     # -------------------------
#     # Main extraction
#     # -------------------------

#     def extract(self, chunk: Chunk) -> ExtractionResult:
#         resp = self.client.responses.create(
#             model=self.model,
#             temperature=self.temperature,
#             max_output_tokens=self.max_output_tokens,
#             input=[
#                 {"role": "system", "content": self._system_prompt()},
#                 {"role": "user", "content": self._user_prompt(chunk)},
#             ],
#         )

#         raw = resp.output_text.strip()

#         try:
#             data = json.loads(raw)
#         except json.JSONDecodeError:
#             # Hard fail-safe: return empty result
#             return ExtractionResult()

#         return self._parse_and_validate(data)

#     # -------------------------
#     # Validation & normalization
#     # -------------------------

#     def _parse_and_validate(self, data: dict) -> ExtractionResult:
#         entities = []
#         relations = []

#         for e in data.get("entities", []):
#             etype = e.get("type")
#             name = e.get("name")

#             if etype not in ENTITY_TYPES or not name:
#                 continue

#             aliases = e.get("aliases") or []
#             aliases = [a for a in aliases if isinstance(a, str) and a.strip()]

#             entities.append(
#                 ExtractedEntity(
#                     type=etype,
#                     name=name.strip(),
#                     aliases=aliases,
#                 )
#             )

#         for r in data.get("relations", []):
#             rel_type = r.get("rel_type")
#             src_name = r.get("src_name")
#             dst_name = r.get("dst_name")
#             quote = r.get("quote")

#             if (
#                 rel_type not in REL_TYPES
#                 or not src_name
#                 or not dst_name
#                 or not quote
#             ):
#                 continue

#             src_type = r.get("src_type")
#             dst_type = r.get("dst_type")

#             if src_type and src_type not in ENTITY_TYPES:
#                 src_type = None
#             if dst_type and dst_type not in ENTITY_TYPES:
#                 dst_type = None

#             confidence = r.get("confidence", 1.0)
#             try:
#                 confidence = float(confidence)
#             except Exception:
#                 confidence = 1.0

#             confidence = max(0.0, min(1.0, confidence))

#             relations.append(
#                 ExtractedRelation(
#                     src_name=src_name.strip(),
#                     src_type=src_type,
#                     rel_type=rel_type,
#                     dst_name=dst_name.strip(),
#                     dst_type=dst_type,
#                     quote=quote.strip(),
#                     confidence=confidence,
#                 )
#             )

#         return ExtractionResult(entities=entities, relations=relations)
