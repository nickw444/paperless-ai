"""Prompts for local-model classification (no OCR rewriting; that is a separate stage)."""

from __future__ import annotations

import json

from llm.prompts import format_available_options_json, format_current_metadata_json
from llm.schemas import AvailableOptions, CurrentMetadata

CLASSIFY_INSTRUCTIONS = """You categorize a document stored in Paperless-ngx.

Return IDs from available_options, never names, for existing entities.

1. title: concise, descriptive title (issuer + what it is + period/date when useful).
   current_metadata.title is only the original filename.
2. document_date: the date the document was issued/sent/created (YYYY-MM-DD), not due dates,
   payment dates or scan dates. null if none can be inferred.
3. document_type_id: best matching id from available_options.document_types following each
   option's use_when/avoid_when rules, or null.
4. tag_ids: ids from available_options.tags that the document is primarily ABOUT (empty list if
   none). Follow each tag's use_when/avoid_when rules; do not tag on incidental keywords.
5. correspondent_id: the organisation or person that SENT/ISSUED the document, chosen from
   available_options.correspondents (match case-insensitively and allow close variants such as
   "Amazon.com" -> "Amazon"). If none fits, set correspondent_id null and set
   new_correspondent_name to a normalized name (no legal suffixes like Pty Ltd, no URLs).
6. storage_path_id: whose document it is, following each storage path's use_when/avoid_when
   rules, or null when it does not clearly fit one."""


def classify_json_schema() -> dict:
    props = {
        "title": {"type": "string"},
        "document_date": {"type": ["string", "null"]},
        "document_type_id": {"type": ["integer", "null"]},
        "tag_ids": {"type": "array", "items": {"type": "integer"}},
        "correspondent_id": {"type": ["integer", "null"]},
        "new_correspondent_name": {"type": ["string", "null"]},
        "storage_path_id": {"type": ["integer", "null"]},
    }
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def build_classify_prompt(
    *,
    content: str,
    available_options: AvailableOptions,
    current_metadata: CurrentMetadata,
    content_label: str = "ocr_content",
) -> str:
    # Options go before the document so the long shared prefix is reused by the prompt cache.
    return f"""{CLASSIFY_INSTRUCTIONS}

<available_options>
{format_available_options_json(available_options)}
</available_options>

<current_metadata>
{format_current_metadata_json(current_metadata)}
</current_metadata>

<{content_label}>
{content}
</{content_label}>"""


EXTRACT_INSTRUCTIONS = """Read the document and extract facts used to file it. Do not guess:
use null when something is not stated. Return JSON with:
- issuer: organisation or person that sent/issued the document (brand name as printed)
- recipients: list of names/entities the document is addressed to or issued for
  (account holders, patient, employee, taxpayer, policy holders, company/trust)
- document_kind: short phrase, e.g. "electricity bill", "tax invoice (paid)",
  "home loan statement", "interest rate change letter", "insurance policy schedule",
  "photo of a dog"
- document_date: issue date YYYY-MM-DD or null
- payment_status: "amount due" | "paid" | "no payment" | null
- property_addresses: street addresses the document is primarily about (not just mailing address)
- topics: short list such as utilities, insurance, tax return, donation, home loan, investment,
  medical, vehicle, employment, purchase, strata, council rates
- title: concise descriptive title (issuer + what it is + period/date when useful)
- summary: one or two sentences describing the document"""


def extract_json_schema() -> dict:
    str_or_null = {"type": ["string", "null"]}
    props = {
        "issuer": str_or_null,
        "recipients": {"type": "array", "items": {"type": "string"}},
        "document_kind": str_or_null,
        "document_date": str_or_null,
        "payment_status": str_or_null,
        "property_addresses": {"type": "array", "items": {"type": "string"}},
        "topics": {"type": "array", "items": {"type": "string"}},
        "summary": str_or_null,
        "title": str_or_null,
    }
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def build_extract_prompt(*, filename: str, content: str) -> str:
    return f"""{EXTRACT_INSTRUCTIONS}

<filename>{filename}</filename>
<document_text>
{content}
</document_text>"""


def facts_block(facts: dict) -> str:
    return json.dumps(facts, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- name-based variant
# Small models confuse numeric ids; here they answer with names constrained by enums.

NAMES_INSTRUCTIONS = """You categorize a document stored in Paperless-ngx.

Answer with option NAMES exactly as listed in available_options.

1. title: concise, descriptive title (issuer + what it is + period/date when useful).
   current_metadata.title is only the original filename.
2. document_date: the date the document was issued/sent/created (YYYY-MM-DD), not due dates,
   payment dates, statement period starts or scan dates. null if none can be inferred.
3. document_type: the best matching document type following its use_when/avoid_when rules,
   or null.
4. tags: only tags whose use_when rule clearly applies and whose avoid_when rule does not.
   Most documents have no tags or one tag; an empty list is common and correct.
5. correspondent: the organisation or person that SENT/ISSUED the document (never the
   recipient). Use the exact name from available_options.correspondents when one fits
   (allow close variants such as "Amazon.com" -> "Amazon"); otherwise give a normalized new name
   (no legal suffixes like Pty Ltd, no URLs) and set correspondent_is_new true. null if unknown.
6. storage_path: whose document it is, following each storage path's rules, or null when it
   does not clearly fit one."""


def names_options_json(available_options: AvailableOptions) -> str:
    def guided(options):
        return [
            {k: v for k, v in o.model_dump().items() if k != "id" and k != "protected" and v}
            for o in options
        ]

    return json.dumps(
        {
            "document_types": guided(available_options.document_types),
            "tags": guided(available_options.tags),
            "storage_paths": guided(available_options.storage_paths),
            "correspondents": [c.name for c in available_options.correspondents],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def names_json_schema(available_options: AvailableOptions) -> dict:
    def nullable_enum(values):
        return {"anyOf": [{"type": "string", "enum": values}, {"type": "null"}]}

    props = {
        "title": {"type": "string"},
        "document_date": {"type": ["string", "null"]},
        "document_type": nullable_enum([o.name for o in available_options.document_types]),
        "tags": {
            "type": "array",
            "items": {"type": "string", "enum": [o.name for o in available_options.tags]},
        },
        "correspondent": {"type": ["string", "null"]},
        "correspondent_is_new": {"type": "boolean"},
        "storage_path": nullable_enum([o.name for o in available_options.storage_paths]),
    }
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def build_names_prompt(
    *, content: str, available_options: AvailableOptions, filename: str, content_label: str
) -> str:
    return f"""{NAMES_INSTRUCTIONS}

<available_options>
{names_options_json(available_options)}
</available_options>

<current_metadata>
{json.dumps({"title": filename})}
</current_metadata>

<{content_label}>
{content}
</{content_label}>"""
