"""Prompts, schemas and decision questions for the local (oMLX) pipeline.

Local models answer with option NAMES (constrained by enums where possible) rather than ids,
because small models confuse numeric ids. Names are mapped back to ids by the agent.
"""

from __future__ import annotations

import json
import re
from typing import Any

from llm.schemas import AvailableOptions, CurrentMetadata, GuidedEntityOption

NONE_CHOICE = "none of these"

VISION_PROMPT = """This image was uploaded to a personal document archive. If it shows a document
(letter, receipt, bill, form, screen capture), transcribe all readable text in reading order.
If it is a photograph of a scene, object, person, pet or place, write a factual description of
what is visible (subjects, setting, notable objects) and include any readable text.
Start your answer with "DOCUMENT:" or "PHOTO:"."""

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

CLASSIFY_INSTRUCTIONS = """You categorize a document stored in Paperless-ngx.

Answer with option NAMES exactly as listed in available_options.

1. title: concise, descriptive title (issuer + what it is + period/date when useful). Use
   current_metadata.title as context: keep descriptive manual titles, improve generic filenames.
2. document_date: the date the document itself was issued/sent/created (YYYY-MM-DD): the
   letter/invoice/statement date, email sent date, or receipt transaction date. Never use due
   dates, dates of birth, expiry dates, promotion/offer dates, event dates or period start
   dates. For screenshots and photos, a capture date in the filename (e.g.
   "Screenshot 2025-01-31 ...", "2025-01-31 18-58 ...") may be used, copied exactly. If no
   issue date is shown, return null rather than guessing.
3. document_type: the best matching document type following its use_when/avoid_when rules,
   or null.
4. tags: only tags whose use_when rule clearly applies and whose avoid_when rule does not.
   Most documents have no tags or one tag; an empty list is common and correct.
5. correspondent: the organisation or person that SENT/ISSUED the document (never the
   recipient). Use the exact name from available_options.correspondents when one fits
   (allow close variants such as "Amazon.com" -> "Amazon"); otherwise give a normalized new name
   (no legal suffixes like Pty Ltd, no URLs). null if there is no identifiable sender.
6. storage_path: whose document it is, decided from who THIS document is addressed to or
   issued for (name on the letter, account holder, customer, patient), following each storage
   path's rules. Return null when the document names no addressee or owner (e.g. a retail
   receipt with no customer name, a product photo, a newsletter). Similar documents' storage
   paths are only hints: a bill addressed to one person goes to that person even if past
   bills from the same sender were filed elsewhere."""

EXAMPLES_PREAMBLE = """These are past documents from the same archive that look similar to this
one, with the labels they were given. Those labels were assigned automatically and can be wrong.
Use them as hints about this archive's conventions (which correspondent name is used for a
sender, whose storage path a recurring account goes to, which tags recurring documents get), but
decide from the document itself and the rules."""


EMAIL_NOTE = """This document is an email (its body text, with headers). Attachments are
filed as separate documents. Classify the email itself: when the email only announces, links to
or forwards another document ("your statement is attached", "your bill is ready",
"confirmation of your transfer"), it is usually a Notice, and tags apply only if the email's own
content is primarily about that topic. When the email body itself is the receipt, invoice or
statement (amounts, items, totals in the body), classify it as that type."""

_EMAIL_HEADER = re.compile(r"^(-+ ?Forwarded message ?-+|From:? .+|Subject:? .+|To:? .+)$", re.M)


def looks_like_email(content: str) -> bool:
    """Paperless stores .eml documents as header lines followed by the body."""
    head = content[:600]
    return len(_EMAIL_HEADER.findall(head)) >= 2


def _object_schema(props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def extract_schema() -> dict[str, Any]:
    text = {"type": ["string", "null"]}
    strings = {"type": "array", "items": {"type": "string"}}
    return _object_schema(
        {
            "issuer": text,
            "recipients": strings,
            "document_kind": text,
            "document_date": text,
            "payment_status": text,
            "property_addresses": strings,
            "topics": strings,
            "title": text,
            "summary": text,
        }
    )


def build_extract_prompt(*, filename: str, content: str) -> str:
    return f"""{EXTRACT_INSTRUCTIONS}

<filename>{filename}</filename>
<document_text>
{content}
</document_text>"""


def classify_schema(options: AvailableOptions) -> dict[str, Any]:
    def nullable_enum(values: list[str]) -> dict[str, Any]:
        if not values:
            return {"type": "null"}
        return {"anyOf": [{"type": "string", "enum": values}, {"type": "null"}]}

    tag_items: dict[str, Any] = {"type": "string"}
    if options.tags:
        tag_items["enum"] = [o.name for o in options.tags]
    return _object_schema(
        {
            "title": {"type": "string"},
            "document_date": {"type": ["string", "null"]},
            "document_type": nullable_enum([o.name for o in options.document_types]),
            "tags": {"type": "array", "items": tag_items},
            "correspondent": {"type": ["string", "null"]},
            "storage_path": nullable_enum([o.name for o in options.storage_paths]),
        }
    )


def _guided(options: list[GuidedEntityOption]) -> list[dict[str, Any]]:
    out = []
    for option in options:
        entry: dict[str, Any] = {"name": option.name}
        if option.use_when:
            entry["use_when"] = option.use_when
        if option.avoid_when:
            entry["avoid_when"] = option.avoid_when
        if option.protected:
            entry["protected"] = True
        out.append(entry)
    return out


def options_json(options: AvailableOptions) -> str:
    return json.dumps(
        {
            "document_types": _guided(options.document_types),
            "tags": _guided(options.tags),
            "storage_paths": _guided(options.storage_paths),
            "correspondents": [c.name for c in options.correspondents],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def current_metadata_json(current: CurrentMetadata) -> str:
    def name(entity):
        return entity.name if entity else None

    return json.dumps(
        {
            "title": current.title,
            "document_date": current.document_date.isoformat() if current.document_date else None,
            "document_type": name(current.document_type),
            "tags": [t.name for t in current.tags],
            "correspondent": name(current.correspondent),
            "storage_path": name(current.storage_path),
        },
        ensure_ascii=False,
    )


def build_classify_prompt(
    *,
    options: AvailableOptions,
    current: CurrentMetadata,
    content: str,
    facts: dict[str, Any] | None,
    examples: list[dict[str, Any]],
) -> str:
    # Options come first so the long shared prefix is reused by the server's prompt cache.
    parts = [
        CLASSIFY_INSTRUCTIONS,
        f"<available_options>\n{options_json(options)}\n</available_options>",
        f"<current_metadata>\n{current_metadata_json(current)}\n</current_metadata>",
    ]
    if examples:
        parts.append(
            f"<similar_labelled_documents>\n{EXAMPLES_PREAMBLE}\n"
            f"{json.dumps(examples, ensure_ascii=False, indent=1)}\n"
            "</similar_labelled_documents>"
        )
    if facts:
        parts.append(
            f"<extracted_facts>\n{json.dumps(facts, ensure_ascii=False, indent=1)}\n"
            "</extracted_facts>"
        )
    if looks_like_email(content):
        parts.append(f"<note>\n{EMAIL_NOTE}\n</note>")
    parts.append(f"<document>\n{content}\n</document>")
    return "\n\n".join(parts)


def _describe(option: GuidedEntityOption) -> str | None:
    parts = []
    if option.use_when:
        parts.append(f"Use when: {option.use_when}")
    if option.avoid_when:
        parts.append(f"Avoid when: {option.avoid_when}")
    return " ".join(parts) or None


def _choice(name: str, instructions: str, values: list[tuple[str, str | None]], none: str):
    choices = [{"value": v, **({"description": d} if d else {})} for v, d in values]
    choices.append({"value": NONE_CHOICE, "description": none})
    return {"type": "choice", "name": name, "instructions": instructions, "choices": choices}


def decision_questions(options: AvailableOptions) -> list[dict[str, Any]]:
    """Document type (choice) and one yes/no question per tag."""
    questions = []
    if options.document_types:
        questions.append(
            _choice(
                "document_type",
                "Which document type best describes this document?",
                [(o.name, _describe(o)) for o in options.document_types],
                "No listed document type fits.",
            )
        )
    for tag in options.tags:
        questions.append(
            {
                "type": "predicate",
                "name": f"tag:{tag.id}",
                "instructions": f"Should this document be tagged '{tag.name}'? "
                f"{_describe(tag) or ''}".strip(),
            }
        )
    return questions


def build_decision_state(
    *, filename: str, facts: dict[str, Any] | None, content: str, examples: list[dict[str, Any]]
) -> str:
    state = f"Filename: {filename}\n\n"
    if looks_like_email(content):
        state += f"Note: {EMAIL_NOTE}\n\n"
    if facts:
        state += f"Extracted facts:\n{json.dumps(facts, ensure_ascii=False, indent=1)}\n\n"
    state += f"Document text:\n{content}"
    if examples:
        state += (
            "\n\nSimilar labelled documents (hints, may contain mistakes):\n"
            f"{json.dumps(examples, ensure_ascii=False, indent=1)}"
        )
    return state


def correspondent_check_schema(names: list[str]) -> dict[str, Any]:
    return _object_schema({"match": {"type": "string", "enum": [*names, NONE_CHOICE]}})


def build_correspondent_check_prompt(*, name: str, issuer: str | None, names: list[str]) -> str:
    return f"""A document's sender was identified as "{name}"{
        f' (printed issuer: "{issuer}")' if issuer and issuer != name else ""
    }.

Is this the same organisation or person as one of these existing correspondents? Treat
abbreviations, brand vs legal entity names, trading names and parent/child brands of the same
business as the same (e.g. "Example National Bank" = "ENB", "ACME BANK" = "Acme"). Answer
"{NONE_CHOICE}" if it is a genuinely different organisation.

Existing correspondents:
{json.dumps(names, ensure_ascii=False)}

Return JSON {{"match": <one existing name or "{NONE_CHOICE}">}}."""


DATE_RULES = """The document date is the date the document itself was issued, sent or created:
- letters/notices: the letter date; invoices/bills: the invoice/issue date (not the due date);
- statements: the statement/issue date (not the period start; the period end only if no issue
  date is printed); receipts: the transaction date; emails: the sent date;
- forms: the date signed/completed; certificates: the issue date;
- screenshots/photos: the capture date in the filename (e.g. "Screenshot 2025-01-31 ...",
  "IMG_20250131", "2025-01-31 18-58 ...") when nothing else is printed.
Never use due dates, dates of birth, expiry dates, promotion/offer dates, event dates, payment
due dates or period start dates. If no such date can be determined, answer null.
Read numeric dates in the document's locale (e.g. DD/MM/YYYY in Australia)."""


def date_schema() -> dict[str, Any]:
    text = {"type": ["string", "null"]}
    return _object_schema({"evidence": text, "document_date": text})


def build_date_prompt(*, filename: str, content: str) -> str:
    return f"""{DATE_RULES}

<filename>{filename}</filename>
<document_text>
{content}
</document_text>

Answer with JSON: "evidence" is the exact text the date comes from (or null) and
"document_date" is YYYY-MM-DD (or null)."""
