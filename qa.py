
"""Ollama-powered document understanding and question answering."""

import json
import re

import httpx


OLLAMA_URL = "http://localhost:11434"


# --------------------------------------------------
# OLLAMA CONNECTION
# --------------------------------------------------

def ollama_chat(
    messages,
    model="llama3.2:3b",
    json_mode=False,
    temperature=0.0
):
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature
        }
    }

    if json_mode:
        payload["format"] = "json"

    try:
        response = httpx.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            timeout=180.0
        )

        response.raise_for_status()

    except httpx.ConnectError as exc:
        raise RuntimeError(
            "Cannot connect to Ollama. "
            "Make sure Ollama is running."
        ) from exc

    except httpx.TimeoutException as exc:
        raise RuntimeError(
            "Ollama took too long to respond."
        ) from exc

    data = response.json()

    return data.get(
        "message", {}
    ).get("content", "").strip()


# --------------------------------------------------
# JSON PARSING
# --------------------------------------------------

def parse_json_response(raw: str) -> dict:

    try:
        return json.loads(raw)

    except json.JSONDecodeError:

        match = re.search(
            r"\{.*\}",
            raw,
            flags=re.S
        )

        if not match:
            raise RuntimeError(
                "The model returned invalid JSON."
            )

        return json.loads(match.group(0))


# --------------------------------------------------
# EVIDENCE VALIDATION
# --------------------------------------------------

def validate_profile_evidence(
    result: dict,
    pages: list[dict]
) -> dict:

    allowed_fields = [
        "student_name",
        "registration_number",
        "department",
        "institution",
        "document_type",
        "submitted_to",
        "teacher_name"
    ]

    page_text = {
        int(page["page"]): page.get("text", "")
        for page in pages
    }

    validated_evidence = []

    for item in result.get("evidence", []):

        if not isinstance(item, dict):
            continue

        field = item.get("field")
        page_number = item.get("page")
        quote = item.get("quote")

        if field not in allowed_fields:
            continue

        if not isinstance(quote, str) or not quote.strip():
            continue

        try:
            page_number = int(page_number)
        except (TypeError, ValueError):
            continue

        original_text = page_text.get(page_number, "")

        # Only accept quotations that actually occur
        # on the specified PDF page.
        if quote not in original_text:
            continue

        validated_evidence.append({
            "field": field,
            "page": page_number,
            "quote": quote
        })

    validated_profile = {
        "student_name": None,
        "registration_number": None,
        "department": None,
        "institution": None,
        "document_type": None,
        "submitted_to": None,
        "teacher_name": None,
        "evidence": validated_evidence
    }

    # A metadata field is accepted only when it has
    # at least one exact supporting quotation.
    for field in allowed_fields:

        value = result.get(field)

        matching_evidence = [
            item
            for item in validated_evidence
            if item["field"] == field
        ]

        if value and matching_evidence:
            validated_profile[field] = value

    return validated_profile


# --------------------------------------------------
# DOCUMENT PROFILE EXTRACTION
# --------------------------------------------------

def extract_document_profile(
    pages: list[dict],
    model="llama3.2:3b"
) -> dict:

    # Include ALL pages, not just the first three.
    document_text = "\n\n".join(
        f"[PAGE {page['page']}]\n{page.get('text', '')}"
        for page in pages
        if page.get("text", "").strip()
    )

    if not document_text.strip():

        return {
            "student_name": None,
            "registration_number": None,
            "department": None,
            "institution": None,
            "document_type": None,
            "submitted_to": None,
            "teacher_name": None,
            "evidence": []
        }

    # Keep the document within a reasonable prompt size.
    document_text = document_text[:30000]

    prompt = f"""
You are extracting metadata from a PDF assignment.

Read the COMPLETE supplied document carefully.

Return valid JSON with exactly these keys:

student_name
registration_number
department
institution
document_type
submitted_to
teacher_name
evidence

Use null when a field is not explicitly supported.

IMPORTANT DISTINCTIONS:

1. student_name:
   Identify the person explicitly labelled as the student,
   student name, submitted by, or equivalent.

2. submitted_to:
   Identify the person explicitly labelled as:
   Submitted To, Submitted For, Presented To,
   Instructor, Course Instructor, or equivalent.

3. teacher_name:
   Identify a person explicitly labelled as a teacher,
   instructor, lecturer, or supervisor.

4. Do not confuse the student with the instructor.

5. Do not confuse the instructor with a person mentioned
   in an assignment question or scenario.

6. Do not infer a person's role from their name alone.

7. A person mentioned in the assignment body is not
   automatically the student or instructor.

EVIDENCE RULES:

Every non-null field must have supporting evidence.

Evidence must be a list of objects containing:

field
page
quote

The quote must be copied exactly from the supplied text.

The page number must match the page label.

Do not invent quotations or page numbers.

Example structure:

{{
  "student_name": "Example Student",
  "registration_number": "123456",
  "department": null,
  "institution": null,
  "document_type": "Assignment",
  "submitted_to": "Example Instructor",
  "teacher_name": "Example Instructor",
  "evidence": [
    {{
      "field": "student_name",
      "page": 1,
      "quote": "Student Name: Example Student"
    }}
  ]
}}

DOCUMENT TEXT:

{document_text}
"""

    raw = ollama_chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a precise document metadata "
                    "extractor. Never invent facts, names, "
                    "roles, quotations, or page numbers."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        model=model,
        json_mode=True
    )

    result = parse_json_response(raw)

    # Validate all quotations against the original PDF.
    return validate_profile_evidence(result, pages)


# --------------------------------------------------
# QUESTION ANSWERING
# --------------------------------------------------

def answer_question(
    question: str,
    hits: list[dict],
    profile: dict | None,
    model="llama3.2:3b"
) -> dict:

    evidence = []

    for index, hit in enumerate(hits, start=1):

        evidence.append(
            f"[SOURCE {index} | PAGE {hit.get('page')}]\n"
            f"{hit.get('text', '')}"
        )

    profile_text = json.dumps(
        profile or {},
        ensure_ascii=False,
        indent=2
    )

    context = "\n\n".join(evidence)[:14000]

    system = """
You are a careful PDF question-answering assistant.

Answer questions using the supplied document profile
and retrieved document evidence.

IDENTITY AND ROLE RULES:

- student_name means the student who submitted the work.
- submitted_to means the person to whom the work was submitted.
- teacher_name means an explicitly identified teacher,
  instructor, lecturer, or supervisor.
- These roles are different and must not be confused.

If the user asks who the assignment was submitted to,
check the submitted_to field first.

If the user asks who submitted the assignment,
check the student_name field first.

If a person's name appears only in a question or scenario,
do not assign that person a role without explicit evidence.

The document profile contains validated quotations.
Use those quotations to support identity and role answers.

If the requested information is not established,
say that it could not be verified from the available evidence.

Never invent names, roles, registration numbers,
or other facts.

Cite page numbers using [Page 1] format.

Keep answers clear and concise.
"""

    user = f"""
DOCUMENT PROFILE:

{profile_text}

RETRIEVED DOCUMENT EVIDENCE:

{context}

USER QUESTION:

{question}

Answer the question directly.

Use the document profile for explicitly verified identity
and role information. Use retrieved passages for other
document-specific information.

Include the relevant page citations.
"""

    answer_text = ollama_chat(
        [
            {
                "role": "system",
                "content": system
            },
            {
                "role": "user",
                "content": user
            }
        ],
        model=model,
        temperature=0.0
    )

    # Include both retrieved passages and metadata evidence
    # in the displayed source list.
    sources = []

    seen = set()

    for hit in hits:

        key = (
            hit.get("page"),
            hit.get("text")
        )

        if key in seen:
            continue

        seen.add(key)

        sources.append({
            "page": hit.get("page"),
            "text": hit.get("text", ""),
            "score": hit.get("score", 0.0)
        })

    for item in (profile or {}).get("evidence", []):

        key = (
            item["page"],
            item["quote"]
        )

        if key in seen:
            continue

        seen.add(key)

        sources.append({
            "page": item["page"],
            "text": item["quote"],
            "score": 1.0
        })

    unsupported_phrases = [
        "cannot determine",
        "not enough information",
        "not specified",
        "not clear from the document",
        "could not find",
        "could not be verified"
    ]

    supported = (
        bool(answer_text)
        and not any(
            phrase in answer_text.lower()
            for phrase in unsupported_phrases
        )
    )

    return {
        "answer": answer_text or (
            "I couldn't generate an answer "
            "from the available evidence."
        ),
        "sources": sources[:8],
        "supported": supported
    }


# --------------------------------------------------
# BACKWARD COMPATIBILITY
# --------------------------------------------------

def read_pdf(file):

    from pdf_utils import extract_pdf

    content = (
        file.read()
        if hasattr(file, "read")
        else file
    )

    pages = extract_pdf(content)

    return "\n".join(
        page["text"]
        for page in pages
    )


def answer(question, passages):

    hits = [
        {
            "text": text,
            "page": index + 1,
            "score": 0.0
        }
        for index, text in enumerate(passages)
    ]

    result = answer_question(
        question,
        hits,
        profile=None
    )

    return result["answer"]
