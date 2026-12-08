"""
docsum - AI-powered document summarization with the OpenAI API.

Extracts text from .txt and .pdf files, sends it to the OpenAI API and
returns a structured summary: title, one-paragraph summary, key points
and keywords. Handles API errors (rate limits, timeouts, bad responses)
with retries and graceful exit codes.

Usage:
    export OPENAI_API_KEY="sk-..."
    python docsum.py report.pdf
    python docsum.py notes.txt --fields title,summary --format text
    python docsum.py docs/ --batch --out summaries.jsonl

Exit codes: 0 = success, 1 = usage/input error, 2 = API failure.

Author: Edward Kikot
License: MIT
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

log = logging.getLogger("docsum")

DEFAULT_MODEL = os.environ.get("DOCSUM_MODEL", "gpt-4o-mini")
DEFAULT_FIELDS = "title,summary,key_points,keywords"
MAX_CHUNK_CHARS = 12_000
MAX_INPUT_CHARS = 400_000
SUPPORTED_SUFFIXES = (".txt", ".md", ".pdf")
RETRYABLE_STATUS = (408, 409, 429, 500, 502, 503, 504)

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DocsumError(Exception):
    """Base class for all docsum errors."""


class InputError(DocsumError):
    """Bad or missing input file (exit code 1)."""


class APIError(DocsumError):
    """The OpenAI API could not be reached or returned a failure (exit code 2)."""


# ---------------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------------


def load_text(path: Path) -> str:
    """Read a .txt/.md/.pdf file and return its plain text.

    Raises InputError for missing files, unsupported types, empty files
    and unreadable PDFs.
    """
    path = Path(path)
    if not path.exists():
        raise InputError(f"file not found: {path}")
    if not path.is_file():
        raise InputError(f"not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise InputError(
            f"unsupported file type '{path.suffix}' (supported: "
            + ", ".join(SUPPORTED_SUFFIXES)
            + ")"
        )

    if path.suffix.lower() == ".pdf":
        text = _read_pdf(path)
    else:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise InputError(f"cannot read {path}: {exc}") from exc

    text = text.strip()
    if not text:
        raise InputError(f"no extractable text in {path}")
    return text


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise InputError(
            "PDF support needs pypdf:  pip install pypdf"
        ) from exc
    try:
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:  # noqa: BLE001 - pypdf raises many types
        raise InputError(f"cannot parse PDF {path}: {exc}") from exc
    return "\n".join(pages)


def split_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split text into chunks of at most max_chars characters.

    Prefers paragraph boundaries so summaries never cut mid-sentence.
    """
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current = ""
    for paragraph in text.split("\n\n"):
        if len(paragraph) > max_chars:  # single huge paragraph
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(
                paragraph[i : i + max_chars]
                for i in range(0, len(paragraph), max_chars)
            )
            continue
        if len(current) + len(paragraph) + 2 > max_chars:
            if current:
                chunks.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# Prompting and response parsing
# ---------------------------------------------------------------------------


def build_messages(text: str, fields: Iterable[str]) -> list[dict[str, str]]:
    field_list = ", ".join(fields)
    system = (
        "You are a precise document analyst. Summarize the document the "
        "user gives you and answer ONLY with a JSON object that has exactly "
        f"these keys: {field_list}. "
        "'title' is a short descriptive title (max 12 words), "
        "'summary' is 2-4 sentences, 'key_points' is an array of 3-6 "
        "bullet strings, 'keywords' is an array of 5-10 single-word "
        "keywords. No markdown fences, no commentary."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]


def extract_json(raw: str) -> dict[str, Any]:
    """Parse a JSON object out of a model response.

    Tolerates markdown fences and surrounding prose. Raises APIError when
    no JSON object can be found.
    """
    raw = raw.strip()
    if not raw:
        raise APIError("empty response from the model")

    candidates = [raw]
    if "```" in raw:
        for part in raw.split("```"):
            part = part.strip()
            if part.startswith("json"):
                part = part[4:].strip()
            if part.startswith("{"):
                candidates.append(part)

    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict):
            return data

    raise APIError(f"model returned no valid JSON: {raw[:200]!r}")


# ---------------------------------------------------------------------------
# OpenAI API
# ---------------------------------------------------------------------------


@dataclass
class Summary:
    """Structured summary of one document."""

    source: str
    fields: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"source": self.source, **self.fields}

    def as_text(self) -> str:
        lines: list[str] = []
        title = self.fields.get("title")
        if title:
            lines.append(str(title).upper())
        if self.fields.get("summary"):
            lines.append(str(self.fields["summary"]))
        if self.fields.get("key_points"):
            points = self.fields["key_points"]
            if isinstance(points, list):
                lines.append("")
                lines.extend(f"- {p}" for p in points)
            else:
                lines.append(f"- {points}")
        if self.fields.get("keywords"):
            kw = self.fields["keywords"]
            if isinstance(kw, list):
                lines.append("")
                lines.append("Keywords: " + ", ".join(map(str, kw)))
        return "\n".join(lines)


def get_client(client: Any = None):
    """Return an OpenAI client (injected one is used as-is, for tests)."""
    if client is not None:
        return client
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise APIError(
            "OPENAI_API_KEY is not set. Get a key at "
            "https://platform.openai.com/api-keys and export it."
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise APIError(
            "openai package missing:  pip install openai"
        ) from exc
    return OpenAI(api_key=api_key)


def summarize(
    text: str,
    *,
    source: str = "document",
    client: Any = None,
    model: str = DEFAULT_MODEL,
    fields: Iterable[str] | None = None,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> Summary:
    """Summarize text via the OpenAI API with retries on transient errors."""
    fields = list(fields) if fields else parse_fields(DEFAULT_FIELDS)
    if len(text) > MAX_INPUT_CHARS:
        text = text[:MAX_INPUT_CHARS]
        log.warning("input truncated to %s characters", MAX_INPUT_CHARS)

    client = get_client(client)
    messages = build_messages(text, fields)

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or ""
            data = extract_json(content)
            return Summary(source=source, fields={k: data.get(k) for k in fields})
        except DocsumError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize SDK errors
            if not _is_retryable(exc):
                raise APIError(f"API request failed: {exc}") from exc
            last_error = exc
            if attempt < max_retries:
                delay = retry_delay * (2 ** (attempt - 1))
                log.warning(
                    "transient API error (attempt %s/%s): %s - retrying in %.1fs",
                    attempt, max_retries, exc, delay,
                )
                time.sleep(delay)

    raise APIError(f"failed after {max_retries} attempts: {last_error}")


def _is_retryable(exc: Exception) -> bool:
    """True for rate limits, timeouts and 5xx server errors."""
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    if status is not None:
        return int(status) in RETRYABLE_STATUS
    name = type(exc).__name__.lower()
    return any(
        token in name
        for token in ("ratelimit", "timeout", "connection", "apiconnection")
    )


def parse_fields(raw: str) -> list[str]:
    fields = [f.strip() for f in raw.split(",") if f.strip()]
    if not fields:
        raise argparse.ArgumentTypeError("at least one field is required")
    return fields


# ---------------------------------------------------------------------------
# Batch mode
# ---------------------------------------------------------------------------


def iter_input_files(path: Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(
            p for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
        )
        if not files:
            raise InputError(f"no supported files in {path}")
        return files
    raise InputError(f"file not found: {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docsum",
        description="Summarize .txt/.md/.pdf documents with the OpenAI API.",
    )
    parser.add_argument("input", help="file or directory to summarize")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"OpenAI model (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--fields", default=DEFAULT_FIELDS, type=parse_fields,
        help=f"comma-separated summary fields (default: {DEFAULT_FIELDS})",
    )
    parser.add_argument(
        "--format", choices=("json", "text"), default="json",
        help="output format (default: json)",
    )
    parser.add_argument("--out", help="write output to this file instead of stdout")
    parser.add_argument(
        "--batch", action="store_true",
        help="treat input as a directory and summarize every supported file",
    )
    parser.add_argument("--verbose", action="store_true", help="enable info logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    try:
        files = iter_input_files(Path(args.input))
        if not args.batch and len(files) > 1:
            files = files[:1]
            log.warning("input is a directory; use --batch to process all files")

        results: list[Summary] = []
        for path in files:
            log.info("summarizing %s", path)
            text = load_text(path)
            results.append(
                summarize(
                    text,
                    source=str(path),
                    model=args.model,
                    fields=args.fields,
                )
            )

        if args.format == "text":
            output = "\n\n---\n\n".join(r.as_text() for r in results)
        else:
            payload = results[0].as_dict() if len(results) == 1 else [r.as_dict() for r in results]
            output = json.dumps(payload, ensure_ascii=False, indent=2)

        if args.out:
            Path(args.out).write_text(output + "\n", encoding="utf-8")
            log.info("wrote %s", args.out)
        else:
            print(output)
        return 0

    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except APIError as exc:
        print(f"api error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
