"""
Offline tests for docsum. No API key or network required.

Run:  python test_docsum.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

import docsum
from docsum import (
    APIError,
    InputError,
    Summary,
    build_messages,
    extract_json,
    iter_input_files,
    load_text,
    parse_fields,
    split_chunks,
    summarize,
)

FAILED = 0


def ok(label: str, condition: bool, detail: str = "") -> None:
    global FAILED
    if condition:
        print(f"OK   {label}")
    else:
        FAILED += 1
        print(f"FAIL {label} {detail}")


# ---------------------------------------------------------------------------
# Fake OpenAI client
# ---------------------------------------------------------------------------


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = FakeMessage(content)


class FakeResponse:
    def __init__(self, content: str) -> None:
        self.choices = [FakeChoice(content)]


class FakeCompletions:
    def __init__(self, payloads: list[str], errors: list[Exception] | None = None) -> None:
        self.payloads = list(payloads)
        self.errors = list(errors or [])
        self.calls = 0

    def create(self, **kwargs) -> FakeResponse:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return FakeResponse(self.payloads.pop(0))


class FakeChat:
    def __init__(self, completions: FakeCompletions) -> None:
        self.completions = completions


class FakeClient:
    def __init__(self, payloads: list[str], errors: list[Exception] | None = None) -> None:
        self.chat = FakeChat(FakeCompletions(payloads, errors))


class RateLimitError(Exception):
    """Name-based retryable error (no status_code attribute)."""


class FatalAPIError(Exception):
    status_code = 400


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_extract_json() -> None:
    ok("plain json", extract_json('{"a": 1}') == {"a": 1})
    ok("fenced json", extract_json('```json\n{"a": 1}\n```') == {"a": 1})
    ok("fenced no-lang", extract_json('```\n{"a": 1}\n```') == {"a": 1})
    ok("surrounded by prose", extract_json('Here you go: {"a": 1} done') == {"a": 1})
    try:
        extract_json("no json at all")
    except APIError:
        ok("garbage raises APIError", True)
    else:
        ok("garbage raises APIError", False, "(no exception)")
    try:
        extract_json("   ")
    except APIError:
        ok("empty raises APIError", True)
    else:
        ok("empty raises APIError", False, "(no exception)")


def test_split_chunks() -> None:
    ok("short text unchanged", split_chunks("hello", 100) == ["hello"])
    chunks = split_chunks("a" * 250, 100)
    ok("huge paragraph split", len(chunks) == 3 and all(len(c) <= 100 for c in chunks))
    text = "\n\n".join(f"para {i} " + "x" * 30 for i in range(20))
    chunks = split_chunks(text, 200)
    ok(
        "paragraphs kept whole",
        len(chunks) > 1 and all(len(c) <= 200 for c in chunks),
        str([len(c) for c in chunks]),
    )
    ok("chunks recombine", "".join(chunks).replace("\n\n", "") == text.replace("\n\n", ""))


def test_load_text(tmp: Path) -> None:
    good = tmp / "doc.txt"
    good.write_text("hello world", encoding="utf-8")
    ok("reads txt", load_text(good) == "hello world")

    try:
        load_text(tmp / "missing.txt")
    except InputError:
        ok("missing file raises", True)
    else:
        ok("missing file raises", False)

    bad = tmp / "doc.csv"
    bad.write_text("a,b", encoding="utf-8")
    try:
        load_text(bad)
    except InputError:
        ok("unsupported suffix raises", True)
    else:
        ok("unsupported suffix raises", False)

    empty = tmp / "empty.txt"
    empty.write_text("   \n  ", encoding="utf-8")
    try:
        load_text(empty)
    except InputError:
        ok("empty file raises", True)
    else:
        ok("empty file raises", False)


def test_iter_input_files(tmp: Path) -> None:
    sub = tmp / "batch"
    sub.mkdir()
    (sub / "a.txt").write_text("a", encoding="utf-8")
    (sub / "b.pdf").write_bytes(b"%PDF-1.4")
    (sub / "c.csv").write_text("c", encoding="utf-8")
    files = iter_input_files(sub)
    ok("dir collects supported files", [f.name for f in files] == ["a.txt", "b.pdf"])
    ok("single file returned", [f.name for f in iter_input_files(sub / "a.txt")] == ["a.txt"])
    try:
        iter_input_files(tmp / "nope.txt")
    except InputError:
        ok("missing path raises", True)
    else:
        ok("missing path raises", False)


def test_summarize_ok() -> None:
    payload = json.dumps(
        {"title": "T", "summary": "S", "key_points": ["p1"], "keywords": ["k"]}
    )
    client = FakeClient([payload, payload])
    result = summarize("some text", source="x.txt", client=client, fields=["title", "summary"])
    ok("returns Summary", isinstance(result, Summary))
    ok("source kept", result.source == "x.txt")
    ok("fields filled", result.fields.get("title") == "T" and result.fields.get("summary") == "S")
    ok("unrequested fields dropped", "keywords" not in result.fields)
    ok("one api call on success", client.chat.completions.calls == 1)


def test_summarize_retries() -> None:
    payload = json.dumps({"title": "T", "summary": "S"})
    client = FakeClient(
        [payload], errors=[RateLimitError("429"), RateLimitError("429")]
    )
    with mock.patch("docsum.time.sleep"):
        result = summarize("text", client=client, retry_delay=0)
    ok("retries transient errors", client.chat.completions.calls == 3, str(client.chat.completions.calls))
    ok("eventually succeeds", result.fields.get("title") == "T")


def test_summarize_fatal() -> None:
    client = FakeClient([], errors=[FatalAPIError("bad request")])
    try:
        summarize("text", client=client)
    except APIError:
        ok("fatal error not retried", client.chat.completions.calls == 1)
    else:
        ok("fatal error not retried", False, "(no exception)")


def test_summarize_no_json() -> None:
    client = FakeClient(["sorry, I cannot help"])
    try:
        summarize("text", client=client)
    except APIError:
        ok("non-json response raises APIError", True)
    else:
        ok("non-json response raises APIError", False)


def test_summarize_missing_key() -> None:
    with mock.patch.dict("os.environ", {}, clear=True):
        try:
            summarize("text", client=None)
        except APIError as exc:
            ok("missing API key raises APIError", "OPENAI_API_KEY" in str(exc))
        else:
            ok("missing API key raises APIError", False)


def test_cli() -> None:
    ok("fields parsed", parse_fields("title, summary") == ["title", "summary"])
    msgs = build_messages("doc text", ["title"])
    ok("system prompt lists fields", "title" in msgs[0]["content"])
    ok("user message is the text", msgs[1]["content"] == "doc text")

    with mock.patch("docsum.summarize") as fake:
        fake.return_value = Summary(
            source="d.txt",
            fields={"title": "T", "summary": "S"},
        )
        code = docsum.main(["nonexistent-unique-name.txt"])
    ok("missing input exits 1", code == 1)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "in.txt"
        path.write_text("text", encoding="utf-8")
        with mock.patch("docsum.summarize") as fake:
            fake.return_value = Summary(source=str(path), fields={"title": "T"})
            code = docsum.main([str(path)])
        ok("success exits 0", code == 0)


def test_summary_rendering() -> None:
    s = Summary(source="x", fields={"title": "My Title", "summary": "Body.",
                                     "key_points": ["a", "b"], "keywords": ["k1"]})
    text = s.as_text()
    ok("text render has title", "MY TITLE" in text)
    ok("text render has bullets", "- a" in text and "- b" in text)
    ok("text render has keywords", "Keywords: k1" in text)
    d = s.as_dict()
    ok("dict has source", d["source"] == "x" and d["title"] == "My Title")


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_extract_json()
        test_split_chunks()
        test_load_text(tmp)
        test_iter_input_files(tmp)
    test_summarize_ok()
    test_summarize_retries()
    test_summarize_fatal()
    test_summarize_no_json()
    test_summarize_missing_key()
    test_cli()
    test_summary_rendering()

    print()
    if FAILED:
        print(f"{FAILED} TEST(S) FAILED")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
