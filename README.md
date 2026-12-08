# docsum

AI-powered document summarization for `.txt`, `.md` and `.pdf` files using the OpenAI API.

Give it a document, get back a structured JSON summary: title, a short abstract,
key points and keywords. Built for reliability: retries with exponential backoff,
rate-limit handling, tolerant JSON parsing and clear exit codes for scripting.

## Features

- **Extracts text** from plain text, Markdown and PDF files
- **Structured output** — title, summary, key points, keywords (configurable)
- **Long documents** — automatically split into chunks at paragraph boundaries
- **Robust** — retries on 429/5xx/timeouts, handles fenced or prose-wrapped JSON
- **Batch mode** — summarize a whole directory to JSONL
- **Scriptable** — exit codes: `0` success, `1` input error, `2` API failure
- **Offline tests** — 36 unit tests, no API key or network needed

## Setup

```bash
git clone https://github.com/ZapHab/docsum.git
cd docsum
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..." # Windows: setx OPENAI_API_KEY "sk-..."
```

## Usage

```bash
# Summarize one file (JSON to stdout)
python docsum.py report.pdf

# Human-readable output with selected fields
python docsum.py notes.txt --fields title,summary --format text

# Write the result to a file
python docsum.py report.pdf --out summary.json

# Summarize every supported file in a directory
python docsum.py docs/ --batch --out summaries.txt --format text

# Use another model
python docsum.py report.pdf --model gpt-4o
```

Example output:

```json
{
  "source": "report.pdf",
  "title": "Q4 Revenue Analysis",
  "summary": "Revenue grew 18% quarter over quarter, driven by ...",
  "key_points": ["Revenue up 18% QoQ", "Churn down to 2.1%", "..."],
  "keywords": ["revenue", "growth", "churn", "q4"]
}
```

## Exit codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Input error (missing/empty/unsupported file) |
| 2 | API failure (bad key, network, invalid model response) |

## Tests

```bash
python test_docsum.py
```

All tests run offline — API calls are mocked.

## Tech stack

- Python 3.10+
- [openai](https://pypi.org/project/openai/) — official API client
- [pypdf](https://pypi.org/project/pypdf/) — PDF text extraction
- `unittest` + `unittest.mock` — tests (no extra dependencies)

## Project structure

```
docsum/
├── docsum.py          # CLI + summarization logic
├── test_docsum.py     # offline unit tests
├── requirements.txt
└── README.md
```

## License

MIT
