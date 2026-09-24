# Jev OCR Demo

A small end-to-end example of using **[Jev](https://typesafe.ai)**, TypeSafe's fast "System One" model, to classify documents.

Jev takes text or JSON, not images, so the pipeline runs in two steps:

```
upload (PDF / image) ──► Tesseract OCR ──► text ──► Jev (typesafe-sdk) ──► typed answers ──► web UI
```

Jev is asked three typed questions about the OCR text in one `system_one` call:

| Question        | Jev primitive | What you get back                                             |
|-----------------|---------------|---------------------------------------------------------------|
| `document_type` | `Choice`      | Winning label, confidence, and a probability for every label |
| `contains_pii`  | `Noul`        | Probability that the document has personal information     |
| `urgency`       | `Score`       | Expected score from 0 to 2 against a rubric               |

You can edit the category list in the UI. Each line is `label: description`.

## Project layout

```
app/ocr.py          step 1: PDF/image -> text (pypdfium2 renders PDF pages at 300 DPI, Tesseract reads them)
app/classifier.py   step 2: text -> Jev questions -> answers (falls back to a keyword mock without an API key)
app/main.py         FastAPI: GET / (UI), GET /api/config, POST /api/process
app/static/         single-page upload UI
samples/            synthetic invoice / resume / letter to try (regenerate with python samples/make_samples.py)
tests/              pipeline tests, including one against a fake TypeSafe server
```

## Run it

### Locally

You need Python 3.10+ and the Tesseract binary (`brew install tesseract` or `apt install tesseract-ocr`).

```bash
pip install -r requirements.txt
export TYPESAFE_API_KEY=...        # optional: without it the app runs in clearly-labelled mock mode
uvicorn app.main:app --reload
```

Open http://localhost:8000, drop a file in (or use one from `samples/`), and click **OCR + classify**.

### With Docker

```bash
docker build -t jev-ocr-demo .
docker run -p 8000:8000 -e TYPESAFE_API_KEY=$TYPESAFE_API_KEY jev-ocr-demo
```

### API

```bash
curl -F file=@samples/invoice.png http://localhost:8000/api/process
# optional custom labels:
curl -F file=@samples/invoice.png \
     -F 'categories={"invoice":"a bill","receipt":"proof of payment","other":""}' \
     http://localhost:8000/api/process
```

## Configuration

| Env var                  | Default                   | Purpose                  |
|--------------------------|---------------------------|--------------------------|
| `TYPESAFE_API_KEY`       | none (mock mode)          | Enables real Jev calls   |
| `TYPESAFE_DEFAULT_MODEL` | `jev-latest`              | Model to call            |
| `TYPESAFE_BASE_URL`      | `https://api.typesafe.ai` | API root                 |
| `TESSERACT_CMD`          | auto-detected             | Full path to `tesseract` if it is not on PATH |

## Tests

```bash
pip install pytest httpx
python -m pytest -q
```
