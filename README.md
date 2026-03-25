# NBME Pattern Retrieval API

A minimal, production-ready FastAPI backend for a Custom GPT Action named **NBME Pattern Retrieval API**.

This API lets your GPT send an NBME/Step 2 CK-style question and receive structured retrieval/comparison output.

## Files in this project

- `main.py` - FastAPI app with `/health` and `/analyze-nbme-patterns`
- `sample_corpus.json` - local mock NBME-style retrieval corpus
- `openapi.yaml` - OpenAPI 3.1 schema for GPT Actions
- `requirements.txt` - minimal dependencies
- `.gitignore` - basic Python ignores

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

## Test with curl

```bash
curl -X POST "http://localhost:8000/analyze-nbme-patterns" \
  -H "Content-Type: application/json" \
  -d '{
    "question_text": "A cirrhotic patient presents with hematemesis and hypotension. What is the next best step?",
    "answer_choices": ["PPI only", "Octreotide + antibiotics + urgent EGD", "Colonoscopy"],
    "user_explanation": "I think this is variceal bleeding.",
    "top_k": 5,
    "include_pivots": true,
    "include_same_rule_examples": true
  }'
```

## Deploy on Render

1. Push this repo to GitHub.
2. In Render, create a **New Web Service** from the repo.
3. Use these settings:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Deploy.

After deploy completes, Render will show your public URL, usually in this format:

- `https://your-service-name.onrender.com`

This is the final public URL your GPT Action will call.

## Update `openapi.yaml` after deployment

1. Open `openapi.yaml`
2. Replace:
   - `https://REPLACE-WITH-MY-RENDER-URL`
3. With your real Render URL, for example:
   - `https://your-service-name.onrender.com`

## Add schema to GPT Action editor

1. Open your custom GPT configuration.
2. Go to **Actions**.
3. Create/edit your action.
4. Paste the full contents of `openapi.yaml` into the schema box.
5. Save.

## How this connects to my custom GPT

- The **public URL** is your deployed Render API address.
- The **OpenAPI schema** (`openapi.yaml`) goes into the GPT Action schema box.
- The GPT will call `POST /analyze-nbme-patterns` when it needs retrieval/comparison support for NBME-style questions.

## Notes on retrieval design

- Current version uses local mock retrieval (`sample_corpus.json`) with simple keyword/concept overlap.
- The code in `main.py` marks where you can later swap in embedding + vector database retrieval.
- This keeps v1 easy to run now while enabling straightforward future upgrades.
