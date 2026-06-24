# Job Listing Analyzer

A LangChain-based tool for scraping job listings, extracting structured data via LLM, and comparing requirements against a resume using RAG (retrieval-augmented generation) with semantic similarity. Supports Google Gemini and Anthropic Claude as interchangeable backends — can run both in parallel for comparison.

Built as a portfolio project to demonstrate LangChain, RAG, and structured extraction patterns commonly requested in ML/data science job postings.

## Motivation

I was tracking ~300+ job listings across spreadsheets and PDFs by hand. Most of the work is repetitive: pull up listing, read through requirements, mentally compare against resume, decide which resume version to send. This automates that pipeline end-to-end and gives me a reason to learn LangChain in the process.

The matching step uses a vector store (ChromaDB with sentence-transformers embeddings) to do semantic comparison between each listed requirement and chunks of the resume. This is more useful than keyword matching — "experience with large-scale data processing" should match against Spark/distributed computing work even if the exact phrase doesn't appear.

## How it works

```
URL  →  Scraper (BS4/Playwright)  →  LLM extraction (structured JSON)  →  PostgreSQL
                                                                              |
Resume PDF  →  chunk + embed (sentence-transformers)  →  ChromaDB  ←─────────┘
                                                            |
                                         semantic scoring per requirement
                                                            |
                                                   LLM recommendation
                                           (which resume version, what to emphasize,
                                            gap strategy, cover letter angle)
```

The extraction step uses LangChain's `PydanticOutputParser` to get the LLM to return validated JSON matching a schema (title, company, salary range, location, work mode, requirements list, preferred qualifications, deadline, job ID). The matching step queries the vector store for each requirement independently, classifies matches as strong/partial/gap based on embedding distance, and computes a weighted fit score (80% required quals, 20% preferred).

Two LLM providers are supported through a provider abstraction layer:
- **Google Gemini** (default) — free tier, no credit card needed
- **Anthropic Claude** — requires API credits

The UI has a "Both" mode that runs extraction and recommendation through each provider in parallel and displays results side-by-side. Useful for seeing where the models disagree on how to parse ambiguous listings.

## Project structure

```
├── src/
│   ├── llm_provider.py          # Provider abstraction (Gemini / Claude)
│   ├── scraper/
│   │   ├── scraper.py           # URL → raw text, BS4 with Playwright fallback
│   │   └── parsers.py           # Site-specific helpers (LinkedIn, Indeed, Greenhouse)
│   ├── extractor/
│   │   ├── extract.py           # LangChain extraction chain, dual-provider support
│   │   └── schemas.py           # Pydantic models (JobListing, MatchResult)
│   ├── database/
│   │   ├── models.py            # SQLAlchemy ORM
│   │   ├── connection.py        # Engine/session setup
│   │   ├── queries.py           # CRUD operations
│   │   └── init.sql             # Schema with indexes
│   ├── matcher/
│   │   ├── embedder.py          # Resume PDF → chunked ChromaDB embeddings
│   │   ├── scorer.py            # Per-requirement semantic matching + fit score
│   │   └── recommender.py       # LLM gap analysis, resume version recommendation
│   ├── app.py                   # Streamlit UI (provider toggle, side-by-side compare)
│   └── cli.py                   # Command-line interface
├── data/
│   └── sample_listings/         # Cached HTML for testing without scraping
├── tests/
├── docker-compose.yml           # PostgreSQL + app + MLflow
├── Dockerfile
└── requirements.txt
```

## Setup

### Requirements

- Docker and docker-compose
- At least one API key:
  - Gemini (free): get one at https://aistudio.google.com/apikey
  - Claude (optional): requires credits at https://console.anthropic.com/

### Running

Docker image needs to be active first before composing.

```bash
cp .env.example .env
# edit .env — at minimum add GOOGLE_API_KEY

# put your resume here
cp /path/to/resume.pdf data/resume.pdf

docker-compose up --build
# app at localhost:8501, MLflow at localhost:5001
```

For local dev without Docker (still need Docker for PostgreSQL):

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
docker-compose up -d db
# set POSTGRES_HOST=localhost in .env
streamlit run src/app.py
```

### CLI

```bash
# extract with Gemini (default)
python -m src.extractor.extract "https://careers.example.com/job/12345"

# extract with Claude
python -m src.extractor.extract "https://careers.example.com/job/12345" claude

# run both and compare
python -m src.extractor.extract "https://careers.example.com/job/12345" both

# full pipeline with resume matching
python -m src.cli "https://careers.example.com/job/12345" --provider both
```

## Tech stack

| Component | Tool | Notes |
|-----------|------|-------|
| Orchestration | LangChain | PydanticOutputParser for extraction, Chroma integration for RAG |
| LLM (default) | Google Gemini | Free tier via `langchain-google-genai` |
| LLM (optional) | Anthropic Claude | Via `langchain-anthropic` |
| Embeddings | sentence-transformers | all-MiniLM-L6-v2, runs locally, no API key needed |
| Vector store | ChromaDB | Persistent, local |
| Database | PostgreSQL 16 | ARRAY and JSONB columns for requirements/match data |
| ORM | SQLAlchemy | |
| Scraping | BeautifulSoup + Playwright | Playwright fallback for JS-rendered pages (Workday, Lever) |
| UI | Streamlit | |
| Containers | Docker + docker-compose | |
| Tracking | MLflow | Prompt version tracking |

## Design notes

**Provider abstraction**: `llm_provider.py` is a thin factory that returns a LangChain `BaseChatModel` for either Gemini or Claude. Everything downstream (extraction chains, recommendation prompts) just calls `get_llm(provider)` and doesn't care which backend is running. The dual-mode functions use `ThreadPoolExecutor` to run both in parallel.

**Embedding choice**: sentence-transformers rather than an API embedding model. The matching step runs many queries per listing (one per requirement), so keeping it local avoids both cost and latency. all-MiniLM-L6-v2 is ~90MB and adequate for this use case.

**Scoring thresholds**: The strong/partial/gap classification uses L2 distance thresholds tuned empirically against the sentence-transformers model. These would need recalibration if switching to a different embedding model.

**Fallback extraction**: If LangChain's output parser fails (which happens when the LLM returns slightly malformed JSON), the code falls back to a direct LLM call and manual JSON parsing. This is surprisingly common with structured extraction — the parser is strict about format, and different models have different tendencies around trailing commas, missing quotes, etc.

## Testing

```bash
pytest tests/ -v
```

Tests cover schema validation (work_mode normalization, salary string parsing), scraper text cleanup, and scoring logic. The LLM extraction and recommendation steps aren't unit-tested since they require API keys — those are validated by running the full pipeline against sample listings.

## License

MIT
