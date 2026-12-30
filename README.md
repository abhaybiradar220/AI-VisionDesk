# VisionDesk AI

Multimodal workplace safety intelligence platform combining **YOLOv8 PPE detection**, **RAG over safety manuals**, a **LangGraph + Gemini assistant**, **compliance analytics**, and **automated safety manager email alerts**.

---

## Key Features

- **PPE Detection (Images & Video):** Runs a trained YOLOv8 model (`best.pt`) to flag missing protective equipment (`no_*` classes), annotates bounding boxes, and samples video frames to avoid double-counting.
- **Knowledge Base (RAG):** Parses `PDF`, `TXT`, and `DOCX` safety manuals, chunks them, and indexes embeddings (`all-MiniLM-L6-v2`) in **ChromaDB** for semantic search.
- **Multimodal AI Assistant:** A **LangGraph** workflow combines camera findings with retrieved safety manual passages and answers via **Gemini** (`google-genai`), citing `[file #chunk]`. Falls back to raw passages if no API key is set.
- **Dashboard & PDF Reports:** Tracks scan history, compliance rate, violation breakdowns, daily trends, and user satisfaction (`logs/`), and exports **PDF compliance reports** with an AI-written summary plus CSV data.
- **Optional Accounts & Safety Manager Alerts:** Direct **guest entry** works without signing in. Users can optionally create an account (**SQLite** with salted PBKDF2-HMAC-SHA256 hashing) to save a safety manager email and send **PDF reports and annotated violation photos** via SMTP.
- **Light & Dark Mode:** Instant theme toggle in the sidebar with high-contrast layouts across all views.

---

## Architecture

```text
Image / Video ──► vision.py (YOLOv8) ──► violation summary ──┐
                                                             ├──► agent.py (LangGraph) ──► Gemini
Safety Manuals ──► documents.py ──► knowledge_base.py ───────┘
                                              │
                         storage.py (CSV) ────┴──► Dashboard + PDF Report (report.py)
                                              │
                auth.py (SQLite) + mailer.py ─┴──► Email Report + Violation Photos (SMTP)
```

## Project Structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit application (UI, Light/Dark theme, navigation, pages) |
| `vision.py` | YOLOv8 PPE detection for images and video |
| `documents.py` | Document loader, text cleaner, and chunker (`PDF`, `TXT`, `DOCX`) |
| `knowledge_base.py` | ChromaDB vector store and semantic retrieval |
| `llm.py` | Gemini API wrapper |
| `agent.py` | LangGraph agent combining vision findings and retrieved documents |
| `storage.py` | CSV persistence for scan logs and feedback |
| `report.py` | PDF compliance report generator with AI executive summary |
| `auth.py` | Optional user authentication and manager email storage (SQLite) |
| `mailer.py` | SMTP email sender for PDF reports and violation image attachments |
| `evaluate.py` | RAG retrieval accuracy check |
| `tests/test_project.py` | Offline unit tests |
| `Dockerfile` | Production CPU-only container build (port `7860`) |
| `best.pt` | Trained YOLOv8 PPE detection weights |
| `data/` | Sample safety manuals |

---

## Local Setup

```bash
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env    # Windows: copy .env.example .env
```

Edit `.env` with your keys (see below), then launch:

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---
## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | Recommended | Free API key from Google AI Studio for AI answers and report summaries |
| `GEMINI_MODEL` | Optional | Defaults to `gemini-3.8-flash` |
| `SMTP_HOST` | Optional | SMTP server (defaults to `smtp.gmail.com`) |
| `SMTP_PORT` | Optional | SMTP port (defaults to `587`) |
| `SMTP_USER` | Optional | Sender email address for alerts |
| `SMTP_PASSWORD` | Optional | Email password or Gmail 16-character App Password |
| `SMTP_FROM` | Optional | From address (defaults to `SMTP_USER`) |
| `VD_DATA_DIR` | Optional | Overrides storage location for `logs/`, `chroma_db/`, and `visiondesk.db` |

---
## Checks

```bash
pytest -q                    # Run unit tests
python evaluate.py           # Check RAG retrieval accuracy (target >= 85%)
python vision.py photo.jpg   # Quick image detection test
python agent.py              # Quick LangGraph agent test
```

## Docker Deployment (Oracle Cloud / VPS)

The container uses CPU-only PyTorch, pre-bakes `all-MiniLM-L6-v2` for fast startup, and stores all runtime data under `/home/user/app/runtime`.

```bash
docker build -t visiondesk .

docker run -d --restart unless-stopped \
  --name visiondesk \
  -p 7860:7860 \
  -e GEMINI_API_KEY="your_gemini_api_key" \
  -e GEMINI_MODEL="gemini-3.8-flash" \
  -e SMTP_USER="your_sender_email@gmail.com" \
  -e SMTP_PASSWORD="your_gmail_app_password" \
  -v $(pwd)/runtime:/home/user/app/runtime \
  visiondesk
```
Open TCP port `7860` in your cloud firewall, then visit `http://<YOUR-PUBLIC-IP>:7860`.
---
## Troubleshooting
- **`best.pt not found`:** Ensure `best.pt` is in the project root folder (track with Git LFS if pushing to GitHub).
- **`GEMINI_API_KEY not set`:** Add it to `.env` locally, or pass `-e GEMINI_API_KEY=...` to `docker run`.
- **Emails not sending:** Verify `SMTP_USER` and a valid Gmail **App Password** (regular account passwords are rejected by Gmail).
- **`libGL.so.1` error on Linux:** Install system libs (`sudo apt install libgl1 libglib2.0-0`) or use the provided `Dockerfile`.
