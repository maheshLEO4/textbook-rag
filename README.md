# Agentic Textbook Assistant

A local textbook question-answering app built with Python and Streamlit. Upload text-based PDF textbooks, ask questions about their contents, and get answers grounded in retrieved passages with citations to the PDF pages. A LangGraph workflow exposes six user-controlled tools for search, comparisons, query rewriting, verification, topic summaries, and quizzes.

The app uses:

- **Streamlit** for the web interface and PDF viewer.
- **PyMuPDF** to extract text and render PDF pages.
- **all-MiniLM-L6-v2** through Sentence Transformers to create embeddings.
- **ChromaDB** to store and search textbook chunks locally.
- **BM25** for keyword retrieval, combined with semantic retrieval.
- **Groq** to generate answers from the retrieved evidence.
- **LangChain and LangGraph** for permission-limited tools and workflow orchestration.

Scanned/image-only PDFs are not supported. Use PDFs with selectable text.

## Requirements

- Windows and PowerShell (commands below use PowerShell syntax).
- Python 3.12. The setup commands use the Windows Python launcher (`py`).
- A Groq API key.
- Internet access for Groq requests and the initial download of the embedding model.

## Installation and setup

Open PowerShell in the project directory:

```powershell
cd "C:\path\to\textbook-rag"
```

Create and activate a virtual environment, then install dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell prevents activation because script execution is disabled, you can invoke the environment's Python directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a `.env` file from the example:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and replace `your_actual_api_key` with your Groq API key. Keep this key private; do not commit it or share it.

## Run the app

With the virtual environment active, start Streamlit:

```powershell
streamlit run app.py
```

Streamlit prints a local URL in the terminal and usually opens it in your browser. Stop the app with `Ctrl+C` in the terminal.

The embedding model loads when the app starts, rather than waiting for the first question. The first startup may take longer while the model is downloaded or loaded; after that, it remains cached for the lifetime of the app process.

## Deploy with Docker

Build and run the image from the project directory. Make sure `.env` contains a valid `GROQ_API_KEY`.

```powershell
docker build -t textbook-rag .
docker run --name textbook-rag --restart unless-stopped -p 8501:8501 --env-file .env `
  -v textbook-rag-data:/app/data `
  -v textbook-rag-books:/app/static/books `
  -v textbook-rag-models:/home/appuser/.cache/huggingface `
  -v textbook-rag-logs:/app/logs `
  textbook-rag
```

Open `http://localhost:8501`. The named volumes preserve the ChromaDB data, uploaded PDFs, model cache, and logs when the container is replaced. The image does not include `.env`, local data, uploaded PDFs, or logs; pass secrets at runtime rather than baking them into the image. Stop the container with `docker stop textbook-rag`.

## Deploy to Streamlit Community Cloud

Community Cloud deploys the Python app from a GitHub repository; it does not use the Dockerfile. Push the project to GitHub, create an app in Streamlit Community Cloud, select the repository and branch, and set the main file to `app.py`. Choose Python 3.12 in the app's advanced settings. Cloud installs dependencies from `requirements.txt`.

In the app's **Secrets** settings, add the Groq key as a root-level secret:

```toml
GROQ_API_KEY = "your_actual_api_key"
```

Streamlit exposes root-level secrets as environment variables, which is how this app reads its configuration. Do not commit `.env` or `.streamlit/secrets.toml`.

### Deployment limitations

This app currently stores its catalog and ChromaDB under `data/` and uploaded PDFs under `static/books/` on the app's local filesystem. Treat that storage as non-durable on hosted platforms; use persistent external storage if indexed books must survive rebuilds or restarts. Since `static/books/` is enabled for static serving and the app has no user authentication or per-user data isolation, deploy only with PDFs that are safe to make publicly accessible. This setup is appropriate for a demo, not a private multi-user production service without additional storage, access control, and isolation.

## Use the app

1. In the **Books** sidebar, upload one or more text-based PDF textbooks.
2. Click **Index uploaded PDFs** and wait for indexing to finish.
3. Select the books to search. Newly indexed books are selected by default.
4. Ask a question in the chat box.
5. Review the answer and its cited sources. Expand a source to see its passage and section, then choose **Open page** to view the corresponding PDF page.

The **Agent Tools** section in the sidebar lets you enable or disable each tool for the current session. All tools are enabled initially. Use **Enable All** or **Disable All** to change the set quickly; the backend independently checks permissions before dispatching a tool. The assistant responds conversationally to greetings, capability questions, and casual chat without searching textbooks. For other requests, the LLM chooses whether an enabled tool is needed; textbook questions use retrieval, and study tasks use their matching specialized tools.

The **Agent Activity** panel reports tool and retrieval statuses, call counts, and request timing. The expandable run status also shows completed workflow details, including the rewritten query when follow-up rewriting is used. Topic summaries retrieve relevant passages from the selected books and do not depend on section headings. Select a tool-specific operation in your question, for example “Summarize deadlocks,” “Verify this claim,” or “Generate 5 easy MCQs about scheduling.”

System prompts and reusable task instructions are centralized in `rag/prompts.py`.

The PDF viewer also supports previous/next navigation, direct page selection, zoom, and height controls. The app displays physical PDF page numbers, which may differ from printed page numbers in the book.

Use **Manage books** in the sidebar to delete an indexed book and its stored chunks. Chat history is kept in Streamlit session state and is not a permanent conversation archive.

## How it works

### PDF processing and chunking

- The app extracts text and layout information from the PDF.
- It uses the PDF outline for headings when available; otherwise, it applies font-size, bold-text, and numbering heuristics.
- Text is grouped into sections and split into page-aware chunks. Chunks do not cross section boundaries; very small sections may be combined with the following section.
- Large paragraphs are split recursively at sentence, clause, and word boundaries.
- Chunk text, section path, and PDF page range are stored in ChromaDB. Section information is also included when generating embeddings.

### Retrieval and answers

- Dense semantic search uses the configured embedding model.
- BM25 keyword search runs over the same chunks, including section titles.
- By default, Reciprocal Rank Fusion combines the two result lists.
- Follow-up questions use up to the six most recent chat messages (up to 1,200 characters each) to provide conversational context for retrieval and answer generation. History helps resolve references; factual claims must still be supported by passages retrieved for the current question.
- A distance threshold checks that retrieved evidence is sufficiently related to the question. If a textbook answer lacks sufficient evidence, the app declines to answer from general knowledge.
- Groq generates textbook answers using only the selected evidence. Citation markers are checked against the retrieved source IDs before the answer is displayed; conversational replies do not require textbook citations.
- Topic summaries use retrieved passages as their only factual evidence. Quiz and verification results validate every returned source ID against current-request sources.

Recent chat messages are sent to Groq along with the current question and retrieved passages when relevant. History and tool selections are kept in Streamlit session state and are not permanent records.

### PDF citations

Uploaded PDFs are saved under `static\books\` and served by Streamlit. Source page references use physical PDF pages, and the viewer opens the cited page in the app.

## Configuration

The app reads settings from `.env`. All settings have defaults, but you need to set `GROQ_API_KEY` to generate answers.

| Variable | Default | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | *(unset)* | API key used for Groq answer generation. |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq chat model. |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers model used for embeddings. |
| `TOP_K` | `6` | Maximum number of ranked chunks considered for the answer. |
| `MAX_DISTANCE` | `0.45` | Maximum dense cosine distance allowed by the evidence check. |
| `HYBRID` | `true` | Set to `false` to use semantic retrieval without BM25 fusion. |
| `DENSE_CANDIDATES` | `20` | Dense candidates retrieved before fusion when hybrid search is enabled. |
| `BM25_CANDIDATES` | `20` | BM25 candidates retrieved before fusion. |
| `RRF_K` | `60` | Rank-fusion smoothing constant. |
| `BM25_DISTANCE_MARGIN` | `0.10` | Additional distance allowance for chunks matched by BM25. |
| `CHUNK_WORDS` | `350` | Target maximum chunk size in words. |
| `CHUNK_OVERLAP` | `60` | Word overlap carried between packed chunks. |
| `MIN_CHUNK_WORDS` | `80` | Minimum chunk size before small chunks are merged. |
| `MIN_PAGE_CHARS` | `40` | Selectable-text threshold used to count a page as empty. |

These are advanced tuning options; the defaults are suitable for trying the app.

## Local data

- `data\catalog.json` stores the indexed-book catalog.
- `data\chroma\` stores the persistent ChromaDB collection.
- `static\books\` stores uploaded PDFs used by the viewer.

These directories are created automatically when the app starts. Deleting a book through **Manage books** removes its catalog entry, PDF, and vector records.

## Re-indexing after chunking changes

If you update the chunking or indexing logic, existing indexed chunks are not rebuilt automatically. Delete the affected books using **Manage books**, then upload and index them again.

## Troubleshooting

- **`GROQ_API_KEY is not set`:** Add a valid `GROQ_API_KEY` value to `.env`, then restart Streamlit.
- **PDF is rejected as scanned or has no extracted text:** The app requires selectable text; OCR/image-only PDFs are not supported.
- **The first indexing run is slow or fails while loading embeddings:** The embedding model may need to download. Check internet access and try again.
- **No supported evidence is found:** Confirm the intended books are selected and try a question about content that appears in them. The app intentionally refuses unsupported questions.
- **A citation page looks different from the printed page number:** Citations point to physical PDF pages.
- **Import or command not found errors:** Confirm the virtual environment is active and install requirements with `python -m pip install -r requirements.txt`.

## Project layout

```text
app.py              Streamlit interface, chat, source display, and PDF viewer
Dockerfile          Container image for running the app with Docker
.dockerignore       Excludes local secrets and generated data from the image
rag/
  config.py         Environment settings and local storage paths
  ingest.py         PDF extraction, section detection, chunking, and indexing
  retrieval.py      Embeddings, ChromaDB, BM25, and result fusion
  answer.py         Groq answer generation and citation validation
agent/
  graph.py          LangGraph routing, bounded execution, and performance metrics
  tools.py          Six permission-guarded LangChain tools
  permissions.py    Session allowlist and backend permission checks
  state.py          Typed LangGraph state
tests/              Mocked tests for tools, permissions, routing, and retrieval filters
requirements.txt    Python dependencies
.env.example        Example environment configuration
```
