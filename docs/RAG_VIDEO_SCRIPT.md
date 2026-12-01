# Video demonstration script (about 2 minutes)

No recording has been supplied, so this document does not include a video link.

## Before recording

1. Set `GROQ_API_KEY` for the current PowerShell session.
2. Build the Markdown corpus and prepare its isolated database/index using the README commands: dataset script, `--index`, then `--calibrate`.
3. Run `python .\mikoni_rag_eval.py --k 5` and have its JSON output ready to show.
4. Launch `python .\mikoni.py`; open **Open Knowledge Assistant**.

## Narration and screen sequence

**0:00–0:15 — Project and problem.** “Mikoni Knowledge Assistant is a local hybrid RAG demo for cybersecurity and networking. It searches course notes before asking the language model to answer, so we can inspect the evidence.”

**0:15–0:35 — Dataset.** Show `data/rag_demo/vault` and one Markdown file with frontmatter, sections, and references. “The demo corpus contains 30 structured notes. Each one is parsed, chunked, and indexed with the project's existing document pipeline.”

**0:35–0:55 — Local index.** Show successful `--check`, then a prepared `--index` summary and calibration output. Point to the SQLite counts, Chroma collection count, embedding model, and calibrated cosine-distance threshold. “The demo data lives in its own directory; the voice-memory store is not used for this corpus.”

**0:55–1:30 — Question and answer.** In the GUI ask: “How does SSH protect a remote session, and how is that different from Telnet?” Show the processing state, answer, `[S#]` citation, relative path, excerpt, and distance. “These are the passages that were actually included in the LLM context.”

**1:30–1:45 — Abstention.** Ask a question outside the corpus, such as “What is the current weather on Mars?” Show that the UI reports insufficient local context and that no answer-generation call is made.

**1:45–2:00 — Evaluation and limits.** Show `mikoni_rag_eval.py` output. “The labeled set reports Recall@K, Precision@K, and MRR@K. It is a small synthetic regression set, not a broad accuracy claim.”

## Recording notes

Use a fresh run with the model already downloaded to avoid long setup delays. Do not show the API key or unrelated personal memory. If a public recording is later supplied, add its real URL here.
