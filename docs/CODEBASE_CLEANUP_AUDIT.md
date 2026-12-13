# Codebase Cleanup Audit — Stage 3.2

## Scope

The audit covered the RAG v2 design and reports, the benchmark evaluator and
configuration, the retrieval engine, the SQLite and vector-index integration,
application entry points and service modules, tests, benchmark artifact
inventory, and current Git state. `requirements.txt` contains no dedicated
static linter. Ruff, pyflakes, pylint, and mypy are not installed in the
verification environment. The repository has no `AGENTS.md` cleanup rules.

The application surface includes `mikoni.py`, `mikoni_ui.py`,
`mikoni_services.py`, `mikoni_audio.py`, `mikoni_config.py`, and
`mikoni_paths.py`; retrieval and persistence include `mikoni_retrieval.py`,
`mikoni_sqlite.py`, `mikoni_vector_index.py`, `mikoni_memory.py`,
`mikoni_memory_writer.py`, and `mikoni_obsidian.py`; legacy migration is
isolated in `mikoni_legacy_import.py`. These areas have runtime, persistence,
or compatibility effects, so changes require direct behavioral evidence.

## Classification

| Category | Audit finding | Action |
|---|---|---|
| A — safe and isolated | No high-confidence dead helper or import was identified that could be removed without a broader static-analysis or call-graph check. | No production-code cleanup was justified. A standalone, development-only `analyze_errors.py` was added for the requested diagnostics; it does not alter retrieval defaults or the application call path. |
| B — behavior or architecture risk | Retrieval ranking, query routing, SQLite schema/indexing, Chroma configuration, vector calibration, memory writes, legacy import, config/path resolution, and UI/voice integration are behaviorful or have compatibility consequences. | Preserve; propose any future refactor separately with targeted tests and explicit baseline equivalence. |
| C — protected artifacts | Benchmark datasets, relevance labels, saved v1/v2 results, preliminary experiment directories, manifests, and production stores are evidence or user data. | Preserve; no cleanup or migration. New baseline/diagnostic outputs use separate names. |

The development-only analyzer reuses benchmark setup helpers, uses a temporary
SQLite repository and ephemeral Chroma client, and asserts exact equality
against the saved pre-refactor development rankings and core metrics. It
reports channel ranks and distances without copying document text. Its output
is an additional diagnostic artifact rather than a production retrieval
refactor.

## Verification evidence

- Before the diagnostic addition, the full suite passed: **188 passed, 1
  skipped**.
- The fixed benchmark authoring check passed.
- The new analyzer ran against all 24 development queries and asserted
  identical P@5, Recall@5, MRR@5 and ordered rankings versus its pre-refactor
  baseline.
- A separate post-change development baseline at
  `benchmarks/advanced_rag_v2/results/baseline_development_stage3_2_post.json`
  matches the pre-change baseline on those metrics and all 24 ordered
  top-five rankings.
- Post-change checks passed: **188 passed, 1 skipped**, fixed dataset check,
  26 Python sources compiled in memory, 39 benchmark JSON files parsed, and
  `git diff --check`.
- No saved datasets, labels, prior result files, v1 behavior, SQLite schema,
  Chroma persistence, Vault/Obsidian data, voice loop, or legacy migration
  code was changed.

No cleanup deletion or production refactor is recommended from this pass.
If a future audit adds a linter or call-graph tooling, review its findings
against the same preservation constraints before applying changes.
