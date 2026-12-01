# RAG Verification Report

## Checks performed in this workspace

- The corpus build script ran successfully in a process-scoped PowerShell execution-policy bypass and generated 30 Markdown notes under `data/rag_demo/vault`.
- The generated file listing was checked and includes networking, monitoring, cybersecurity, and cryptography topics.
- The project adds offline unit tests for prompt-context handoff, source metadata, empty-context abstention, blank questions, and empty LLM responses, plus a dataset structure/count check.

## Checks not run

The Python test suite and application cannot be run in the current environment. The project's `.venv\Scripts\python.exe` launcher exits before starting Python with `No Python at 'C:\Users\Acer\AppData\Local\Programs\Python\Python312\python.exe'`; no `python`, `py`, or `pwsh` executable was available through `Get-Command` (PowerShell itself was available). Therefore pytest, Python syntax/import checks, indexing, calibration, GUI behavior, embedding execution, Chroma population, and live Groq generation remain unverified here. No evaluation metrics are reported.

After installing/repairing Python and dependencies, run:

```powershell
python -m pytest -q
python .\mikoni_rag_demo.py --check
python .\mikoni_rag_demo.py --index
python .\mikoni_rag_demo.py --calibrate
python .\mikoni_rag_eval.py --k 5
```

Record the resulting evaluation JSON and any environment/model versions before making claims about retrieval quality.
