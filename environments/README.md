# Isolated producer environments

These directories specify reviewed environments for baseline preparation that
must not run inside the main ArchGen experiment process.

| Directory | Role | Fidelity status |
|---|---|---|
| `reacc-producer/` | GPU FAISS and BEIR/Elasticsearch ReACC producer contract, lock template, and audit procedure. | The shipped template is intentionally unreviewed and cannot authorize formal output. |
| `infercom-summary/` | Pickle-free strict-JSON InferCom summary producer with exact dependency and model identity contracts. | The local Transformers backend is adapted; upstream remains blocked without the authors' checkpoint identity. |

Each environment README defines its inputs, outputs, dependency identity,
network/filesystem isolation assumptions, and receipt requirements. The main
runner consumes only validated UTF-8 JSON plus checksums and receipts; it does
not import these producer runtimes.
