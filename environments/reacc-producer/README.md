# ReACC strict-JSON producer environment

This directory deliberately contains an **unreviewed, non-runnable** template,
not a claimed formal environment. `environment-lock.template.json` records the
protocol values that are already known and uses JSON `null` for every runtime
version/checksum that has not been independently built and reviewed. The
producer checks `status` first and always rejects this template with
`environment_unreviewed`; changing only that field still fails on every null.

The adapter is `scripts/reacc_upstream_producer_adapter.py`. It reads one sealed
JSON input pack, applies the pinned ReACC Python preprocessing/model semantics,
runs GPU FAISS max-8 dense retrieval and loopback BEIR/Elasticsearch BM25, and
publishes a dense/sparse strict-JSON pair atomically. It never calls a provider
or model-hub API and does not accept pickle as task/result interchange. The
official trusted, checksum-pinned
`pytorch_model.bin` is a pickle-capable Torch model format loaded only from the
reviewed local model tree; this is not a safetensors claim. The current ArchGen
environment is not the producer environment and is not silently downgraded to
one.

## Build and review the independent lock

Perform these steps in a disposable offline container or VM, not in the main
ArchGen virtual environment:

1. Materialize CPython, CUDA, GPU FAISS, BEIR 1.0.1, Elasticsearch client and
   server 7.9.1, NumPy, PyTorch, Transformers, and the old tree-sitter ABI used
   by the pinned ReACC code. Select exact mutually compatible versions by an
   actual parser/model/FAISS/Elasticsearch canary; do not infer them from this
   template.
2. Save an install lock and byte proof. For pip wheels, archive the exact wheel
   files, a `requirements.lock` containing exact versions and `--hash` entries,
   `pip freeze --all`, and `sha256sum` for every wheel and Python executable.
   For conda/system CUDA, FAISS, and Elasticsearch, archive the explicit
   package lock, package bytes/checksums, server image digest, and CUDA driver
   evidence alongside the receipt.
3. Build `parser/my-languages.so` from an explicitly pinned
   tree-sitter-python commit with the reviewed tree-sitter ABI. Record the
   grammar revision and SHA-256 of the resulting regular file.
4. Materialize `microsoft/reacc-py-retriever` revision
   `de6f2dd28daea74432154cb14d78859e4bda6198` into a read-only, symlink-free
   local tree. Verify the weight and complete-tree SHA values already recorded
   in the template; no producer command downloads a model.
5. Copy the template to a new, externally reviewed path. Fill every `null`,
   recalculate the adapter source SHA, and retain the exact seven
   distribution-to-module mappings. `beir==1.0.1` and
   `elasticsearch==7.9.1` are fixed. Dense `backend_version` must be
   `faiss-gpu-<locked-version>+indexflatip-idmap-max8`; sparse
   `backend_version` is the canonical BEIR/client/server identity already in
   the template. Set `status` to `reviewed` only after review. Never edit the
   template in place. Record the reviewed lock's own SHA-256.
6. Start the pinned Elasticsearch server only on `127.0.0.1:9200` in the
   isolated namespace. Run the adapter's `preflight` command below. Archive its
   receipt plus all environment/image proofs. A passing preflight is necessary
   but is not a substitute for those proofs.

```bash
/ABSOLUTE/REACC-ENV/bin/python \
  /ABSOLUTE/READONLY/reacc_upstream_producer_adapter.py preflight \
  --checkout /ABSOLUTE/READONLY/ReACC-official \
  --environment-lock /ABSOLUTE/REVIEWED/reacc-environment-lock.json \
  --environment-lock-sha256 '<reviewed-lock-sha256>' \
  --model-checkpoint /ABSOLUTE/READONLY/reacc-py-retriever \
  --parser-library /ABSOLUTE/READONLY/my-languages.so
```

The formal bridge command is documented in `docs/official_baselines.md`. Its
`--dependency-lock` and adapter `--environment-lock` must name the same reviewed
JSON file. The model/backend identity arguments must be copied exactly from
that lock. `--no-api` is mandatory, while filesystem/network isolation remains
the responsibility of the external orchestrator.
