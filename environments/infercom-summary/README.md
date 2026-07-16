# InferCom summary producer environment

This directory locks the Python packages for the offline strict-JSON summary
adapter. It does **not** select or download a summary model. This implementation
is an `adapted_local_transformers` profile, not an InferCom `upstream` producer.

Adapted preparation uses three independently reviewed identities:

1. `requirements.lock` and the installed-wheel/environment proof identify the
   isolated Python environment;
2. `archgen.infercom.summary-producer-identity/v1` records the exact Python and
   package versions, adapter source checksum, model ID/revision/regular-tree
   checksum, and backend/generation configuration checksum;
3. `archgen.upstream-producer.execution-receipt/v1` independently binds the
   dependency lock, pinned InferCom checkout, input pack, command, raw output,
   and the same model/backend identity.

The adapted model must already exist as an explicitly approved, read-only local
directory. Its tree must be symlink-free, contain at least one `.safetensors`
weight, and contain none of `.pkl`, `.pickle`, `.joblib`, `.pt`, `.pth`, or
`.bin`. The adapter calls Transformers with `local_files_only=True`,
`trust_remote_code=False`, and `use_safetensors=True`.

Create a separate environment from reviewed wheels, then install an exact
ArchGen wheel without pulling the main environment dependencies:

```bash
/ABSOLUTE/CPYTHON-3.12 -m venv /ABSOLUTE/infercom-summary-env
/ABSOLUTE/infercom-summary-env/bin/python -m pip install \
  -r environments/infercom-summary/requirements.lock
/ABSOLUTE/infercom-summary-env/bin/python -m pip install --no-deps \
  /ABSOLUTE/REVIEWED/archgen_experiments-0.1.0-py3-none-any.whl
```

For an archival adapted claim, save wheel hashes, `pip freeze --all`, the Python
executable checksum, the ArchGen wheel checksum, and the container/environment
digest. Exact version pins alone are not proof of the installed bytes.

Generate an adapted identity only after the run owner has explicitly selected and
reviewed a local model:

```bash
/ABSOLUTE/infercom-summary-env/bin/python \
  -m archgen.infercom_summary_producer identity \
  --profile adapted_local_transformers \
  --dependency-lock /ABSOLUTE/REVIEWED/requirements.lock \
  --model-root /ABSOLUTE/READONLY/MODEL \
  --model-id '<reviewed-model-id>' \
  --model-revision '<reviewed-model-revision>' \
  --device cuda:0 --torch-dtype bfloat16 \
  --output /ABSOLUTE/REVIEWED/infercom-summary-identity.json \
  --no-api
```

No command in this directory downloads or chooses a model. The fixture profile
uses a fixed hash summarizer and accepts only `mode=fixture` input packs.

The pinned upstream code names only the authors' private
`/data1/dengle/llama3-8b-instruct` path and publishes no checkpoint revision or
checksum. Therefore `upstream_author_checkpoint` intentionally fails closed.
True upstream summary fidelity requires the authors' checkpoint plus independently
verifiable revision/checksum and environment proof; an arbitrary local model or
this adapted backend must never be relabelled as upstream.
