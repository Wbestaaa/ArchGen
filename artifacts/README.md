# Artifact schemas

This directory defines the trusted interchange formats used by formal
baseline preparation. Only schemas and documentation are version-controlled;
generated task artifacts remain local and are ignored by Git.

`baselines/` contains JSON Schemas for ReACC score/result packs, InferCom
draft and summary packs, ArchGen scope replay, conversion receipts, producer
receipts, and immutable artifact-lock manifests. Passing JSON Schema
validation is necessary but not sufficient: the Python loaders additionally
verify ordering, task/view identity, hashes, finite scores, exact coverage,
and cross-file provenance.

Do not place paper results here. Runtime outputs belong in `runs/`, and formal
external baseline products should use the paths declared by the selected
experiment configuration.
