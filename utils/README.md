# External tools and models

Large checkpoints, ENRE installations and upstream baseline working trees are intentionally not committed. The runtime expects these external paths when the corresponding profile is used:

- `utils/unixcoder/`
- `utils/ReAcc/reacc-py-retriever/`
- `utils/ENRE-py/`
- `utils/ENRE-java/enre_java.jar`
- `utils/ReACC-official/`
- `utils/InferCom-official/`
- `utils/HCP-Coder/`

Install only the pinned revisions and verify them against `third_party.lock.json` and the model/tool checksums in the resolved experiment configuration. Never place credentials in these working trees.
