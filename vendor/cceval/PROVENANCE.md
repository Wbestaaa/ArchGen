# CrossCodeEval evaluator provenance

This directory vendors only the evaluator sources needed by ArchGen from
[`amazon-science/cceval`](https://github.com/amazon-science/cceval) at commit
`40c68d2b7ca2a8eae95d901ac80e6a540a84a53d` (2023-12-19).

The files below are byte-for-byte copies from that commit:

| Vendored path | Upstream path | SHA-256 |
|---|---|---|
| `upstream/scripts/eval_utils.py` | `scripts/eval_utils.py` | `d0df8b896fa488daff7ae95a95c9a9ceadeabd2657c246d3c204c3ebfc3d36fe` |
| `upstream/scripts/eval_metric.py` | `scripts/eval_metric.py` | `fe1f6ad4fa11a10f062fad4bd97f372909ea2c12a8f2d016c0bb03684b8e3492` |
| `upstream/scripts/keywords/keywordlist.py` | `scripts/keywords/keywordlist.py` | `5a43ad85db7b7e5476a3bac6ae6d3b6e22d60076b3f37899aa125d254982679d` |
| `upstream/scripts/keywords/java.txt` | `scripts/keywords/java.txt` | `0a5a99917932b19036c7cc1916018df545da849adde6397a3117e7a2d384d982` |
| `LICENSE` | `LICENSE` | `09e8a9bcec8067104652c168685ab0931e7868f9c8284b66f5ae6edae5f1130b` |
| `NOTICE` | `NOTICE` | `d4290ed64c2edd0fce1d84e3f9dfb2881240fe534def76b8cd29ed6af683e287` |

The repository archive checksum recorded in `third_party.lock.json` is
`a035c7ad374a2a32e7fb1bc59b3fc8b0e0726b2e82924a71bb8751a7eb787cd0`,
computed with `git archive --format=tar <commit> | sha256sum`.

`src/archgen/_vendor/cceval/core.py` is the executable, dependency-trimmed
subset. It preserves the evaluator transformations and scoring formulas while
removing model-generation utilities and heavyweight imports (`torch`, NLTK,
SacreBLEU, and `timeout-decorator`) that are irrelevant to evaluation. Every
formal evaluator call goes through that module. Its reviewed SHA-256 is
`54b273bc35b6bcd54b6bc4404776611dfd833a2bc59b859d8af8e9e3e6f15df7`.
The wrapper verifies this hash and every exact-source hash before scoring;
missing or changed files fail closed. Regression tests independently
load the unmodified snapshot above and compare it sample-by-sample with the
ArchGen wrapper, including a real Tree-sitter Python parse.

License: Apache-2.0. The upstream `LICENSE` and `NOTICE` are retained here.
