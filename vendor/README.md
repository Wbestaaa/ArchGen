# Vendored source

`vendor/` contains third-party code that must be available without a network
connection during evaluation. Each vendored component must include its
upstream commit, provenance, and license.

The current component is `cceval/`, pinned to the official CrossCodeEval
evaluator revision declared in `third_party.lock.json`. ArchGen calls its
statement processing, comment removal, edit similarity, and identifier F1
semantics and checks parity in regression tests.

Do not edit upstream files to make a test pass. Compatibility wrappers belong
under `src/archgen/_vendor/`, and every intentional deviation must be stated in
the protocol and regression tests.
