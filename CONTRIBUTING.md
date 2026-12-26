# Contributing to Entropy

Everyone interested in the scientific question is welcome. You do not
need to be a mathematician or a developer to contribute: questions,
replications, negative results, dataset provenance, and critiques are useful.

## Project and authorship

Shirosaru (`@Shirosaru`) initiated and leads the project. The project
license is Apache-2.0; it does not transfer authorship. Contributors retain
their copyright and grant the project the rights described by that license.
Unless explicitly stated otherwise, contributions submitted to this project
are under Apache-2.0, including the patent grant in section 3 and the
contribution terms in section 5. Do not submit material for which you lack
permission to contribute under those terms. Third-party material must keep
its own attribution and license; do not relabel it as project-owned.

## Useful contributions

- Reproduce the published commands and report seeds, versions, and outcomes.
- Propose sequence-aware models or public sequence/structure datasets with
  explicit licenses and provenance. The model now reads sequences and can
  compute optional local ESM2 embeddings; affinity prediction remains open.
- Suggest targeted, affordable experimental controls or openly share
  permitted measurements that could falsify a model prediction.
- Check mathematical assumptions, numerical stability, and data quality.
- Improve documentation, tests, or reproducibility.

Please include a short rationale and evidence with a proposed model change.
Do not submit private data, credentials, patient information, unpublished
data without permission, or material for which you cannot grant the rights
described above. Report uncertainty and limitations explicitly.

## Development

```bash
python -m pip install -e .
python -m unittest discover -s tests
lean proofs/Geometry.lean
```

Lean 4 is optional for running Python tests, but is required to verify the
formal proofs. Use GitHub issues for questions or proposals and pull
requests for changes; include a minimal reproducer where applicable.
