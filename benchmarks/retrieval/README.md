# Stripped arithmetic retrieval benchmark

**Question.** Given a stripped function, can the framework retrieve a different implementation of the same arithmetic behavior among the first five results? This small benchmark tests that question only. It does not establish performance on unfamiliar ABIs, large corpora, or production binaries.

## Protocol (fixed before measurement)

- Use unsigned 32-bit, single-argument, leaf functions. Each semantic label has distinct gallery and query source implementations; build siblings of one implementation are not independent source lineages. Development and holdout have disjoint semantic families and source lineages. GCC builds the gallery; the held-out queries use Clang. Include `-O0` and `-O2`. No statistical training or tuning on the holdout.
- Obtain ground truth RVAs from symbols during the build. Analyze the stripped bytes in Binary Ninja. Never add a function based on an answer key, execute the ELF, or use function names, label strings, source order or build identity as feature values. Count missing BN functions/extraction failures against the query denominator.
- Static baseline: 128-dimensional feature hashing, seed 66, cosine similarity. Search the full gallery. Resolve score ties by a stable label-independent key.
- Rerank only the top **10** static candidates for a query. Compare static, behavior-only within that shortlist, and equal-weight static/behavior ranking. The four fixed input values are `0`, `3`, `0x12345678`, and `0xffffffff`; each receives at most 64 strict concrete LLIL steps. Compare modeled `uint32_t` returns only when observed on both sides. Missing evidence is neither an equal return nor a disagreement; retain the static score when there is no overlap. Report evidence coverage alongside scores. Agreement on four inputs does not prove semantic equivalence.
- Report both the fraction of queries with a correct match in the top five (hit rate) and the fraction of all relevant gallery items retrieved. Report extraction coverage and elapsed cost, separating BN loading from ranking. Account for uncached probe extraction when deciding whether a reranker is interactive.
- **Stop rule:** promote the combined ranking only if its held-out top-five hit rate strictly improves over static and p95 online cost is at most **100 ms** per query. Otherwise leave the shipped baseline unchanged. Do not change the split, probes, weights, or shortlist after inspecting holdout scores.

## Reproduction

Build the corpus on Linux x86-64 with GCC, Clang and binutils (WSL is sufficient). Use a fresh output directory. Run measurement in the repo's Python 3.10 environment with licensed Binary Ninja API bindings; the targets are analyzed as data.

```bash
python3 benchmarks/retrieval/build_corpus.py scratch/retrieval-corpus
uv run --no-sync python benchmarks/retrieval/measure.py scratch/retrieval-corpus/manifest.json --output scratch/retrieval-result.json
```
