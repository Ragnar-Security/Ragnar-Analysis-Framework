# Similarity and classification

## Features

`analyses.ml.features` produces one `FunctionFeatures` record per function: CFG node and edge counts, cyclomatic complexity, callee and string reference counts, and LLIL, MLIL and HLIL opcode histograms. It also records the binary's SHA-256 and the function's offset from the image base.

## Embeddings

`FeatureHashEmbedding(dim=128, seed=0x42)` is the default model. It hashes the scalar features and each `level:opcode` count into a fixed number of bins and normalizes the vector. It needs no extra and gives the same vector for the same features in any process.

It does not capture:

- equivalence between different instruction choices,
- CFG shape beyond the node and edge counts,
- constants or string contents.

`TorchEmbedding(model=..., dim=256)` wraps a model you supply. The framework ships no trained weights. See [adding an embedding model](extending.md#embedding-model).

## Index

`Pipeline` builds, saves, loads and queries an index. A query is a linear cosine-similarity scan. A function never matches itself: entries are identified by binary digest and relative address, so moving the image base does not create a new identity.

The saved file is JSON Lines. The header records the feature schema, representation, preprocessing, model name and version, seed and width. Loading rejects a mismatch and a file without a header. Rebuild such indexes from the binaries. Equal widths alone do not make two indexes compatible.

Build one with [`index --save`](cli.md#index), query it with [the library](headless.md#similarity) or [Find Similar Functions](plugin.md#find-similar-functions).

## Classification

`analyses.ml.classify` trains a classifier on per-function or per-binary vectors. Binary-level vectors pool the mean, maximum and standard deviation of the function vectors. Backends are scikit-learn estimators (`random_forest`, `gradient_boosting`, `logreg`, `svm`) and `torch_mlp`. See [`classify`](cli.md#classify).

A saved model records its input layout and feature space, and loading checks them. It is a compatibility check, not a signature. Loading a scikit-learn model can run code, so load only files you trust.

These static features suit coarse tasks on a labeled corpus, such as compiler or optimization level or rough family triage. They are not learned binary similarity. [`examples/classify_demo.py`](../examples/classify_demo.py) runs on synthetic data and shows the workflow, not real-world accuracy.

## Measured limits

A small [benchmark](../benchmarks/retrieval/README.md) retrieves different implementations of the same arithmetic functions across compilers. It found that reranking with observed outputs did not beat the feature hash, so no behavior-based reranker is enabled. Run the benchmark yourself before relying on similarity results for your own code.
