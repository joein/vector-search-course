# Homework №6: Hybrid search

## Deadline: 20.12 23:59

## 0. Rules

### How to submit?

- Use the private GitHub repository you created for HW1. Make sure [joein](https://github.com/joein) and all course assistants are collaborators.
- Complete this assignment on its own branch (e.g., `hw-6`).
- Create a pull request to the `main` or `master` branch.
- Request a review from all reviewers. **The date you request a review counts as your submission date.**
- Merge the PR once at least one reviewer has approved it.

### Task requirements

- Keep your repository clean. Commit source code and required results. Keep datasets, model caches, and IDE files out of the repository.
- Write clean, well-structured code with pre-commit hooks, Ruff, and type hints.
- Use **Python 3.13+** and **uv**. Make it possible to install HW6 dependencies separately (e.g., with a separate `pyproject.toml` or a uv workspace).
- Include a README with instructions for installing dependencies, downloading data, and running the code.
- Submit your Python code as `.py` files and your benchmark results and conclusions in `report.md`.

## 1. Preparing the data

Use the same [SciFact](https://huggingface.co/datasets/mteb/scifact) dataset as in HW5. It has three configs.

- `corpus` contains the documents with `_id`, `title`, and `text`.
- `queries` contains the queries with `_id` and `text`.
- `default` contains the expected search results in its `train` and `test` splits. Each row has a `query-id`, the `corpus-id` of a relevant document, and a `score` of 1.

For Section 2, use the `test` split of `default` to compute [MRR@10](https://en.wikipedia.org/wiki/Mean_reciprocal_rank). Evaluate only the queries listed in that split. Section 3 uses both splits.

## 2. Building hybrid search

### 2.1 Uploading the data

Use Qdrant and `qdrant-client` version 1.20 or later.

- Create a collection called `hw6` with a named dense vector for `sentence-transformers/all-MiniLM-L6-v2`.
- Upload the corpus with the dense vectors and store the original `_id`, `title`, and `text` in each point's payload.
- Create a full-text payload index with BM25 scoring on the `text` field.

### 2.2 Hybrid search

Use the same candidate limits throughout Section 2. For each query, retrieve up to 10 candidates from dense search and up to 10 from the BM25 payload index on `text`. Return up to 10 results after fusion or reranking.

#### 2.2.1 Fusion

Use Qdrant to fuse the dense and BM25 candidate lists. Compare RRF and DBSF. Use `RrfQuery` to try several values of `k` and report them alongside the results.

#### 2.2.2 Late interaction

Create a second collection with the same dense vector field and BM25 payload index on `text`, plus a ColBERT multivector field. Use MaxSim for ColBERT. Set HNSW `m=0` on the ColBERT field because it only reranks candidates retrieved by the first stage. Upload the same documents with their dense vectors, ColBERT vectors, and original payloads.

Choose any ColBERT model and use it to rerank the candidates from both retrieval methods in Qdrant.

#### 2.2.3 Cross-encoders

Dense similarity and BM25 scores are on different scales, so sorting the two lists by their raw scores can give a misleading ranking. A cross-encoder can score every query–document pair on the same scale. Run it after retrieving candidates from Qdrant.

Choose any cross-encoder reranker. Score the union of the dense and BM25 payload-index candidates from `hw6`, then return up to 10 results ranked by the cross-encoder score.

With both prefetches, you can use `SampleQuery` to get their candidates in random order before reranking.

In `report.md`, compare MRR@10 for RRF, DBSF, ColBERT, and the cross-encoder. Record the reranker model names and explain which method performed best in your run.

## 3. Competition

Build a search pipeline that exceeds **0.69 MRR@10** to qualify for bonus points. Combine the `train` and `test` splits of `default` and evaluate on all queries listed in them.

- Use at most five models total, including retrieval models and rerankers. A single-stage pipeline is allowed.
- Exclude models specifically fine-tuned on SciFact and models on the scale of 8B parameters.
- After precomputing embeddings, keep end-to-end CPU search time at or below 1.5 seconds per query. Include candidate retrieval, fusion, and reranking where used.
- Keep the code for experiments that did not improve your score.
- Save the final results in `final_hybrid_results.jsonl` with fields `MRR` (MRR@10), `QPS`, and `total_search_time` (seconds).

We’ll share current leaderboard results in the course channel on request.

| Place | Bonus points |
| --- | ---: |
| 1 | 2 |
| 2 | 1.5 |
| 3 | 1 |
| 4–5 | 0.75 |
| 6–10 | 0.5 |
| 11–15 | 0.25 |
