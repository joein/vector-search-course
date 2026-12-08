# Homework 4. Sparse models and hybrid search

## Deadline — December 26, 23:59

## 0. Rules

### How to submit

- Use the private GitHub repository you created for HW1. Make sure [joein](https://github.com/joein) and all course assistants are collaborators.
- Complete this assignment in its own branch (e.g., `hw-4`).
- Create a pull request to the `main` or `master` branch.
- Request a review from all reviewers. **The date you request a review counts as your submission date.**
- Merge the PR once it has been approved by at least one reviewer.

### Task requirements

- Keep your repository clean. Commit the JSONL files required by this assignment and leave datasets, model caches, generated indexes, `.idea` directories, and other unnecessary files out of the repository.
- Write clean, well-structured code (pre-commit hooks, Ruff, type hints, etc.).
- Use **Python 3.13+** and **uv**.
- Ensure that HW4 dependencies can be installed separately (e.g., using a separate `pyproject.toml` or a uv workspace).
- Include a README with instructions for installing dependencies, downloading the dataset, and running the code. Try following your instructions in a fresh environment.
- Submit your Python code as `.py` files. Record your timings and conclusions in `report.md`.

## 1. Preparing the data

Download [SciFact](https://huggingface.co/datasets/mteb/scifact). It has three configurations.

- `corpus` contains documents with `_id`, `title`, and `text`.
- `queries` contains queries with `_id` and `text`.
- `default` contains relevance judgments in the `train` and `test` splits. Each row has a `query-id`, the `corpus-id` of a relevant document, and a `score` of 1.

In Sections 2 and 3, compute [MRR@10](https://en.wikipedia.org/wiki/Mean_reciprocal_rank) over queries listed in the `test` split of `default`. The competition in Section 4 uses both splits.

## 2. Working with sparse vectors

### 2.1 Uploading the data

Use Qdrant and `qdrant-client` version 1.20 or later. Create one main collection, `hw4`, for sparse and hybrid search. Configure three named sparse vector fields (`bm25`, `splade`, and `opensearch`) and a named dense vector field for `sentence-transformers/all-MiniLM-L6-v2`. Upload the corpus once with the original `_id`, `title`, and `text` fields in the payload. When adding vectors, use the same point IDs and preserve the fields already uploaded.

- **BM25 text payload index.** Create a [full-text payload index with BM25 scoring](https://qdrant.tech/documentation/search/text-search/full-text-search/) on the `text` field. Upload the texts and build the index before adding vectors so you can measure how long it takes to prepare text search.
- **BM25 sparse vectors.** Set `Modifier.IDF` for the `bm25` field. Call FastEmbed's `SparseTextEmbedding("Qdrant/Bm25")` directly. Use `embed()` for documents and `query_embed()` for queries. Pass the resulting indices and weights to Qdrant as `models.SparseVector`. On recent Qdrant servers, `models.Document` with `Qdrant/Bm25` sends text for server-side encoding.
- **SPLADE.** Use `prithivida/Splade_PP_en_v1` in the `splade` field.
- **OpenSearch v3 GTE.** Use `opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte` in the `opensearch` field.
- Make sure to use the proper methods for document and query embeddings. Some of the models are asymmetric and embed documents and queries differently.

For SPLADE and OpenSearch v3 GTE, choose either direct FastEmbed calls or `models.Document` with local FastEmbed inference in `qdrant-client`. You can use `sentence-transformers` or other libraries instead of FastEmbed if you prefer (but why?).

Record your timings in `report.md`.

- For each sparse-vector method, measure the total time to encode the documents and upload their vectors to Qdrant. If you encode and upload in separate steps, report those times separately as well. With local inference via `models.Document`, `qdrant-client` encodes the documents inside the upload call, so the elapsed time of the call includes both steps.
- For the payload method, report the total setup time as well as separate timings for uploading the texts and building the BM25 payload index.

If you use Colab for model inference, submit the inference code as a separate Python file. If you use a supported GPU with FastEmbed, install `fastembed-gpu` in place of `fastembed`.

### 2.2 Searching all queries

Retrieve up to 10 results for each query in `queries` using all four methods. For the payload index, send the raw query text with `models.TextQuery` and `using="text"`. For the sparse-vector methods, search the corresponding named vector field using the encoding path described above. Include query encoding in the measured search time where applicable. Compute MRR@10 over the queries with test relevance judgments.

Save the results for each method in its own file.

- FastEmbed BM25 — `bm25_search_results.jsonl`
- BM25 text payload index — `bm25_payload_search_results.jsonl`
- SPLADE — `splade_search_results.jsonl`
- OpenSearch v3 GTE — `opensearch_search_results.jsonl`

Each record in a file should contain:
- `MRR@10`,
- `QPS` (query per second),
- `total_search_time` (in seconds),

Example record:
```json
  {
    "MRR@10": 0.25,
    "total_search_time": 2.9306865171529353,
    "QPS": 2121.69790754239
  }
```

### 2.3 Searching with precomputed embeddings

SPLADE inference can account for most of the search time. Measure how long search takes with precomputed embeddings.

Take a sample of 100 queries and precompute their SPLADE embeddings. Find 10 nearest neighbors for each query.

Save results into `splade_precomputed_search_results.jsonl`.

### 2.4 Conclusions

Write your conclusions in `report.md`. How did the two BM25 methods compare in setup time, search speed, and retrieval quality? How did SPLADE and OpenSearch v3 GTE compare with each other and with the BM25 methods?

## 3. Building hybrid search

### 3.1 Uploading the data

Compute dense embeddings for the corpus with `sentence-transformers/all-MiniLM-L6-v2` and add them to the existing points in `hw4` from Section 2. Use the existing full-text payload index on `text` to retrieve BM25 candidates.

### 3.2 Hybrid search

Use the same candidate limits throughout Section 3. For each query, retrieve up to 10 candidates from dense search and up to 10 from the BM25 payload index on `text`. Return up to 10 results after fusion or reranking.

#### 3.2.1 Fusion

Use Qdrant to fuse the dense and BM25 candidate lists. Compare RRF and DBSF. Use `RrfQuery` to try several values of `k` and report them alongside the results.

#### 3.2.2 Late interaction

Create a second collection with the same dense vector field and BM25 payload index on `text`, plus a ColBERT multivector field. Use MaxSim for ColBERT. Set HNSW `m=0` on the ColBERT field because it only reranks candidates retrieved by the first stage. Upload the same documents with their previously computed dense vectors, ColBERT vectors, and original payloads.

Choose any ColBERT model and use it to rerank the candidates from both retrieval methods in Qdrant.

#### 3.2.3 Cross-encoders

Dense similarity and BM25 scores are on different scales, so sorting the two lists by their raw scores can give a misleading ranking. A cross-encoder can score every query–document pair on the same scale. Run it after retrieving candidates from Qdrant.

Choose any cross-encoder reranker. Score the union of the dense and BM25 payload-index candidates from `hw4`, then return up to 10 results ranked by the cross-encoder score.

With both prefetches, you can use `SampleQuery` to get their candidates in random order before reranking.

In `report.md`, compare MRR@10 for RRF, DBSF, ColBERT, and the cross-encoder. Record the reranker model names and explain which method performed best in your run.

## 4. Competition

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
