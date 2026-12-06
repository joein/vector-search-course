# Homework №5: Sparse models

## Deadline: 20.12 23:59

## 0. Rules

### How to submit?

- Use the private GitHub repository you created for HW1. Make sure [joein](https://github.com/joein) and all course assistants are collaborators.
- Complete this assignment in its own branch (e.g., `hw-5`).
- Create a pull request to the `main` or `master` branch.
- Request a review from all reviewers. **The date you request a review counts as your submission date.**
- Merge the PR once it has been approved by at least one reviewer.

### Task requirements

- Keep your repository clean. Commit the required JSONL result files and leave datasets, `.idea` directories, and other unnecessary files out of the repository.
- Write clean, well-structured code (pre-commit hooks, Ruff, type hints, etc.).
- Python version: **3.13+**
- Package manager: **uv**
- Ensure that HW5 dependencies can be installed separately (e.g., using a separate `pyproject.toml` or a uv workspace).
- Include a README with instructions for installing dependencies, downloading the dataset, and running the code. Hint: try following your own instructions in a fresh environment.
- Submit your Python code as `.py` files.

## 1. Preparing the data

Download [SciFact](https://huggingface.co/datasets/mteb/scifact) dataset.

The dataset consists of 3 parts: `default`, `corpus` and `queries`.

`corpus` records consist of `_id`, `title`, and `text`, while `queries` consist just of `_id` and `text`.
`default` contains search results with `query-id`, `corpus-id` and the corresponding binary `score`.
In this particular dataset, `score` contains only 1.


## 2. Working with sparse vectors

### 2.1 Uploading the data

Use Qdrant and `qdrant-client` version 1.20 or later for full-text search with BM25 scoring. Use the same corpus and document text for all four retrieval methods. Keep the original `_id`, `title`, and `text` fields in the payload.

- **BM25 sparse vectors.** Create a collection called `hw5` with named sparse vectors `bm25`, `splade`, and `opensearch`. Set `Modifier.IDF` for `bm25`. Call FastEmbed's `SparseTextEmbedding("Qdrant/Bm25")` directly. The sparse-vector BM25 method requires explicit client-side encoding for both documents and queries. On recent Qdrant servers, `models.Document` with `Qdrant/Bm25` sends text for server-side encoding.
- **BM25 text payload index.** Upload the same documents to a separate collection called `hw5_text` with an empty vector configuration. Create a [full-text payload index with BM25 scoring](https://qdrant.tech/documentation/search/text-search/full-text-search/) on the `text` field.
- **SPLADE.** Use `prithivida/Splade_PP_en_v1` in the `splade` field.
- **OpenSearch v3 GTE.** Use `opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte` in the `opensearch` field.
- Make sure to use the proper methods for document and query embeddings. Some of the models are asymmetric and embed documents and queries differently.

For SPLADE and OpenSearch v3 GTE, choose either direct FastEmbed calls or `models.Document` with local FastEmbed inference in `qdrant-client`. You can use `sentence-transformers` or other libraries instead of FastEmbed if you prefer.

Record your timings in `report.md`.

- For each sparse-vector method, measure the total time to encode the documents and upload their vectors to Qdrant. If you encode and upload in separate steps, report those times separately as well. With local inference via `models.Document`, `qdrant-client` encodes the documents inside the upload call, so the elapsed time of the call includes both steps.
- For the payload method, measure the total time to upload the texts and create the BM25 payload index.

If you use Colab for model inference, submit the inference code as a separate Python file. If you use a supported GPU with FastEmbed, install `fastembed-gpu` in place of `fastembed`.

### 2.2 Search everything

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

### 2.3 Search pre-computed

Most of the time consumed by Splade was spent on inference.
Let's see how much time it takes to just search splade embeddings.

Take a sample of 100 queries and precompute Splade embeddings for them.
Find 10 nearest neighbours for each of these queries.

Save results into `splade_precomputed_search_results.jsonl`.

### 2.4. Conclusion

Write your conclusions in `report.md`. How did the two BM25 methods compare in setup time, search speed, and retrieval quality? How did SPLADE and OpenSearch v3 GTE compare with each other and with the BM25 methods?
