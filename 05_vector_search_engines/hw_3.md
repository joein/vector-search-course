# Homework 3. Vector search engines

## Deadline — December 20, 23:59

## 0. Rules

### How to submit

- Use the private GitHub repository you created for HW1. Make sure [joein](https://github.com/joein) and all course assistants are collaborators.
- Complete this assignment in its own branch (e.g., `hw-3`).
- Create a pull request to the `main` or `master` branch.
- Request a review from all reviewers. **The date you request a review counts as your submission date.**
- Merge the PR once it has been approved by at least one reviewer.

### Task requirements

- Keep your repository clean. Commit the required JSONL files under `hw3/results` and leave datasets, generated indexes, `.idea` directories, and other unnecessary files out of the repository.
- Write clean, well-structured code (pre-commit hooks, Ruff, type hints, etc.).
- Use **Python 3.13+** and **uv**.
- Ensure that HW34 dependencies can be installed separately (e.g., using a separate `pyproject.toml` or a uv workspace).
- Include a README with instructions for installing dependencies, downloading the dataset, and running the code. Try following your instructions in a fresh environment.
- Submit your Python code as `.py` files.

## 1. Preparing the data

In this assignment, you’ll benchmark unfiltered search in Qdrant, practice CRUD operations and snapshot recovery, and compare filtered search with and without ACORN.

### 1.1 Downloading the data

Write a small `.sh` script to download and unpack [laion-small-clip.tgz](https://storage.googleapis.com/ann-filtered-benchmark/datasets/laion-small-clip.tgz). You can reuse your download script from [HW2](03_ann/hw_2.md). Skip the download if you already have the dataset.

Unpack the data into `hw3/data` and add that directory to `.gitignore`. The archive contains three files.

- `vectors.npy` contains a subset of CLIP embeddings from LAION and has shape `(100_000, 512)`.
- `payloads.jsonl` contains the payloads for those vectors.
- `tests.jsonl` contains queries for filtered search and their ground truth. Each record has a query vector (`query`), filtering conditions (`conditions`), the IDs of the nearest points that match the filter (`closest_ids`), and their similarity scores (`closest_scores`).

### 1.2 Computing ground truth

Use each vector in the dataset as a query. Write a script that finds its 10 nearest neighbors by brute force. Create a Qdrant collection, upload the data, and set `exact=True` in `models.SearchParams` when searching.

Save the results in `hw3/results/ground_truth.jsonl`.

> _Hint: `jsonl` is a file format, each line of which is a correct `json`, while the whole file is not. One of its advantages is that it can be populated and read iteratively._

Example:
```json lines
{"0": [55183, 84834, 89211, 61363, 53912, 68685, 25178, 58597, 70092, 24357]}
{"1": [68058, 16046, 52287, 67035, 30169, 34689, 55349, 5335, 16625, 69318]}
```

_Do not include the vector itself into its nearest neighbours._

## 2. Unfiltered search and CRUD operations

### 2.1 Collection configuration

- Create a collection called `single_unnamed`. This collection will contain unnamed vectors of size 512 with a cosine similarity as a distance metric, leave it with the default params.
- Create a collection called `multiple_named`. This collection will contain 2 named vectors, one should be called `clip_default`, another one is `clip_tuned`.
Configure the default HNSW parameters on the collection level to be `m=32`, `ef_construct=256`.
Configure `clip_tuned` to have HNSW parameters `m=36`, `ef_construct=300` (you can set other values as well, except the default `m=16` and `ef_construct=100`, but don't set too large to avoid spending too much time on building the index)

### 2.2 Uploading the data

- Upload `vectors.npy` and `payloads.jsonl` using `upsert` to `single_unnamed`.
- Do the same for `multiple_named` collection, use the same data for both `clip_default` and `clip_tuned`.

You can try uploading it in a single call, but you'll be timed out. Write a function to split the data into batches (it should be a generator function to work with sequences which are too large to load into RAM).
Find the best batch size for your needs.

- Recreate the collection to drop the data.
- Repeat the upload, use `upload_points` for the first collection, and `upload_collection` for the second one. Try a couple of different values for `parallel` to parallelize the workload across several processes. (don't forget to wrap the code into `if __name__ == '__main__'`)

### 2.3 Search

For each query vector, find its 10 nearest neighbors in `single_unnamed` and separately for each named vector in `multiple_named`. Exclude the query vector itself, as you did when computing ground truth.

**Make sure that index is built (status is green) before searching.**

Each task results should be written into `{vector_name}_results.jsonl`

Each record in a file should contain:

- `Precision@1`,
- `Precision@3`,
- `Precision@5`,
- `Precision@10`,
- `QPS` (query per second),
- `total_search_time` (in seconds),
- `<hyperparameters>` (default values are m: 16, ef_construct: 100)

Example of a record (hnsw):
```json
  {
    "m": 8,
    "ef_construct": 40,
    "Precision@1": 0.03165,
    "Precision@3": 0.5858033333327176,
    "Precision@5": 0.6851040000009077,
    "Precision@10": 0.7347350000002316,
    "total_search_time": 2.9306865171529353,
    "QPS": 2121.69790754239
  }
```

Choose the fastest experiment, if you are satisfied with `precision` across the results, try out `ef=50` (search-time parameter configured in `query_points`, otherwise `ef=200`).
Put the results under `{vector_name}_ef_search_{value}_results.jsonl`, where `value` is the value of `ef` you used.

Commit these result files under `hw3/results`.

### 2.4 Other CRUD operations

We've already covered part of `CRUD` operations, `C` (creation) via `upsert`, `upload_collection`, `upload_points` and `R` (read) partially via `query_points`.
Let's learn how to use the remaining operations.

There are 2 more ways to read data in Qdrant: `scroll` and `retrieve`.


`scroll` - is just an iterator over a collection. It can be used when you want to read data, and you don't have `ids` of the points, nor you have vectors to search with.

`scroll` has a set of useful parameters, which can help you control the amount of data you read. Some of them are:

- `limit` - number of points to return
- `scroll_filter` - skip points not meeting filtering condition,
- `with_payload` - whether to include payload in the response
- `with_vectors` - whether to include vectors into the response
- `offset` - for pagination.


`retrieve` - is a method to read a set of points from the collection by their ids, the data read can be only modified by `with_vectors` and `with_payload` parameters.


#### 2.4.1 Reading points

- Read 10 points from `single_unnamed` collection, setting `with_payload=False`, and `with_vectors=True`, save `ids` of the points
- Retrieve payloads for these points via `retrieve`
- Read 100 points from `multiple_named` with `limit=10` (use `offset` for pagination), select only `clip_default` vectors, since we don't need to read the vectors for the points twice - they are the same and we want to reduce the network overhead.

#### 2.4.2 Spoiling the collection

You need to have a day-off tomorrow, but your manager has declined your request.
Let's find a way to look busy while doing nothing.
Modify some points in your collection (don't spoil prod collection) to return some unexplainable weird results, but leave yourself a quick way to fix it.

- Create a snapshot of your collection (`create_snapshot` method)
- Spoil collection as much as you want, but after calling any method to modify the state of vectors, payload or whole points - retrieve the affected points to check if they have actually been changed, add `assert` commands.
Methods to try: `upsert`, `update_vectors`, `set_payload`, `overwrite_payload`, `delete_payload`, `clear_payload`, `delete`, `delete_vectors`.

With that, the collection is in just the right condition for you to sigh deeply and inform everyone that further investigation is required.
After coming back restore the collection from a snapshot, check that everything has been fixed and that was a minor issue with some experiments modifying the dev collection.

## 3. Payload filters

### 3.1 Preparing the collection

- Create a separate collection for filtered search or reuse `single_unnamed` from Section 2 after restoring the data. Use unnamed 512-dimensional vectors, cosine similarity, and default settings for the remaining parameters.
- If you create a separate collection, upload the same data using any method from Section 2.2. Prefer creating the payload indexes from Section 3.2 before uploading the data.
- If you create payload indexes after uploading, make sure to trigger optimizer, so payload indexes adds extra edges to the graph.

### 3.2 HNSW with filters

For each query vector, find up to 10 nearest neighbors in the collection you prepared, using the filters from `tests.jsonl`. If there are fewer than 10 results, the result count should match the one in `tests.jsonl`.
In `conditions` you might find empty filters, or filters which contain `and` or `or` clauses while having only 1 condition - that's fine, just build filters as they are provided.
An example of building a filter:

```python
from qdrant_client import models

query_filter = models.Filter(must=[models.FieldCondition(key='field_a', match=models.MatchValue(value=30))])
# avoid calling a variable with filters just `filter`, because it's a builtin python name
```

In order to do filtered search you'd need to build payload indexes for the fields you are going to filter on.
It's better to create payload indexes first, and then upload the data, because filtrable hnsw affects how the graph is built.

**Make sure that indexes are built (status is green and number of indexed payload points is as expected) before searching.**

If the number of indexed points in a payload index is less than anticipated - try using method `count` with a filter checking existence of the payload field (also set `exact=True` to do brute-force search).

Search results should be written into `filtered_search_results.jsonl`

Each record in a file should contain:
- `Precision@1`,
- `Precision@3`,
- `Precision@5`,
- `Precision@10`,
- `QPS` (query per second),
- `total_search_time` (in seconds),

Example of a record (hnsw):
```json
  {
    "Precision@1": 0.03165,
    "Precision@3": 0.5858033333327176,
    "Precision@5": 0.6851040000009077,
    "Precision@10": 0.7347350000002316,
    "total_search_time": 2.9306865171529353,
    "QPS": 2121.69790754239
  }
```

### 3.3 ACORN

Run the same experiment with ACORN and save results to `filtered_search_acorn_results.jsonl`
ACORN is configured per-query. Try out different ACORN parameters.

Commit the result files under `hw3/results`.

### 3.4 Other filter types

The dataset we've been working with contains only one filter type - `range`, however, Qdrant supports much more types.
Let's try them out.

Create a random dataset with 200,000 points, you can choose vectors dimension on your own - something like 384, 512 or 768.
Generate payload via functions from [`payload_generator.py`](05_vector_search_engines/payload_generator.py).
Feel free to add new fields to the generator if you'd like.

Try building filters for each of the datatypes (not for all at once), with `must`, `must_not`, `should` clauses.
Some of the fields might have the same type, build at least 10 different filters.

You can find all the available filters and conditions in [Qdrant's documentation](https://qdrant.tech/documentation/search/filtering/?q=filter)
