# Notes on Information Retrieval

## Sparse retrieval and BM25

Classical search engines represent documents as sparse vectors of term weights. BM25 scores a document by summing, over each query term, the term's inverse document frequency multiplied by a saturated term frequency. Two parameters control the formula: k1, usually between 1.2 and 2.0, controls how quickly repeated occurrences of a term stop adding score, and b, usually 0.75, controls how strongly long documents are penalised. Because BM25 only matches exact tokens, it excels at rare identifiers, product codes and names, but it cannot recognise that "car" and "automobile" mean the same thing.

## Dense retrieval

Dense retrievers encode queries and passages into fixed-length vectors with a neural network, so that semantically similar texts land close together. Similarity is usually measured with cosine similarity or the inner product. A bi-encoder embeds every passage once, ahead of time, which makes search fast: only the query must be encoded at request time. The weakness is the mirror image of BM25: dense models capture paraphrases well but often miss exact strings such as part numbers they never saw during training.

## Combining rankings

Reciprocal Rank Fusion merges several ranked lists by giving each document the sum of 1 / (k + rank) across the lists, with k typically set to 60. It needs no score calibration, because it only uses ranks. A cross-encoder reranker reads the query and a candidate passage together and outputs a relevance score; it is far more accurate than a bi-encoder but too slow to run over a whole collection, so it is applied only to the top 20 to 100 candidates.

## Evaluation

Recall@k measures the fraction of relevant passages that appear in the top k results. Mean Reciprocal Rank rewards placing the first relevant result near the top. Normalised Discounted Cumulative Gain supports graded relevance and discounts gains logarithmically by position.
