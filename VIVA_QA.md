# Viva Questions and Answers

**1. What problem does the project solve?**  
It selects a configuration for retrieving nearest document embeddings under a recall or latency goal. It benchmarks the workload before making a recommendation.

**2. What makes this workflow agentic?**  
The optimizer observes the workload, calls a benchmark tool, uses the observed recall to choose the next parameter, repeats within a bounded search, and validates the recommendation. The execution log records each decision.

**3. Why use normalized vectors and inner product?**  
For unit vectors, their inner product equals cosine similarity. Normalization makes the direction of the embedding determine the score.

**4. How does Flat search work?**  
It scores every stored vector for each query. Its exact top-k results provide the reference IDs for recall.

**5. How does IVF work?**  
It assigns database vectors to centroid-based inverted lists. At query time it scans the candidates from the nearest lists. `nlist` is the number of partitions and `nprobe` is the number searched.

**6. How does HNSW work?**  
It searches a graph of vector neighbors, using sparse upper layers for navigation and a denser base layer for refinement. `M` bounds the graph neighborhood per layer, `efConstruction` controls construction breadth, and `efSearch` controls query search breadth. This implementation tests `efSearch`.

**7. What is recall@10?**  
For each query, it is the number of exact top-ten IDs recovered divided by ten. The reported value averages that fraction over the evaluated queries.

**8. What is the difference between median latency and batch throughput?**  
Median latency is the typical time for one search request. Batch throughput is the number of queries processed per second when submitted together. A batch can benefit from processing work collectively.

**9. Why do you include P95 latency?**  
It reveals how slow the tail of the tested individual requests can be. About 95% of measured requests finish at or below that duration.

**10. Why use held-out queries?**  
The optimizer has already seen the tuning queries. A separate query split checks whether the chosen configuration still meets the recall target on fresh samples from the same workload.

**11. What if an approximate index is slower?**  
The agent can select Flat. Approximate search adds partition or graph work, which can outweigh savings for small workloads or when the recall target requires a wide search.

**12. Is index size the same as RAM use?**  
Serialized size measures stored index bytes. Runtime memory also includes allocator overhead, temporary query data, and the Python process.

**13. How do the goals differ?**  
Balanced minimizes median latency divided by recall subject to the target. Maximum speed minimizes median latency subject to the target. Maximum recall enforces full recall, with median latency breaking ties.

**14. What was the local HNSW result?**  
Windows Application Control blocked FAISS and the USearch native extension on the measurement host. The project ran its built-in HNSW graph search through Python and NumPy, so its measurements include all three indexes. Review the recorded CSV for the result of each workload.

**15. What limits the conclusions?**  
The embeddings and queries are synthetic, the search budget is finite, and the workload runs on one CPU host. A deployment decision should be evaluated on representative embeddings, queries, and hardware.

**16. How do you interpret a negative latency improvement?**  
It means the candidate's measured median latency was higher than Flat's on the same queries. A positive value indicates a reduction. Recall changes are in percentage points.
