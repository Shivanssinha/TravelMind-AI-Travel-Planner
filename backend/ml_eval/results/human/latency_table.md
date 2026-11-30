### System Latency Benchmark (Intel 8-Core CPU)

| Operation                                        | Mean Time | Std Dev  | Runs | Status                   |
| ------------------------------------------------ | --------- | -------- | ---- | ------------------------ |
| Inverted Index Fit at Startup (521 destinations) | 117.89 ms | 65.89 ms | 25   | Measured locally         |
| Query Candidate Retrieval + 8-Signal Scoring     | 50.94 ms  | 31.42 ms | 25   | Measured locally         |
| ChromaDB SQLite Chunks Retrieval (Top 10)        | 0.48 ms   | 1.39 ms  | 25   | Measured locally         |
| Time to First Token (TTFT, Groq Llama-3.3-70B)   | N/A       | N/A      | 0    | Skipped (HTTP Error 404) |

> *Note*: Benchmarks were executed with `time.perf_counter()` on the local host machine. Startup indexing and retrieval run entirely on CPU without GPU overhead.
