### System Latency Benchmark (Intel 8-Core CPU)

| Operation                                        | Mean Time | Std Dev  | Runs | Status                   |
| ------------------------------------------------ | --------- | -------- | ---- | ------------------------ |
| Inverted Index Fit at Startup (521 destinations) | 39.96 ms  | 29.93 ms | 25   | Measured locally         |
| Query Candidate Retrieval + 8-Signal Scoring     | 12.19 ms  | 3.20 ms  | 25   | Measured locally         |
| ChromaDB SQLite Chunks Retrieval (Top 10)        | 0.06 ms   | 0.09 ms  | 25   | Measured locally         |
| Time to First Token (TTFT, Groq Llama-3.3-70B)   | N/A       | N/A      | 0    | Skipped (HTTP Error 404) |

> *Note*: Benchmarks were executed with `time.perf_counter()` on the local host machine. Startup indexing and retrieval run entirely on CPU without GPU overhead.
