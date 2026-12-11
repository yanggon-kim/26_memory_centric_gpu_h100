# Retained chunked-prefill clock diagnosis

Verified both independent physical reviews, original case and parent archives, and exact smoke-manifest hashes. Reused every warmup and timed endpoint in the two retained instrumented acquisitions; no new GPU execution.

| Context | Condition | Phase | Trial | SM before MHz | SM after MHz | Endpoint ratio |
|---:|---|---|---:|---:|---:|---:|
| 16384 | whole | warmups | 0 | 1275 | 1965 | 1.541176 |
| 16384 | whole | warmups | 1 | 1305 | 1980 | 1.517241 |
| 16384 | whole | warmups | 2 | 1335 | 1980 | 1.483146 |
| 16384 | whole | trials | 0 | 1305 | 1935 | 1.482759 |
| 16384 | whole | trials | 1 | 1290 | 1965 | 1.523256 |
| 16384 | whole | trials | 2 | 1320 | 1965 | 1.488636 |
| 16384 | chunk256 | warmups | 0 | 1455 | 1935 | 1.329897 |
| 16384 | chunk256 | warmups | 1 | 1515 | 1965 | 1.297030 |
| 16384 | chunk256 | warmups | 2 | 1440 | 1875 | 1.302083 |
| 16384 | chunk256 | trials | 0 | 1425 | 1905 | 1.336842 |
| 16384 | chunk256 | trials | 1 | 1500 | 1965 | 1.310000 |
| 16384 | chunk256 | trials | 2 | 1470 | 1845 | 1.255102 |
| 32704 | whole | warmups | 0 | 1365 | 1980 | 1.450549 |
| 32704 | whole | warmups | 1 | 1275 | 1980 | 1.552941 |
| 32704 | whole | warmups | 2 | 1290 | 1935 | 1.500000 |
| 32704 | whole | trials | 0 | 1335 | 1950 | 1.460674 |
| 32704 | whole | trials | 1 | 1380 | 1965 | 1.423913 |
| 32704 | whole | trials | 2 | 1290 | 1965 | 1.523256 |
| 32704 | chunk256 | warmups | 0 | 1530 | 1965 | 1.284314 |
| 32704 | chunk256 | warmups | 1 | 1515 | 1980 | 1.306931 |
| 32704 | chunk256 | warmups | 2 | 1545 | 1965 | 1.271845 |
| 32704 | chunk256 | trials | 0 | 1560 | 1965 | 1.259615 |
| 32704 | chunk256 | trials | 1 | 1425 | 1935 | 1.357895 |
| 32704 | chunk256 | trials | 2 | 1530 | 1920 | 1.254902 |

All24endpoint pairs exceed the original1.05ratio limit. Chunk256 pairs span 1.254902–1.357895; these retained runs do not support assuming chunked prefill fixes the clock gate.

This is an endpoint-only rejection, not a full monitor-based timing qualification. The two contexts use separate devices/source/history; condition order and instrumentation also limit causal interpretation. No clock-normalized latency or bandwidth is derived, no endpoints are filtered, and no power-cap cause is inferred from near-limit power alone. The accepted physical-byte comparisons keep their original scope. Do not repeat a GPU clock-repair pilot solely on the unsupported assumption that chunk256 resolves this issue. A future distinct pilot needs additional evidence, its own versioned configuration and unchanged source/clock/isolation/full64 dual-HF gates.
