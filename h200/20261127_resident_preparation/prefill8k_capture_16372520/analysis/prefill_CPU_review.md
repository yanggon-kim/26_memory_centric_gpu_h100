# Resident prefill comparison: CPU review

Instrumented pretokenized engine submission and prefill service only. Policy/observer/event costs remain included; ordinary TTFT, offered-load SLOs, physical bytes and energy remain separate gates. All rejected observations are retained.

Complete acquisition set: **True**. Instrumented service qualified: **False**. Instrumented submitted first token qualified: **False**. Ordinary TTFT remains unqualified.

| Condition | Acquisitions | Raw median service wall ms | Raw median submitted first token ms |
|---|---|---|---|
| whole | [0, 1, 2] | [965.8412465360016, 967.8527545183897, 965.7819175627083] | [966.9070986565202, 968.4979196172208, 966.4189040195197] |
| chunk256 | [0, 1, 2] | [1262.30400451459, 1261.8439255747944, 1262.4868853017688] | [1263.0620079580694, 1262.5458578113467, 1263.1738679483533] |
| chunk1024 | [0, 1, 2] | [1034.164012176916, 1032.1694693993777, 1031.7330651450902] | [1034.9122241605073, 1032.9306854400784, 1032.4807683937252] |
| chunk4096 | [0, 1, 2] | [973.6363019328564, 975.1561530865729, 973.8869946449995] | [974.3875979911536, 975.8962180931121, 974.6568552218378] |
| whole_end | [0, 1, 2] | [968.0944946594536, 968.3822565712035, 970.6393494270742] | [968.8476000446826, 969.4200598169118, 971.3953388854861] |

All source/monitor hashes, phase-specific clock windows, partial/error records and any qualified intervals are in `../results/prefill_CPU_review.json`.
