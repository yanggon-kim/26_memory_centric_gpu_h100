The reported cells are the B8, B32 and B64 cells at 4096 tokens (final kernel candidates, lock tag r3d, three starts each).
The other cells in analysis.json come from the v2 repair steps in the same job. Their locks mix round-one full-GPU choices with new candidates at a few counts.
Do not read B8 at 1024 tokens (7B, 1.5B) as a scaling result: the ext cohort replaces it. Batch 1 cells use round-one choices at most counts.
