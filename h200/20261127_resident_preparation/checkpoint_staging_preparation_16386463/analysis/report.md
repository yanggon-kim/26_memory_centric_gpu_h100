# Prospective single-operation evidence staging

Current queued job16386463and canonical source remain unchanged. This private candidate changes only how the existing publisher supplies its already selected files to Git: one literal,NUL-delimited temporary pathspec file and one git add invocation. Existing selection/raw inventory, secret scanning of staged object bytes, cooperative lock, branch/source gates, commit/push and remote verification are retained. No filesystem timestamps or cached metadata replace source/artifact hashing.

The prior CPU publication was observed running after4m05, with its git push child running55s at18:34UTC. That observation does not identify a bottleneck or establish a speedup. Reducing repeated staging calls is a prospective efficiency change; actual publication timing still needs observation after a safe terminal source boundary. No GPU result or progress increase follows. CPUpathspec/literal/ignored-file/error-cleanup checks are required before use.

## CPU verification

Six CPU contracts passed. A disposable local Git index staged exact filenames containing spaces,newlines,Unicode,literal glob syntax and ignored logs while leaving unrelated files unstaged. A301path fixture used exactly one staging command, temporary files were removed on success/failure, and an actual staged-object dummy-secret fixture was rejected. The Git retry, staged-object scanner and remote verifier function ASTs are unchanged. No commit/push/network/GPU operation occurred inside these tests. The candidate is unpromoted; no actual runtime speedup is measured. Source SHA values and test logs are in results/CPU_contracts.json and results/CPU_contracts.log. Existing queued16386463and canonical publisher remain untouched.
