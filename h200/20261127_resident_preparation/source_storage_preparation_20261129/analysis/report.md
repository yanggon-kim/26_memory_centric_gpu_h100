# Source snapshot storage preparation

CPU preparation only; overall qualified campaign coverage remains approximately20%. No GPU measurement or model state sharing.

All21 focused checks pass, and eight distinct source-byte fixtures share regular-file inodes across two roles on actual scratch. New run paths retain independently hashed immutable bytes. The archiver emits each path as a regular member and verifies every member. Existing closed roots remain untouched.

Future source snapshots use a content-addressed read-only pool under h200; each run retains its original source paths as hardlinks. This avoids repeated inode allocation for identical sources, but does not solve all future inode growth. No old data was deleted.

- Limitation scratch_inode_budget: Scratch quota observation at16:45:31UTC showed994974/1000000 files (5026slots). Repeated source copies consume finite inodes and can block future captures.. Evidence: results/CPU_validation.json; prior lfs quota observation. Tried: Versioned immutable source pool with per-run hardlinks;21CPU checks and actual scratch probe passed. No evidence deletion.. Resume: Recheck quota before next allocation; preserve separate regular archive members and all source hashes. GPU runtime integration remains to be observed..
