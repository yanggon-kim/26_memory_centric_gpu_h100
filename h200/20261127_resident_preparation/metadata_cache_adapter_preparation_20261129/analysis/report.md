# Prospective exact-byte runtime METADATA cache

Unapplied CPUprototype; no installed package or canonical script edits and no GPU execution. Overall qualified scientific coverage remains approximately20%.

EightCPU tests pass: exact text/universal-newline semantics without original data read, unchanged unrelated readers, corrupt cache/source identity rejection, symlink/double-install rejection, opt-in/default-off startup, fail-closed invalid startup before target execution, concurrent64reads/one hit marker, and foreign-reader restoration protection. The actual measurement Python3.10.13 also returned hf_xet1.7.0through one real cache hit in0.004329501651227474s, without importing torch/vLLM/Transformers.

The adapter verifies the originally captured source inode/size/mtime/UID and cached bytes/hash/package/version before installing an exact-path METADATAread override. It never rewrites installed files. The original source was hashed at capture; activation intentionally does not reread its data, which may stall. This is a declared host-runtime locality change, not proof of GPU performance or whole-runtime equivalence. Every other package/file uses the original reader.

Next after safe ff-only source boundary: integrate a bounded node-local bootstrap and explicit session/batch provenance, preserve default behavior, test the launcher, then validate actual allocated startup/versions/UUID and strict full-output references before measurements. Keep all original failed cases, cache and helper hashes, and report the new runtime scope. If other dependency/model reads still block, investigate bounded broader local staging; do not update package versions or bypass correctness/clock/isolation/placement gates.
