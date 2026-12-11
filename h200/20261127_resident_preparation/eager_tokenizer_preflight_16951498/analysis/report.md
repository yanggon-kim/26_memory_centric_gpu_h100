# Independent CPU tokenizer preflight

Pinned manifest and small model/tokenizer files verified against their hashes. Two fixed documents yield complete distinct4096-token prefixes. Metadata version repair leaves every token unchanged. CUDA remains uninitialized; no model weights or model outputs are evaluated. The full65GBweight archive was not rehashed; only the pinned small asset manifest was read by seeking through its uncompressed tar. Frozen staged-runtime preflight and unchanged model correctness gates remain mandatory.
