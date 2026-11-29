# Actual runtime metadata locality diagnostic

CPU-only; installed runtime, canonical scripts and active case unchanged. Overall qualified coverage remains approximately20%.

An allocated-node Python process was observed waiting in Lustre cl_sync_io_wait on the installed hf_xet1.7.0METADATA file, then reached its600second startup bound with no run ledger. The exact4882byte file was read/copied successfully from login; SHA256`05975b1239f188bb418539f178ef68a693ea6824f20c30583a02eea94faf650a`. The new copy was read, checked and staged on the same allocated node in0.004594864789396524s. No cached metadata has been injected into the active runtime.

This distinguishes an observed original-object/client read stall from the ability to read identical bytes through a new object. It does not establish that all previous startup timeouts had this cause, or that the original object recovered. Version1.7.0and package name were parsed from the preserved original bytes; source inode/size/mtime are recorded.

Next: at a safe terminal source boundary implement and CPU-test an explicit metadata cache/bootstrap with exact-path/hash/stat guards, preserving default behavior and all installed package versions. Record its source/cache hashes and run a bounded startup/version/device/strict-reference pilot before scientific use. Do not weaken actual output, placement, clock or isolation gates or call this a GPU performance result.
