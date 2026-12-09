# Prospective monitor storage repair after R41

R41 retained a monitor shutdown rejection. The last chunk monitor sample preceded final workload completion, so zero recorded rejection rows does not prove coverage. Cause remains unresolved; shared sample flush latency and NVML latency are candidate causes.

An explicit node_local_jsonl_v1 mode samples to a unique node-local workspace file. The unchanged five-second stop gate must pass before publishing the closed file to the canonical run path with matching source/copy/destination SHA256. Live writers are never copied as final evidence. Publication failures reject; existing isolation and actor-completion failures remain binding. Default legacy behavior is unchanged. No GPU/system/clock changes.

Eight spool/lifecycle checks and fifteen legacy actor/transport checks passed on CPU, including actual CPU child completion with fake NVML. These do not qualify GPU monitoring. Activate only in a new frozen-source bounded pilot, preserve every rejected attempt, and retain strict independent source/process/clock/isolation gates. Stop unchanged full-model priming retries and prioritize eligible real-KV producer/connector attribution/full-GPU scheduling after controls.
