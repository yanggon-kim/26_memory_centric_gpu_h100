# Terminal publisher failure closeout

{
  "job_id": "17187495",
  "status": "terminal_publication_failure_before_model_measurements",
  "observed_utc": "2026-12-16T00:39:48.200512+00:00",
  "rows": [
    [
      "17187495",
      "FAILED",
      "1:0",
      "2026-12-15T18:58:08",
      "2026-12-15T19:33:25",
      "2117",
      "billing=104762,cpu=16,gres/gpu:h200=2,gres/gpu=2,mem=392G,node=1"
    ],
    [
      "17187495.batch",
      "FAILED",
      "1:0",
      "2026-12-15T18:58:08",
      "2026-12-15T19:33:25",
      "2117",
      "cpu=16,gres/gpu:h200=2,gres/gpu=2,mem=392G,node=1"
    ],
    [
      "17187495.extern",
      "COMPLETED",
      "0:0",
      "2026-12-15T18:58:08",
      "2026-12-15T19:33:25",
      "2117",
      "billing=104762,cpu=16,gres/gpu:h200=2,gres/gpu=2,mem=392G,node=1"
    ],
    [
      "17187495.0",
      "FAILED",
      "1:0",
      "2026-12-15T19:01:45",
      "2026-12-15T19:33:24",
      "1899",
      "cpu=16,gres/gpu:h200=2,gres/gpu=2,mem=392G,node=1"
    ]
  ],
  "state": "FAILED",
  "exit_code": "1:0",
  "start": "2026-12-15T18:58:08",
  "end": "2026-12-15T19:33:25",
  "elapsed_s": 2117,
  "allocated_gpu_count": 2,
  "allocated_gpu_hours": 1.176111111111111,
  "run_roots": [
    "h200/20261215_job17187495_eager_owner",
    "h200/20261215_job17187495_eager_owner_publication_evidence",
    "h200/20261215_job17187495_eager_owner_publisher_001",
    "h200/20261215_job17187495_eager_owner_publisher_002",
    "h200/20261215_job17187495_eager_owner_publisher_003",
    "h200/20261215_job17187495_entrypoint_failure_1797381204105549210",
    "h200/20261215_job17187495_locality_stage",
    "h200/20261215_job17187495_native_functional_c4096_eagerref_finite_eager_workers"
  ],
  "publisher_receipts": [
    {
      "root": "h200/20261215_job17187495_eager_owner_publisher_001",
      "status": "partial_or_failed",
      "returncode": -15,
      "remote_commit": null,
      "receipt_sha256": "7091200c39350686b4327620b5ab03ea85a702f74dcf2e1829eef4bdbd05ec0f"
    },
    {
      "root": "h200/20261215_job17187495_eager_owner_publisher_002",
      "status": "partial_or_failed",
      "returncode": -15,
      "remote_commit": null,
      "receipt_sha256": "2cec7c8ee5753cea4522d6cedc206e8c4771a43e4af11cda8c215b84ac91ec77"
    },
    {
      "root": "h200/20261215_job17187495_eager_owner_publisher_003",
      "status": "remote_verified_after_closed_publisher",
      "returncode": 0,
      "remote_commit": "e0eae00f807cfd98089c367c1c16b39e76d574a9",
      "receipt_sha256": "0cd32e6d8aab462ee9cf1ed2e5b3a0d5685f6c807f420179289a2dcd1544dd80"
    }
  ],
  "compile_preflights": [
    {
      "gpu": 0,
      "status": "isolated_sampling_extension_CPU_compile_passed",
      "library_bytes": 11435848,
      "library_sha256": "18c0bcb3a97e9bb1cc60bc285352c8bfcd960993038417d4365eb616dec8b77f",
      "receipt_sha256": "33689b65136ab37b6599e653f4be7749115925f4de04953aa0b4dbea5ea1e018",
      "GPU_execution": false
    },
    {
      "gpu": 1,
      "status": "isolated_sampling_extension_CPU_compile_passed",
      "library_bytes": 11435848,
      "library_sha256": "110b995fd57cdf2fe061fb847edf27ee80c055b94bf66dca322b8a4ab0f40479",
      "receipt_sha256": "46a042c179b5ab2bf0ed2d8765b86ee25e67c2ea2c8798910b64ff6303eb38d5",
      "GPU_execution": false
    }
  ],
  "numerical_identity": "786d7071fb72b75652a8ba7a660fe5936f82df7f37a6b7f4199a9c8e465b8f77",
  "numerical_files_unchanged": true,
  "model_measurements_started": false,
  "clean_timing_qualified": false,
  "serving_qualified": false,
  "primary_J_per_token": null,
  "terminal_archive_complete": false,
  "limitation": "First and failure-closeout checkpoints exceeded300s in git commit. Git threads observed waiting on shared filesystem; exact root cause unproven. First two publishers stopped cleanly; third published retained owner failure.",
  "next_required": "Publish finalized metadata, strictly seal every closed input, validate staged-tree publisher in real repository, then activate a versioned owner repair and resubmit sequentially. Preserve accepted physical controls."
}
