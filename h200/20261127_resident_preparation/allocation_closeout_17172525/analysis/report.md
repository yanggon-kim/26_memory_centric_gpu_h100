# Terminal single-H200 recovery closeout

{
  "job_id": "17172525",
  "status": "terminal_capture_review_pending",
  "observed_utc": "2026-12-15T11:43:27.224414+00:00",
  "rows": [
    [
      "17172525",
      "COMPLETED",
      "0:0",
      "2026-12-15T06:14:48",
      "2026-12-15T06:38:59",
      "1451",
      "billing=52381,cpu=8,gres/gpu:h200=1,gres/gpu=1,mem=196G,node=1"
    ],
    [
      "17172525.batch",
      "COMPLETED",
      "0:0",
      "2026-12-15T06:14:48",
      "2026-12-15T06:38:59",
      "1451",
      "cpu=8,gres/gpu:h200=1,gres/gpu=1,mem=196G,node=1"
    ],
    [
      "17172525.extern",
      "COMPLETED",
      "0:0",
      "2026-12-15T06:14:48",
      "2026-12-15T06:38:59",
      "1451",
      "billing=52381,cpu=8,gres/gpu:h200=1,gres/gpu=1,mem=196G,node=1"
    ],
    [
      "17172525.0",
      "COMPLETED",
      "0:0",
      "2026-12-15T06:15:45",
      "2026-12-15T06:38:58",
      "1393",
      "cpu=8,gres/gpu:h200=1,gres/gpu=1,mem=196G,node=1"
    ]
  ],
  "state": "COMPLETED",
  "exit_code": "0:0",
  "start": "2026-12-15T06:14:48",
  "end": "2026-12-15T06:38:59",
  "elapsed_s": 1451,
  "allocated_gpu_count": 1,
  "allocated_gpu_hours": 0.40305555555555556,
  "preempted": false,
  "cases": [
    {
      "budget": 4096,
      "context": 1024,
      "registered_arms": 6,
      "recorded_arms": [
        {
          "acquisition": 0,
          "condition": "whole",
          "status": "physical_capture_passed_pending_external_review",
          "report_sha256": "27072cdff895ced2fa1363c04a08077baa0cd1ba610225b898ef61b46308c042"
        },
        {
          "acquisition": 0,
          "condition": "chunk4096",
          "status": "physical_capture_passed_pending_external_review",
          "report_sha256": "2295f0402abc97b5e636d487057db72aef0deb15b45f538c368d048839be40be"
        },
        {
          "acquisition": 1,
          "condition": "whole",
          "status": "physical_capture_passed_pending_external_review",
          "report_sha256": "ee5b5372c79d81d0c0e8caf9965fd627ed1bd50fa709a9137452c933badba283"
        },
        {
          "acquisition": 1,
          "condition": "chunk4096",
          "status": "physical_capture_passed_pending_external_review",
          "report_sha256": "ca7037f0291da15eccce318635a50f84d47b9b2e3de7ca63e2cb11488fe04cae"
        },
        {
          "acquisition": 2,
          "condition": "whole",
          "status": "physical_capture_passed_pending_external_review",
          "report_sha256": "8e34f3360a4eb79a1dd66197eda64858f4f3924248d5c7b6e0186ff9fbd31ce3"
        },
        {
          "acquisition": 2,
          "condition": "chunk4096",
          "status": "physical_capture_passed_pending_external_review",
          "report_sha256": "778e937f3d72fd4b321cdfb28e24cd8b0740410458e66a414aef91e3522ea002"
        }
      ],
      "passed_controller_arms": 6,
      "capture_complete": true,
      "independent_review_complete": false,
      "status": "complete_capture_pending_external_review",
      "ordinary_latency": null,
      "bandwidth_GB_s": null,
      "serving_qualified": false,
      "primary_J_per_token": null,
      "worker_status": "prefill_physical_complete_pending_external_review",
      "worker_error": null,
      "thermal_block": null,
      "root": "h200/20261215_job17172525_prefill1K_controls_budget4096",
      "compiler_preflight_status": "isolated_sampling_extension_CPU_compile_passed"
    }
  ],
  "independent_review_complete": false,
  "terminal_archive_complete": false,
  "finalizer_source_sha256": "e2b906e456f0866f5feb66b32a8ee6a41f7fefc522265c7cf1ba4f76e91d2703",
  "run_roots": [
    "h200/20261215_job17172525_locality_stage",
    "h200/20261215_job17172525_prefill1K_controls",
    "h200/20261215_job17172525_prefill1K_controls_budget4096",
    "h200/20261215_job17172525_prefill1K_controls_budget4096_publication_evidence",
    "h200/20261215_job17172525_prefill1K_controls_budget4096_publisher_001",
    "h200/20261215_job17172525_prefill1K_controls_budget4096_publisher_002",
    "h200/20261215_job17172525_prefill1K_controls_budget4096_publisher_003",
    "h200/20261215_job17172525_prefill1K_controls_budget4096_publisher_004",
    "h200/20261215_job17172525_prefill1K_controls_budget4096_publisher_005",
    "h200/20261215_job17172525_prefill1K_controls_budget4096_publisher_006",
    "h200/20261215_job17172525_prefill1K_controls_budget4096_publisher_007",
    "h200/20261215_job17172525_prefill1K_controls_budget4096_publisher_008",
    "h200/20261215_job17172525_prefill1K_controls_publication_evidence",
    "h200/20261215_job17172525_prefill1K_controls_publisher_001",
    "h200/20261215_job17172525_prefill1K_controls_publisher_002"
  ],
  "writer_closure_scope": "Recorded owner cleanup and closed monitors on the actual allocation plus terminal Slurm rows. Remote actor PIDs are never checked against login-node /proc.",
  "next_required": "Publish finalized metadata and evidence, strictly verify every archive/member/live tree, then independently review all six4096arms. Preserve every failure; no unchanged retry or admission from exit status."
}

Metadata is finalized before publication/archive. Scientific acceptance remains pending independent review.
