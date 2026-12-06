# Archive handoff

Source evidence: h200/20261127_resident_preparation/allocation_closeout_16698221. No new measurements.

Verified receipt: h200/20261127_resident_preparation/allocation_closeout_16698221/results/archive_transfer_1f30638b5fdc.json.

- Limitation R36_closeout_receipt_relative_path: Original caller supplied relative root to helper expecting absolute paths; archive succeeded before receipt git-add failed. Evidence: results/publication_recovery.json. Tried: Independently verified existing archive; normalize receipt paths and publish separate handoff only; never rearchive or edit sealed inputs. Resume: Resolved by this receipt-only publication; future callers must pass resolved absolute roots.
