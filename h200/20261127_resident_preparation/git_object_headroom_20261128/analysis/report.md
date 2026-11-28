# Git object file-count maintenance

Status: packed_and_integrity_verified.

Git packed its loose objects under the campaign publisher lock. No prune command, branch/ref change, numerical source edit, GPU operation or research-file deletion was requested. The result records every prior loose object, complete Git integrity checking, queued source pins and unchanged refs/HEAD. This is storage maintenance, not scientific evidence. See `results/maintenance.json` and the raw logs.

The exact operation was `git --no-optional-locks -c pack.threads=2 repack -d`. This removes redundant loose representations after packing. All3,355 prior objects remained readable, full `git fsck --full` passed, and refs/HEAD plus all244 queued source/batch pins were unchanged. Loose file count fell from3,355 to2 while three pack files were added, a net reduction of3,350 object-storage files. No explicit unreachable-object prune was requested. See the preserved maintenance source and raw object-availability/integrity logs.
