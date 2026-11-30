# Exact numerical source preservation

Preserved the current numerical source identity `187a4a9b2c351d6cbbc8dc8a75409e209a603bf2dbdc4110a1cf6297134bdbe9` as independent data files: 308 files, 2,058,587 bytes. `results/preservation.json` pins every file and the original live-session freeze manifest. The copier checked live bytes before and after copying and rehashed the complete destination.

This permits future cases to retain the exact original numerical epoch after a separately versioned adapter is promoted. Future execution requires a fresh workspace, a fresh allocated-device session and all original runtime, model, output, clock and isolation gates. No active session or canonical source was changed; no GPU measurement, timing pooling or reference reuse is authorized by the snapshot itself.

Command used: `/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/source_epoch_preservation_16378164/preserve.py`. The copier refuses to overwrite an existing snapshot.
