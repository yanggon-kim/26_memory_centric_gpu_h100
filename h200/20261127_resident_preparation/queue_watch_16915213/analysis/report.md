# Job16915213 visible five-minute watcher

Read-only scheduler/run observer. Writes only resident-preparation snapshots; never active run metadata. Query interval300seconds, transient observation failure is not terminal. Stop only after noqueue row and terminal parent accounting; coordinator must independently verify all steps and archive writers before closeout.
