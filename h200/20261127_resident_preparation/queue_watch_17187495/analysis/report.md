# Live read-only scheduler observer

Job17187495; actual squeue every300seconds, terminal sacct confirmation, run roots are read-only. Observer writes stay under resident_preparation. Do not archive or checkpoint this watcher while active.
