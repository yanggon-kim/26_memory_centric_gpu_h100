# R48 visible watcher

Read-only observer for one submitted2H200job; squeue every300s, each query timeout25s. All writes stay under resident preparation. Parent owns active run metadata. Stop only after successful empty queue plus terminal parent accounting; independently verify all4step states before closeout.
