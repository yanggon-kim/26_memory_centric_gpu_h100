import importlib.util,sys
from pathlib import Path
p=Path(__file__).resolve().parent/'candidate/checkpoint_h200.py'
s=importlib.util.spec_from_file_location('candidate_checkpoint',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.PACKAGE=next(p for p in p.parents if (p/'.git').is_dir())
m.main()
