from pathlib import Path
import ast
p=Path('h200/20261210_job16891958_compiler4096_compilerOrigin/runs/compiler_origin_native/compiler_artifacts/debug/torchinductor/model__0_inference_0.0/fx_graph_readable.py')
ast.parse(p.read_text())
