"""ctypes binding for proj_lib.cu plus an isolated correctness/latency screen of projection kernels per SM count."""
import ctypes, json, sys, time
import torch
P, I, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
lib = ctypes.CDLL("build/libproj.so")
for n, a, r in (("proj_error", [], ctypes.c_char_p), ("lt_enumerate", [I, I, I, I, P, I, I], I), ("lt_total", [], I), ("lt_exact", [I, I, I, I, I, I, P], I), ("lt_workspace", [I], Z), ("lt_name", [I], ctypes.c_char_p),
                ("lt_run", [I, P, P, P, P, P, P, Z], I), ("frag_packed_bytes", [I, I], Z), ("frag_pack", [P, P, I, I, P], I),
                ("frag_run", [P] * 7 + [I] * 5, I)):
    f = getattr(lib, n); f.argtypes, f.restype = a, r

def ck(r):
    if r: raise RuntimeError(f"{r} {lib.proj_error().decode()}")

def lt_candidates(inn, out, B, bias, targets, per=24):
    a = lib.lt_total(); t = (I * len(targets))(*targets)
    n = lib.lt_enumerate(inn, out, B, int(bias), t, len(targets), per); assert n >= 0, lib.proj_error()
    return {lib.lt_name(i).decode(): i for i in range(a, a + n)}

_seed = {}
def lt_exact(name, inn, out, B, bias):
    """name = ltx:<9 config fields>@<SM target>|<seed's lt: fields>@<seed's target>. Starts from a heuristic result, because the
    library keeps settings it does not expose; None when cuBLASLt rejects the change."""
    f, r = name[4:].split("@", 1); t, sd = r.split("|"); sf, st = sd.split("@"); k = (inn, out, B, bool(bias), int(st))
    if k not in _seed: _seed[k] = {n.split("@")[0]: i for n, i in lt_candidates(inn, out, B, bias, [int(st)], 200).items()}
    if "lt:" + sf not in _seed[k]: return None
    i = lib.lt_exact(_seed[k]["lt:" + sf], inn, out, B, int(bias), int(t), (I * 9)(*[int(x) for x in f.split(".")])); assert i >= 0 or i == -2, lib.proj_error()
    return None if i == -2 else i

class Frag:
    def __init__(self, W, stream):
        self.out, self.inn = W.shape
        self.P = torch.empty(lib.frag_packed_bytes(self.inn, self.out), dtype=torch.uint8, device=W.device)
        ck(lib.frag_pack(stream, W.data_ptr(), self.inn, self.out, self.P.data_ptr()))
