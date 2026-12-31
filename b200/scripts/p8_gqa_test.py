"""P8: isolated attention, exactly 4096 KV tokens, 7B shapes. Reviewer's gqa4096 kernel against TRTLLM at each KV split.
Error against an FP64 reference; time from CUDA-graph replay over distinct KV layers. Usage: p8_gqa_test.py out.jsonl B sms"""
import ctypes, json, random, sys
import torch, flashinfer.decode as fd
from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes as cbytes
P, I, LL = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
lib = ctypes.CDLL("build/libgqa4096.so"); lib.gqa_run.argtypes = [P, P, P, P, P, P, I, I, LL, LL, LL, ctypes.c_float, I]
if __name__ == "__main__":
    out, B, sms = sys.argv[1], int(sys.argv[2]), [int(s) for s in sys.argv[3].split(",")]; f = open(out, "x"); dev = "cuda"; torch.manual_seed(0)
    HQ, HK, D, L, PG = 28, 4, 128, 4096, 64; N = max(4, 1024 // (B * 8) + 1); np_ = B * L // PG; torch.zeros(1, device=dev)
    K = [torch.randn(np_, HK, PG, D, device=dev).to(torch.bfloat16) for _ in range(N)]; V = [torch.randn(np_, HK, PG, D, device=dev).to(torch.bfloat16) for _ in range(N)]
    q = (torch.randn(B, HQ, D, device=dev) * 1.5).to(torch.bfloat16); pages = torch.randperm(np_, device=dev).view(B, L // PG).int(); sl = torch.full((B,), L, dtype=torch.int32, device=dev)
    scale = D ** -.5; ws = torch.zeros(394 << 20, dtype=torch.uint8, device=dev); o = torch.empty(B, HQ, D, device=dev, dtype=torch.bfloat16); cnt = torch.zeros(cbytes(max(B, 64), HQ, 4096) // 4, dtype=torch.int32, device=dev)
    def gather(X): return X[pages.long()].permute(0, 2, 1, 3, 4).reshape(B, HK, L, D).double().repeat_interleave(HQ // HK, 1)
    ref = torch.softmax(torch.einsum("bhd,bhld->bhl", q.double(), gather(K[0])) * scale, -1); ref = torch.einsum("bhl,bhld->bhd", ref, gather(V[0]))
    lib.gqa_prepare(8); tgt = [0]; sm0 = fd.get_device_sm_count
    def go(c, j, st):
        if c[0] == "gqa": r = lib.gqa_run(st.cuda_stream, q.data_ptr(), K[j].data_ptr(), V[j].data_ptr(), pages.data_ptr(), o.data_ptr(), B, L // PG, HK * PG * D, D, PG * D, scale, c[1]); assert r == 0, r
        else:
            fd.get_device_sm_count = lambda d: c[1] * B * HK if c[1] else sm0(d)
            fd.trtllm_batch_decode_with_kv_cache(q, (K[j], V[j]), ws, pages, sl, 8192, bmm1_scale=scale, bmm2_scale=1.0, out=o, kv_layout="HND", backend="trtllm-gen", multi_ctas_kv_counter_buffer=cnt)
    C = [("gqa", 4), ("gqa", 8)] + [("trt", k) for k in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16)]
    for s in sms:
        st = torch.cuda.GreenContext(num_sms=s).Stream(); G, T = {}, {c: [] for c in C}; good = []
        with torch.cuda.stream(st):
            for c in C:
                try:
                    o.zero_(); go(c, 0, st); torch.cuda.synchronize(); d = (o.double() - ref); e = d.abs().max().item(); rel = (d.norm() / ref.norm()).item()
                except Exception as ex: f.write(json.dumps(dict(kind="error", sms=s, cand=c, error=repr(ex)[:300])) + "\n"); print("ERR", s, c, repr(ex)[:160], flush=True); continue
                f.write(json.dumps(dict(kind="check", B=B, sms=s, cand=c, max_err=e, rel_err=rel)) + "\n"); good.append((c, e, rel))
        for c, _, _ in good:
            G[c] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(G[c], stream=st):
                for j in range(N): go(c, j, st)
        with torch.cuda.stream(st):
            for rep in range(12):
                for c in random.Random(rep).sample(list(G), len(G)):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); a.record(); G[c].replay(); b.record(); b.synchronize(); T[c].append(a.elapsed_time(b) * 1e3 / N)
        for c, e, rel in good:
            v = sorted(T[c][1:]); f.write(json.dumps(dict(kind="time", B=B, sms=s, cand=c, us=v[5], raw=T[c])) + "\n"); print(f"GQA B{B} sm{s:3d} {c[0]}{c[1]:<3d} {v[5]:7.2f} us  max_err {e:.4f} rel {rel:.5f}", flush=True)
        f.flush(); del G
