"""Read-only clock/power/energy sampler for one GPU, its own process (started by the runner). JSONL, about 20 ms period.

  python3 telem.py --bdf 0000:xx:00.0 --out telem.jsonl
Every key that the driver does not serve is recorded as null; the header row holds static facts and the first error.
"""
import argparse
import json
import signal
import time

import amdsmi as a

KEYS = ('current_gfxclks', 'current_uclk', 'current_socket_power', 'temperature_hotspot', 'energy_accumulator',
        'average_gfx_activity', 'accumulation_counter', 'ppt_residency_acc', 'socket_thm_residency_acc',
        'vr_thm_residency_acc', 'hbm_thm_residency_acc', 'prochot_residency_acc')


def clean(v):
    if isinstance(v, (list, tuple)):
        v = [x for x in v if isinstance(x, (int, float))]
        return v or None
    return v if isinstance(v, (int, float)) else None


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bdf', default='')
    p.add_argument('--out', required=True)
    p.add_argument('--interval', type=float, default=0.02)
    q = p.parse_args()
    a.amdsmi_init()
    hs = a.amdsmi_get_processor_handles()
    h = next((x for x in hs if a.amdsmi_get_gpu_device_bdf(x).lower() == q.bdf.lower()), hs[0] if len(hs) == 1 else None)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    with open(q.out, 'a') as f:
        head = {'header': True, 'bdf': q.bdf, 'devices': [a.amdsmi_get_gpu_device_bdf(x) for x in hs], 'found': h is not None}
        for name in ('amdsmi_get_gpu_asic_info', 'amdsmi_get_gpu_vbios_info', 'amdsmi_get_gpu_driver_info', 'amdsmi_get_power_cap_info',
                     'amdsmi_get_gpu_compute_partition', 'amdsmi_get_gpu_memory_partition', 'amdsmi_get_energy_count'):
            try:
                head[name] = getattr(a, name)(h)
            except Exception as e:
                head[name] = f'error: {e}'[:160]
        f.write(json.dumps(head, default=str) + '\n')
        f.flush()
        err = 0
        while h is not None and not stop:
            t = time.time()
            try:
                m = a.amdsmi_get_gpu_metrics_info(h)
                f.write(json.dumps({'t': t, 'dt': round(time.time() - t, 4), **{k: clean(m.get(k)) for k in KEYS}}) + '\n')
            except Exception as e:
                err += 1
                if err <= 3:
                    f.write(json.dumps({'t': t, 'error': str(e)[:200]}) + '\n')
            f.flush()
            time.sleep(max(0.0, q.interval - (time.time() - t)))
