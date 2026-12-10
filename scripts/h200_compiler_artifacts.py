"""Bounded compiler-origin artifact controls; no semantic or timing inference."""
import hashlib
import json
from pathlib import Path
import shutil

PROTOCOL = 'optimized_compiler_origin_pilot_v1'
MAX_FILES = 10000
MAX_BYTES = 256 * 1024**2
TEXT_SUFFIXES = {'.py', '.json', '.txt', '.cpp', '.cu', '.h', '.log'}


def trace_settings(debug):
    return {'trace.enabled': True, 'trace.debug_dir': str(debug),
        'trace.provenance_tracking_level': 1, 'trace.save_real_tensors': False,
        'trace.fx_graph': True, 'trace.ir_pre_fusion': True,
        'trace.ir_post_fusion': True, 'trace.output_code': True}


def compilation_settings(debug, cache):
    assert Path(debug).is_absolute() and Path(cache).is_absolute() and debug != cache
    return dict(debug_dump_path=str(debug), cache_dir=str(cache),
        inductor_compile_config=trace_settings(debug))


def actual_settings(actual, requested):
    assert actual['debug_dump_path'] == requested['debug_dump_path']
    assert actual['cache_dir'] == requested['cache_dir']
    assert all(actual['inductor_compile_config'].get(k) == v
               for k, v in requested['inductor_compile_config'].items())
    assert actual['inductor_compile_config']['trace.save_real_tensors'] is False
    return True


def observed_compilation_settings(actual):
    """Preserve engine settings while making declared path fields JSON-safe."""
    def location(value):
        return str(value) if isinstance(value, Path) else value
    return dict(debug_dump_path=location(actual.debug_dump_path),
        cache_dir=location(actual.cache_dir),
        inductor_compile_config=dict(actual.inductor_compile_config),
        mode=int(actual.mode), cudagraph_mode=str(actual.cudagraph_mode))


def export_artifacts(sources, destination, max_files=MAX_FILES, max_bytes=MAX_BYTES):
    """Copy bounded text artifacts and retain a manifest for every encountered file."""
    assert max_files > 0 and max_bytes > 0
    destination = Path(destination)
    destination.mkdir(exist_ok=False)
    rows = []
    copied = 0
    incomplete = False
    for label, source in sources.items():
        source = Path(source)
        assert source.is_absolute() and source.is_dir() and not source.is_symlink()
        for path in sorted(source.rglob('*')):
            if path.is_symlink():
                rows.append(dict(source=str(path), disposition='rejected_symlink'))
                incomplete = True
                continue
            if not path.is_file():
                continue
            row = dict(source=str(path), bytes=path.stat().st_size)
            rows.append(row)
            if len(rows) > max_files:
                row['disposition'] = 'file_count_bound_exceeded'
                incomplete = True
                break
            if path.suffix not in TEXT_SUFFIXES:
                row['disposition'] = 'binary_not_copied_no_tensor_export'
                continue
            if copied + row['bytes'] > max_bytes:
                row['disposition'] = 'text_byte_bound_exceeded'
                incomplete = True
                continue
            relative = Path(label) / path.relative_to(source)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
            row.update(disposition='copied', preserved=str(relative), sha256=digest)
            copied += row['bytes']
        if len(rows) > max_files:
            break
    mappings = []
    for row in rows:
        if row.get('disposition') != 'copied' or not row['source'].endswith('inductor_provenance_tracking_node_mappings.json'):
            continue
        value = json.loads((destination/row['preserved']).read_text())
        assert isinstance(value, dict)
        mappings.append(dict(path=row['preserved'], keys=sorted(value),
            nonempty_fields=[k for k, v in value.items() if k != 'version' and bool(v)]))
    return dict(complete_export=not incomplete, rows=rows, copied_bytes=copied,
        mapping_files=mappings, nonempty_mapping_exported=any(r['nonempty_fields'] for r in mappings),
        limits=dict(files=max_files, text_bytes=max_bytes),
        scope='Origin metadata only. A nonempty map is not a verified kernel, launch, graph, layer or semantic-category association.')
