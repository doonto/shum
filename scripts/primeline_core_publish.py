#!/usr/bin/env python3
"""Publish measured encoder-core coalescing without re-exporting or altering graphs."""
from pathlib import Path
import argparse, copy, importlib.util, json, os, sys, time, uuid
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'adapters/asr'))
sys.path.insert(0, str(ROOT/'scripts'))
import primeline_onnx_worker as worker
from primeline_local_verify import observe_recognition, numerical_difference


def main():
    parser = argparse.ArgumentParser(description='Hardlink immutable verified v3 graphs into a separately audited coalesced-core artifact.')
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--reference-export', required=True, type=Path)
    parser.add_argument('--reference-worker', required=True, type=Path)
    parser.add_argument('--evidence', required=True, type=Path)
    parser.add_argument('--destination', required=True, type=Path)
    parser.add_argument('--threads', required=True, type=int)
    args = parser.parse_args()
    worker.common.configure_offline_environment()
    worker.common.configure_thread_environment(args.threads)
    source = worker.source_checkpoint(str(args.model))
    spec = importlib.util.spec_from_file_location('_primeline_core_reference', args.reference_worker)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.verify_artifacts(source, args.reference_export, require_local_attention=True)
    original_audit, inventory = baseline.export_audit(args.reference_export)
    benchmark = json.loads((args.evidence/'benchmark.json').read_text())
    boundaries = json.loads((args.evidence/'boundaries.json').read_text())
    core = worker.LOCAL_LAYERS['core_encoder_frames']
    reference_manifest_sha256 = worker.sha256(args.reference_export/worker.MANIFEST)
    if core <= 1024 or boundaries.get('core') != core or boundaries.get('passed') is not True:
        raise ValueError('worker geometry has no completed selected-core boundary evidence')
    if (benchmark['reference_manifest_sha256'] != reference_manifest_sha256 or
        benchmark['runtime_worker_sha256'] != worker.sha256(args.reference_worker) or
        benchmark['source_sha256'] != worker.sha256(source) or benchmark['threads'] != args.threads):
        raise ValueError('benchmark provenance does not match source/reference/worker/threads')
    statistics = benchmark['statistics'][str(core)]
    if statistics['gain_fraction'] <= 0 or not all(gain > 0 for gain in statistics['counterbalanced_cycle_gains']):
        raise ValueError('candidate lacks positive warmed counterbalanced whole-encoder timing evidence')
    if args.destination.exists() or args.destination.is_symlink():
        raise ValueError('destination already exists; original artifacts are never overwritten')
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    staging = args.destination.parent/f'.{args.destination.name}.staging-{uuid.uuid4().hex}'
    staging.mkdir()
    for name in inventory:
        os.link(baseline.regular_file(args.reference_export,name), staging/name)
    new_files = {
        'original-export-check.json': args.reference_export/'export-check.json',
        'original-primeline-manifest.json': args.reference_export/worker.MANIFEST,
        'core-coalescing-benchmark.json': args.evidence/'benchmark.json',
        'core-coalescing-boundaries.json': args.evidence/'boundaries.json',
    }
    for name, path in new_files.items():
        (staging/name).write_bytes(path.read_bytes())
    audit = copy.deepcopy(original_audit)
    audit['encoder_layers'] = copy.deepcopy(worker.LOCAL_LAYERS)
    audit['export_settings']['runtime_worker_sha256'] = worker.sha256(Path(worker.__file__))
    audit['export_settings']['core_publication_script_sha256'] = worker.sha256(Path(__file__))
    audit['files'].update({name:(staging/name).stat().st_size for name in new_files})
    audit['runtime_verification']['original_reference_manifest_sha256'] = reference_manifest_sha256
    proof = {'passed':True, 'baseline_core_encoder_frames':1024, 'candidate_core_encoder_frames':core,
        'reference_manifest_sha256':reference_manifest_sha256, 'reference_worker_sha256':worker.sha256(args.reference_worker),
        'original_audit_sha256':worker.sha256(args.reference_export/'export-check.json'),
        'benchmark':statistics, 'benchmark_file':'core-coalescing-benchmark.json', 'boundary_file':'core-coalescing-boundaries.json',
        'graph_bytes_unchanged':True, 'previous_layer':'immutable_whole_source', 'decoder_state':'unbroken_whole_source',
        'decoded_parity':[], 'quality_contribution':'Exact numerical/decoder/UTF8 mapping parity does not establish improved transcript quality.'}
    audit['runtime_verification']['encoder_core_coalescing'] = proof
    (staging/'export-check.json').write_text(json.dumps(audit,indent=2)+'\n')
    manifest = worker.create_manifest(source,staging)
    (staging/worker.MANIFEST).write_text(json.dumps(manifest,indent=2)+'\n')
    worker.phase_marker = lambda value: None
    model = worker.load_model(staging,args.threads)
    probes = [(args.evidence/'speech450-810.wav', args.evidence/'speech-reference.npz', args.evidence/'speech-reference.alignment.json')]
    probes.extend((Path(item['input']), args.evidence/f"boundary-{item['encoded_frames']}-core-1024.npz", args.evidence/f"boundary-{item['encoded_frames']}-core-1024.alignment.json") for item in boundaries['probes'])
    for index,(path,reference_path,companion_path) in enumerate(probes):
        path,duration = worker.validate_clip(str(path))
        start = time.perf_counter()
        result, observed = observe_recognition(model,path)
        with np.load(reference_path) as reference:
            exact = {key:bool(np.array_equal(observed[key],reference[key])) for key in ('features_lens','hidden_lens','ids','anchors','text','tokens','timestamps')}
            hidden_parity = numerical_difference(observed['hidden'],reference['hidden'])
            if not np.allclose(observed['hidden'],reference['hidden'],atol=1e-3,rtol=1e-3):
                raise ValueError('published runtime hidden tensors drift from baseline')
        metadata = worker.alignment_metadata(result,duration,worker.sha256(path),reference_manifest_sha256)
        companion_exact = metadata == json.loads(companion_path.read_text())
        if not all(exact.values()) or not companion_exact or metadata['token_text_mapping']['status'] != 'exact':
            raise ValueError(f'published runtime decoder/UTF8 mapping drift: {exact}')
        output = args.evidence/f'published-probe-{index}.npz'
        np.savez(output,**observed)
        proof['decoded_parity'].append({'input':str(path), 'audio_sha256':worker.sha256(path), 'duration_seconds':duration,
            'encoded_frames':observed['hidden'].shape[1], 'exact':exact, 'companion_exact':companion_exact,
            'hidden_parity':hidden_parity, 'token_text_mapping':metadata['token_text_mapping'], 'seconds':time.perf_counter()-start,
            'observed_npz':str(output), 'observed_npz_sha256':worker.sha256(output)})
    (staging/'export-check.json').write_text(json.dumps(audit,indent=2)+'\n')
    manifest = worker.create_manifest(source,staging)
    (staging/worker.MANIFEST).write_text(json.dumps(manifest,indent=2)+'\n')
    worker.verify_artifacts(source,staging,require_local_attention=True)
    os.rename(staging,args.destination)
    report = {'published':str(args.destination), 'profile_sha256':manifest['profile_sha256'], 'manifest_sha256':worker.sha256(args.destination/worker.MANIFEST),
        'audit_sha256':worker.sha256(args.destination/'export-check.json'), 'worker_sha256':worker.sha256(Path(worker.__file__)),
        'interpreter':sys.executable, 'reference_manifest_sha256':reference_manifest_sha256, 'core_coalescing':proof}
    (args.evidence/'publication.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
