#!/usr/bin/env python3
"""Run the three matched 960 px trials and export a summary report."""
import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

from common import BUNDLE, KINDS, PRIMARY, bootstrap, dump, make_config, sha, validate_completed
import run_resolution_diagnostic as diagnostic
from inspect_train import inspect_training_data
from diagnostic_stats import summarize, HEIGHT_BINS

DEFAULT_PROJECT = Path('/root/autodl-tmp/night_project')


def copy_run_summary(run, out):
    if not run.exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    for p in run.iterdir():
        if p.is_file() and p.suffix.lower() in {'.json', '.yaml', '.csv', '.png', '.txt'}:
            shutil.copy2(p, out / p.name)


def archive_report(out):
    path = out.with_suffix('.zip')
    with zipfile.ZipFile(path, 'x', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            rel = p.relative_to(out)
            if p.is_file() and rel.parts[0] not in {'_data', '_probe_runs'} and p.suffix not in {'.pt', '.pth', '.pyc'}:
                z.write(p, str(rel))
    return path


def launch(project, kind, run, out, probe):
    command = [sys.executable, '-u', str(BUNDLE/'train_trial.py'), '--project', str(project),
               '--kind', kind, '--output', str(run)]
    if probe:
        command.append('--probe')
    label = ('probe_' if probe else 'train_') + kind
    print('\nSTART:', label, 'at', datetime.now().isoformat(timespec='seconds'), flush=True)
    with (out / (label + '.log')).open('w', encoding='utf-8') as log:
        child = subprocess.Popen(command, cwd=project, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding='utf-8', errors='replace', bufsize=1)
        try:
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = child.wait()
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
    if code:
        raise RuntimeError(f'{label} exited with code {code}. No batch reduction or automatic retry was attempted.')


def execute(project, out, run_root, report):
    report['environment'] = bootstrap(project)
    if shutil.disk_usage(project).free < 8 * 1024**3:
        raise RuntimeError('Keep at least 8 GiB of free data-disk space.')
    train_records = inspect_training_data(project)
    val_records = diagnostic.inspect_val(project, BUNDLE/'review_manifest.csv')
    dump(out/'inputs.json', dict(train=train_records, val=val_records))
    original_hashes = {project/'yolov8n.pt': sha(project/'yolov8n.pt')}
    for spec in json.loads((BUNDLE/'models.json').read_text()):
        path = project / spec['weights']
        if sha(path) != spec['sha256']:
            raise RuntimeError('An earlier checkpoint is missing or changed: ' + str(path))
        original_hashes[path] = spec['sha256']
    baseline_args = project/'runs/baseline_raw_e100_s42/args.yaml'
    original_hashes[baseline_args] = sha(baseline_args)
    original_hashes[project/'datasets/night_pedestrian_v1/data.yaml'] = sha(project/'datasets/night_pedestrian_v1/data.yaml')
    jobs = []
    for kind in KINDS:
        run = run_root / kind
        cfg, _ = make_config(project, kind, run)
        complete = validate_completed(run, cfg, kind) if run.exists() else None
        jobs.append((kind, run, cfg, complete))
    report['pending_research_trials'] = sum(done is None for _, _, _, done in jobs)
    dump(out/'report.json', report)
    print('PRECHECK PASSED: fixed 5000 train / 1000 val; 960; batch=32; seed=42; 100 epochs per arm.', flush=True)
    print('TEST SET WILL NOT BE EVALUATED.', flush=True)

    # Finish all memory probes before any training run.
    if any(done is None for _, _, _, done in jobs):
        for kind in KINDS:
            probe_run = out/'_probe_runs'/kind
            launch(project, kind, probe_run, out, probe=True)
            completion = json.loads((probe_run/'trial_completion.json').read_text())
            runtime = json.loads((probe_run/'runtime_epochs.json').read_text())
            if not completion['probe'] or completion['epochs'] != 1 or runtime[0]['optimizer_steps'] <= 0:
                raise RuntimeError('Full-epoch GPU resource check failed: ' + kind)
            if completion['batch'] != 32 or completion['train_imgsz'] != 960:
                raise RuntimeError('Resource probe changed batch or resolution.')
            report['resource_probes'].append(dict(kind=kind, completion=completion, runtime=runtime[0]))
            copy_run_summary(probe_run, out/'probe_summaries'/kind)
            dump(out/'report.json', report)
        print('\nALL THREE GPU RESOURCE PROBES PASSED. Starting fresh research trials.', flush=True)

    for kind, run, cfg, completed in jobs:
        action = 'reused_completed_trial'
        if completed is None:
            launch(project, kind, run, out, probe=False)
            action = 'trained_new_trial'
        completed = validate_completed(run, cfg, kind)
        report['training'].append(dict(action=action, run=str(run), **completed))
        copy_run_summary(run, out/'training'/kind)
        dump(out/'report.json', report)

    data = diagnostic.stage_val(val_records, out/'_data')
    heights = [box[3]-box[1] for r in val_records for box in r['gt_xyxy']]
    diagnostic.write_csv(out/'gt_height_distribution.csv', [
        dict(group=label, gt_boxes=sum(lo <= h < hi for h in heights)) for lo, hi, label in HEIGHT_BINS])
    ap_rows, error_rows, image_rows, gt_rows = [], [], [], []
    targets = [(kind, run_root/kind/'weights/best.pt', 'main_overall_best') for kind in KINDS]
    targets.append(('staged_joint_stage_best', run_root/'staged/weights/best_joint.pt', 'supplementary_joint_phase'))
    for name, weights, role in targets:
        entry, predictions = diagnostic.evaluate(weights, data, out, name, 960, diagnostic.PROTOCOL)
        diagnostic.verify_capture(predictions, val_records)
        diagnostic.save_predictions(out/f'predictions_{name}_960.jsonl.gz', predictions)
        entry.update(role=role, weights=str(weights), weights_sha256=sha(weights), train_imgsz=960, seed=42)
        report['validation'].append(entry)
        ap_rows.append(dict(model=name, role=role, seed=42, train_imgsz=960, val_imgsz=960,
                            AP50=entry['ap_by_iou']['0.50'], AP75=entry['ap_by_iou']['0.75'],
                            AP50_95=entry['metrics'][PRIMARY]))
        totals, by_image, by_gt = summarize(predictions, name, 960)
        error_rows.extend(totals)
        image_rows.extend(by_image)
        gt_rows.extend(by_gt)
        diagnostic.write_csv(out/'metrics.csv', ap_rows)
        diagnostic.write_csv(out/'error_summary.csv', error_rows)
        diagnostic.write_csv(out/'per_image_errors.csv', image_rows)
        diagnostic.write_csv(out/'per_gt_diagnostics.csv', gt_rows)
        dump(out/'report.json', report)
    values = {r['model']: r['AP50_95'] for r in ap_rows}
    report['comparison_pp'] = dict(staged_minus_frozen=100*(values['staged']-values['frozen']),
                                   staged_minus_raw=100*(values['staged']-values['raw']),
                                   frozen_minus_raw=100*(values['frozen']-values['raw']),
                                   joint_stage_best_minus_frozen=100*(values['staged_joint_stage_best']-values['frozen']))
    reference = json.loads((BUNDLE/'reference_resolution_report.json').read_text())
    report['previous_640_training_reference'] = reference['experiments']
    report['training_resolution_change_at_fixed_960_val_pp'] = {
        kind: 100*(values[kind]-next(r for r in reference['experiments']
                                    if r['model']==kind and r['imgsz']==960)['metrics'][PRIMARY])
        for kind in KINDS}
    from common import csv_rows
    a, b = (csv_rows(run_root/k/'results.csv') for k in ('frozen', 'staged'))
    report['first_30_epochs_frozen_vs_staged_max_abs_ap95'] = max(
        abs(float(x[PRIMARY])-float(y[PRIMARY])) for x, y in zip(a[:30], b[:30]))
    for r in train_records + val_records:
        if sha(r['image']) != r['image_sha256'] or sha(r['label']) != r['label_sha256']:
            raise RuntimeError('An original image or label changed during the experiment.')
    for path, digest in original_hashes.items():
        if sha(path) != digest:
            raise RuntimeError('An original checkpoint/configuration changed: ' + str(path))
    bootstrap(project)
    report['original_data_code_and_reference_checkpoints_unchanged_verified'] = True
    report['status'] = 'complete'
    print('\nFULL-VAL RESULTS, TRAIN=960 / VAL=960 / SEED=42:', flush=True)
    for r in ap_rows:
        print(f'{r["model"]}: AP50={100*r["AP50"]:.3f}%, AP50-95={100*r["AP50_95"]:.3f}%', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=DEFAULT_PROJECT)
    args = parser.parse_args()
    project = args.project.resolve()
    diagnostics = project/'diagnostics'
    diagnostics.mkdir(exist_ok=True)
    lock = (diagnostics/'train960_v1.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('A train960 job is already running. Do not start a second copy.')
    out = diagnostics/('train960_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    snapshot = out/'code_snapshot'
    snapshot.mkdir()
    for p in BUNDLE.iterdir():
        if p.is_file():
            shutil.copy2(p, snapshot/p.name)
    run_root = project/'runs/resolution960_s42_v1'
    report = dict(status='started', package_revision='1.0', train_imgsz=960, val_imgsz=960,
                  seed=42, epochs_per_arm=100, maximum_new_research_epochs=300,
                  resource_check_epochs=3, resource_probes=[], training=[], validation=[],
                  primary_metric=PRIMARY, primary_validation='original full 1000-image val',
                  validation_protocol=diagnostic.PROTOCOL, test_evaluated=False,
                  staged_schedule='30 frozen + 70 joint, continuous optimizer/scheduler/EMA',
                  checkpoint_selection='best full-val AP50-95 over all 100 epochs in each arm',
                  interpretation='Single-seed controlled resolution pilot; no automatic seed expansion or significance claim.')
    start = time.perf_counter()
    try:
        execute(project, out, run_root, report)
    except BaseException:
        report['status'] = 'failed'
        report['error'] = traceback.format_exc()
        raise
    finally:
        for kind in KINDS:
            copy_run_summary(run_root/kind, out/'training'/kind)
            copy_run_summary(out/'_probe_runs'/kind, out/'probe_summaries'/kind)
        report['wall_seconds'] = time.perf_counter()-start
        dump(out/'report.json', report)
        archive = archive_report(out)
        print('\nREPORT STATUS:', report['status'], flush=True)
        print('SEND THIS ZIP:', archive, flush=True)
        print('TRAINED WEIGHTS REMAIN IN:', run_root, flush=True)


if __name__ == '__main__':
    main()
