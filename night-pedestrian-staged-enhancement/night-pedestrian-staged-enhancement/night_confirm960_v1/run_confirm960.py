#!/usr/bin/env python3
"""Train seeds 0 and 123 for all three methods and summarise all seeds (no test data)."""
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

from confirmation import (PACKAGE, ENGINE, SEEDS, NEW_SEEDS, KINDS, SUPPLEMENTARY, common,
                          read_reference, verify_seed42, seed_config, trial_path, metric_row, aggregate)
import run_resolution_diagnostic as diagnostic
from run_train960 import copy_run_summary, archive_report
from inspect_train import inspect_training_data
from diagnostic_stats import summarize

DEFAULT_PROJECT = Path('/root/autodl-tmp/night_project')


def launch(project, seed, kind, out):
    command = [sys.executable, '-u', str(PACKAGE/'train_seed.py'), '--project', str(project),
               '--seed', str(seed), '--kind', kind]
    print(f'\nSTART TRAINING: {kind}, seed={seed}, time={datetime.now().isoformat(timespec="seconds")}', flush=True)
    with (out/f'train_{kind}_s{seed}.log').open('w', encoding='utf-8') as log:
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
        raise RuntimeError(f'{kind}, seed={seed} failed (exit {code}); no automatic retry or batch reduction.')


def run(project, out, report):
    reference = read_reference()
    report['environment'] = common.bootstrap(project)
    if diagnostic.PROTOCOL != reference['validation_protocol']:
        raise RuntimeError('Validation protocol differs from the completed reference.')
    train_records = inspect_training_data(project)
    val_records = diagnostic.inspect_val(project, ENGINE/'review_manifest.csv')
    common.dump(out/'inputs.json', dict(train=train_records, val=val_records))
    report['training'] = verify_seed42(project, reference)
    pinned = {project/'yolov8n.pt': common.sha(project/'yolov8n.pt'),
              project/'datasets/night_pedestrian_v1/data.yaml': common.sha(project/'datasets/night_pedestrian_v1/data.yaml'),
              project/'runs/baseline_raw_e100_s42/args.yaml': common.sha(project/'runs/baseline_raw_e100_s42/args.yaml')}
    for result in report['training']:
        for relative, digest in result['checkpoint_sha256'].items():
            pinned[Path(result['run'])/relative] = digest
    jobs = []
    for seed in NEW_SEEDS:
        for kind in KINDS:
            cfg, _ = seed_config(project, seed, kind)
            path = trial_path(project, seed, kind)
            done = common.validate_completed(path, cfg, kind) if path.exists() else None
            if done and done['seed'] != seed:
                raise RuntimeError('Existing confirmation run has the wrong seed.')
            jobs.append((seed, kind, path, cfg, done))
    pending = sum(done is None for _, _, _, _, done in jobs)
    if pending and shutil.disk_usage(project).free < 8*1024**3:
        raise RuntimeError('Keep at least 8 GiB free for the new runs and reports.')
    report['pending_new_training_trials'] = pending
    report['new_research_epoch_budget'] = pending*100
    print(f'PRECHECK PASSED: seed42 reused; {pending} new trials, {pending*100} new training epochs.', flush=True)
    print('SETTINGS FIXED. TEST SET WILL NOT BE EVALUATED. ALL THREE SEEDS WILL BE REPORTED.', flush=True)

    rows = [metric_row(entry, 42, 'verified_previous_run') for entry in reference['validation']]
    report['validation'] = [dict(entry, metric_origin='verified_previous_run') for entry in reference['validation']]
    diagnostic.write_csv(out/'metrics_by_seed.csv', rows)
    common.dump(out/'report.json', report)
    data = diagnostic.stage_val(val_records, out/'_data')
    error_rows, image_rows, gt_rows = [], [], []
    for seed, kind, path, cfg, done in jobs:
        action = 'reused_completed_confirmation'
        if done is None:
            launch(project, seed, kind, out)
            action = 'trained_new_confirmation'
        result = common.validate_completed(path, cfg, kind)
        if result['seed'] != seed:
            raise RuntimeError('Completed run contains an unexpected seed.')
        report['training'].append(dict(action=action, run=str(path), **result))
        copy_run_summary(path, out/'training'/f's{seed}'/kind)
        targets = [(kind, path/'weights/best.pt')]
        if kind == 'staged':
            targets.append((SUPPLEMENTARY, path/'weights/best_joint.pt'))
        for name, weights in targets:
            entry, predictions = diagnostic.evaluate(weights, data, out, f'{name}_s{seed}', 960, diagnostic.PROTOCOL)
            diagnostic.verify_capture(predictions, val_records)
            entry.update(model=name, seed=seed, train_imgsz=960, weights=str(weights),
                         weights_sha256=common.sha(weights), metric_origin='new_confirmation_validation')
            diagnostic.save_predictions(out/f'predictions_{name}_s{seed}_960.jsonl.gz', predictions)
            rows.append(metric_row(entry, seed, 'new_confirmation_validation'))
            report['validation'].append(entry)
            totals, by_image, by_gt = summarize(predictions, name, 960)
            error_rows.extend(dict(seed=seed, **r) for r in totals)
            image_rows.extend(dict(seed=seed, **r) for r in by_image)
            gt_rows.extend(dict(seed=seed, **r) for r in by_gt)
            diagnostic.write_csv(out/'metrics_by_seed.csv', rows)
            diagnostic.write_csv(out/'error_summary_new_seeds.csv', error_rows)
            diagnostic.write_csv(out/'per_image_errors_new_seeds.csv', image_rows)
            diagnostic.write_csv(out/'per_gt_diagnostics_new_seeds.csv', gt_rows)
            common.dump(out/'report.json', report)
            print(f'DONE: {name}, seed={seed}, AP50-95={100*rows[-1]["AP50_95"]:.4f}%', flush=True)
    summary, paired = aggregate(rows)
    diagnostic.write_csv(out/'summary_three_seeds.csv', summary)
    diagnostic.write_csv(out/'paired_differences.csv', paired)
    report['summary_three_seeds'] = summary
    report['paired_differences'] = paired
    report['staged_best_epoch'] = [dict(seed=r['seed'], overall_best_epoch=r['overall_best_csv_epoch'],
                                      overall_best_from_joint_stage=r['overall_best_from_joint_stage'])
                                    for r in report['training'] if r['kind']=='staged']
    for r in train_records + val_records:
        if common.sha(r['image']) != r['image_sha256'] or common.sha(r['label']) != r['label_sha256']:
            raise RuntimeError('An original image/label changed during confirmation.')
    for path, digest in pinned.items():
        if common.sha(path) != digest:
            raise RuntimeError('An original weight/configuration changed: ' + str(path))
    common.bootstrap(project)
    read_reference()
    report['original_data_code_and_seed42_weights_unchanged_verified'] = True
    report['status'] = 'complete'
    print('\nTHREE-SEED SUMMARY: mean AP50-95 (%) +/- sample SD (percentage points)', flush=True)
    for row in summary:
        print(f'{row["model"]}: {row["AP50_95_mean_percent"]:.3f} +/- {row["AP50_95_sample_std_pp"]:.3f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=DEFAULT_PROJECT)
    args = parser.parse_args()
    project = args.project.resolve()
    diagnostics = project/'diagnostics'
    diagnostics.mkdir(exist_ok=True)
    locks = []
    # Block concurrent runs of run_train960.py.
    for name in ('train960_v1.lock', 'confirm960_v1.lock'):
        handle = (diagnostics/name).open('a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another 960 experiment is running. Do not start a second copy.')
        locks.append(handle)
    out = diagnostics/('confirm960_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    shutil.copytree(PACKAGE, out/'code_snapshot', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    report = dict(status='started', package_revision='1.0', seeds=list(SEEDS), new_seeds=list(NEW_SEEDS),
                  reused_seed=42, training=[], validation=[], train_imgsz=960, val_imgsz=960,
                  epochs_per_arm=100, batch=32, maximum_new_research_epochs=600,
                  resource_probes_repeated=False,
                  resource_basis='Completed seed42 960/batch32 training on the same 24GB server; unchanged engine.',
                  primary_metric=common.PRIMARY, primary_validation='original full 1000-image val',
                  validation_protocol=diagnostic.PROTOCOL, test_evaluated=False,
                  primary_checkpoint='best.pt from full-val AP50-95 over all 100 epochs',
                  staged_schedule='30 frozen + 70 joint, continuous optimizer/scheduler/EMA',
                  statistics='Three-seed arithmetic mean and sample SD (ddof=1); descriptive, not a significance test.',
                  policy='Report every predeclared seed. No best-seed selection, automatic tuning, or additional seeds.')
    started = time.perf_counter()
    try:
        run(project, out, report)
    except BaseException:
        report['status'] = 'failed'
        report['error'] = traceback.format_exc()
        raise
    finally:
        for seed in SEEDS:
            for kind in KINDS:
                copy_run_summary(trial_path(project, seed, kind), out/'training'/f's{seed}'/kind)
        report['wall_seconds'] = time.perf_counter()-started
        common.dump(out/'report.json', report)
        archive = archive_report(out)
        print('\nREPORT STATUS:', report['status'], flush=True)
        print('SEND THIS ZIP:', archive, flush=True)


if __name__ == '__main__':
    main()
