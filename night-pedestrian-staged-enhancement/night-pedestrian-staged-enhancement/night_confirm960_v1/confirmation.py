"""Seed-specific configs and three-seed result summaries."""
import json
import math
from pathlib import Path
import statistics
import sys

PACKAGE = Path(__file__).resolve().parent
ENGINE = PACKAGE / 'engine'
sys.path.insert(0, str(ENGINE))
import common

SEEDS = (42, 0, 123)
NEW_SEEDS = (0, 123)
KINDS = ('raw', 'frozen', 'staged')
AP_KEYS = ('AP50', 'AP75', 'AP50_95')
SUPPLEMENTARY = 'staged_joint_stage_best'


def trial_path(project, seed, kind):
    if seed not in SEEDS or kind not in KINDS:
        raise ValueError('Only the predeclared seeds and methods are supported.')
    return project / f'runs/resolution960_s{seed}_v1' / kind


def seed_config(project, seed, kind):
    run = trial_path(project, seed, kind)
    cfg, baseline = common.make_config(project, kind, run, probe=False)
    cfg['seed'] = seed
    if (cfg['epochs'], cfg['imgsz'], cfg['batch']) != (100, 960, 32):
        raise RuntimeError('The fixed 960 training protocol changed.')
    return cfg, baseline


def read_reference():
    reference = json.loads((PACKAGE/'seed42_reference.json').read_text())
    if reference['status'] != 'complete' or reference['seed'] != 42 or reference['test_evaluated']:
        raise RuntimeError('Invalid seed-42 reference.')
    if common.source_hashes() != reference['source_sha256']:
        raise RuntimeError('The copied training engine differs from the completed seed-42 experiment.')
    return reference


def verify_seed42(project, reference):
    """Reuse the verified seed-42 runs; never retrain them."""
    completions = []
    for kind in KINDS:
        cfg, _ = seed_config(project, 42, kind)
        run = trial_path(project, 42, kind)
        result = common.validate_completed(run, cfg, kind)
        recorded = next(r for r in reference['training'] if r['kind'] == kind)
        if result['checkpoint_sha256'] != recorded['checkpoint_sha256']:
            raise RuntimeError('Seed-42 weights differ from the uploaded complete result: ' + kind)
        if result['seed'] != 42:
            raise RuntimeError('Unexpected reference seed.')
        completions.append(dict(action='reused_seed42', run=str(run), **result))
    for entry in reference['validation']:
        name = entry['model']
        kind = 'staged' if name == SUPPLEMENTARY else name
        filename = 'best_joint.pt' if name == SUPPLEMENTARY else 'best.pt'
        if common.sha(trial_path(project, 42, kind)/'weights'/filename) != entry['weights_sha256']:
            raise RuntimeError('Reference metrics no longer correspond to the saved weights.')
    return completions


def metric_row(entry, seed, origin):
    name = entry['model']
    values = dict(AP50=float(entry['ap_by_iou']['0.50']), AP75=float(entry['ap_by_iou']['0.75']),
                  AP50_95=float(entry['metrics'][common.PRIMARY]))
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
        raise RuntimeError('Invalid AP values.')
    return dict(model=name, role='supplementary_joint_phase' if name == SUPPLEMENTARY else 'main_overall_best',
                seed=seed, train_imgsz=960, val_imgsz=960, metric_origin=origin, **values)


def aggregate(rows):
    summary, paired = [], []
    for name in (*KINDS, SUPPLEMENTARY):
        group = [r for r in rows if r['model'] == name]
        if len(group) != 3 or {r['seed'] for r in group} != set(SEEDS):
            raise RuntimeError('Exactly seeds 42, 0 and 123 are required before aggregation: ' + name)
        result = dict(model=name, role=group[0]['role'], n_seeds=3)
        for metric in AP_KEYS:
            values = [100 * r[metric] for r in group]
            result[metric+'_mean_percent'] = statistics.mean(values)
            result[metric+'_sample_std_pp'] = statistics.stdev(values)
        summary.append(result)
    for seed in SEEDS:
        group = {r['model']: r for r in rows if r['seed'] == seed}
        for a, b in [('frozen', 'raw'), ('staged', 'raw'), ('staged', 'frozen')]:
            paired.append(dict(seed=seed, comparison=a+'_minus_'+b,
                               **{metric+'_difference_pp': 100*(group[a][metric]-group[b][metric]) for metric in AP_KEYS}))
    return summary, paired
