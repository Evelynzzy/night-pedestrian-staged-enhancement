#!/usr/bin/env python3
"""Evaluate the nine locked best.pt checkpoints on the custom test split."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import time
import traceback
import zipfile

PACKAGE = Path(__file__).resolve().parent
ENGINE = PACKAGE/'engine'
sys.path.insert(0, str(ENGINE))
import common
import run_resolution_diagnostic as diagnostic
from diagnostic_stats import summarize, HEIGHT_BINS
from holdout import inspect_holdout, stage_holdout, COUNTS

SEEDS = (42,0,123)
KINDS = ('raw','frozen','staged')
PROTOCOL = dict(diagnostic.PROTOCOL, split='test')
DEFAULT_PROJECT = Path('/root/autodl-tmp/night_project')


def locked_reference():
    ref = json.loads((PACKAGE/'locked_models.json').read_text())
    if ref['source_test_evaluated'] or common.source_hashes() != ref['engine_sha256']:
        raise RuntimeError('Invalid finalization reference or changed evaluation engine.')
    models = ref['models']
    if len(models)!=9 or {(m['model'],m['seed']) for m in models}!={(k,s) for k in KINDS for s in SEEDS}:
        raise RuntimeError('Expected three methods x three seeds.')
    if ref['validation_protocol'] != diagnostic.PROTOCOL:
        raise RuntimeError('Evaluation settings differ from validation apart from split=test.')
    return ref


def verify_models(project, ref):
    results=[]
    for spec in ref['models']:
        kind,seed=spec['model'],spec['seed']
        run=project/f'runs/resolution960_s{seed}_v1'/kind
        weights=run/'weights/best.pt'
        if weights != project/spec['relative_weights'] or common.sha(weights)!=spec['sha256']:
            raise RuntimeError('A preselected best.pt is missing or changed: '+str(weights))
        cfg,_=common.make_config(project,kind,run)
        cfg['seed']=seed
        complete=common.validate_completed(run,cfg,kind)
        if complete['seed']!=seed:
            raise RuntimeError('Unexpected checkpoint seed.')
        results.append(dict(model=kind,seed=seed,weights=str(weights),sha256=spec['sha256']))
    return results


def aggregate(rows):
    if len(rows)!=9 or {(r['model'],r['seed']) for r in rows}!={(k,s) for k in KINDS for s in SEEDS}:
        raise RuntimeError('Summary requires exactly the nine declared method/seed pairs.')
    summary,paired=[],[]
    for kind in KINDS:
        group=[r for r in rows if r['model']==kind]
        if len(group)!=3 or {r['seed'] for r in group}!=set(SEEDS):
            raise RuntimeError('All three declared seeds must finish before summarizing.')
        entry=dict(model=kind,n_seeds=3)
        for metric in ('AP50','AP75','AP50_95'):
            values=[100*r[metric] for r in group]
            if not all(math.isfinite(v) and 0<=v<=100 for v in values):
                raise RuntimeError('Invalid test metric.')
            entry[metric+'_mean_percent']=statistics.mean(values)
            entry[metric+'_sample_std_pp']=statistics.stdev(values)
        summary.append(entry)
    for seed in SEEDS:
        g={r['model']:r for r in rows if r['seed']==seed}
        for a,b in [('frozen','raw'),('staged','raw'),('staged','frozen')]:
            paired.append(dict(seed=seed,comparison=a+'_minus_'+b,
                               **{m+'_difference_pp':100*(g[a][m]-g[b][m]) for m in ('AP50','AP75','AP50_95')}))
    return summary,paired


def archive_report(out):
    destination=out.with_suffix('.zip')
    with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            relative=p.relative_to(out)
            if p.is_file() and relative.parts[0] not in {'_data','predictions'} and p.suffix not in {'.pt','.pth','.pyc'}:
                z.write(p,str(relative))
    return destination


def execute(project,out,report):
    ref=locked_reference()
    report['environment']=common.bootstrap(project)
    # Weights and protocol are fixed before the test data is opened.
    models=verify_models(project,ref)
    report['locked_models']=models
    common.dump(out/'report.json',report)
    if shutil.disk_usage(project).free<3*1024**3:
        raise RuntimeError('Keep at least 3 GiB free for predictions and reports.')
    records=inspect_holdout(project)
    report['test_counts']=dict(images=len(records),positives=sum(bool(r['gt_xyxy']) for r in records),
                               negatives=sum(not r['gt_xyxy'] for r in records),boxes=sum(len(r['gt_xyxy']) for r in records))
    common.dump(out/'test_inputs.json',records)
    metadata={project/'datasets/night_pedestrian_v1'/name:common.sha(project/'datasets/night_pedestrian_v1'/name)
              for name in ('manifest.csv','annotations/test.json','data.yaml')}
    report['input_metadata_sha256']={str(k):v for k,v in metadata.items()}
    data=stage_holdout(records,out/'_data')
    (out/'predictions').mkdir()
    heights=[box[3]-box[1] for r in records for box in r['gt_xyxy']]
    diagnostic.write_csv(out/'gt_height_distribution.csv',[
        dict(group=label,gt_boxes=sum(lo<=h<hi for h in heights)) for lo,hi,label in HEIGHT_BINS])
    print(f'PRECHECK PASSED: 9 locked best.pt files; {len(records)} test images; no training.',flush=True)
    rows,error_rows,image_rows,gt_rows=[],[],[],[]
    for spec in models:
        kind,seed=spec['model'],spec['seed']
        print(f'FINAL TEST: {kind}, seed={seed}',flush=True)
        report['test_evaluation_started']=True
        common.dump(out/'report.json',report)
        entry,predictions=diagnostic.evaluate(Path(spec['weights']),data,out,f'{kind}_s{seed}',960,PROTOCOL)
        diagnostic.verify_capture(predictions,records)
        prediction_path=out/'predictions'/f'{kind}_s{seed}.jsonl.gz'
        diagnostic.save_predictions(prediction_path,predictions)
        entry.update(model=kind,seed=seed,split='test',weights_sha256=spec['sha256'],
                     predictions_on_server=str(prediction_path))
        report['experiments'].append(entry)
        report['test_evaluated']=True
        row=dict(model=kind,seed=seed,train_imgsz=960,test_imgsz=960,images=len(records),
                 AP50=entry['ap_by_iou']['0.50'],AP75=entry['ap_by_iou']['0.75'],AP50_95=entry['metrics'][common.PRIMARY])
        rows.append(row)
        totals,by_image,by_gt=summarize(predictions,kind,960)
        error_rows.extend(dict(seed=seed,**r) for r in totals)
        image_rows.extend(dict(seed=seed,**r) for r in by_image)
        gt_rows.extend(dict(seed=seed,**r) for r in by_gt)
        diagnostic.write_csv(out/'test_metrics_by_seed.csv',rows)
        diagnostic.write_csv(out/'test_error_summary.csv',error_rows)
        diagnostic.write_csv(out/'test_per_image_errors.csv',image_rows)
        diagnostic.write_csv(out/'test_per_gt_diagnostics.csv',gt_rows)
        common.dump(out/'report.json',report)
        print(f'DONE: {kind} s{seed}, test AP50-95={100*row["AP50_95"]:.4f}%',flush=True)
    summary,paired=aggregate(rows)
    report['summary_three_seeds']=summary
    report['paired_differences']=paired
    report['reference_validation_summary']=ref['validation_summary']
    diagnostic.write_csv(out/'test_summary_three_seeds.csv',summary)
    diagnostic.write_csv(out/'test_paired_differences.csv',paired)
    gap=[]
    for row in rows:
        original=next(s for s in ref['models'] if s['model']==row['model'] and s['seed']==row['seed'])
        gap.append(dict(model=row['model'],seed=row['seed'],
                        test_minus_validation_AP50_95_pp=100*(row['AP50_95']-original['validation_metrics'][common.PRIMARY])))
    diagnostic.write_csv(out/'test_validation_gap.csv',gap)
    for r in records:
        if common.sha(r['image'])!=r['image_sha256'] or common.sha(r['label'])!=r['label_sha256']:
            raise RuntimeError('An original test image/label changed during evaluation.')
    for path,digest in metadata.items():
        if common.sha(path)!=digest:
            raise RuntimeError('Dataset preparation metadata changed.')
    verify_models(project,ref)
    common.bootstrap(project)
    report['fixed_weights_and_original_test_inputs_unchanged_verified']=True
    report['status']='complete'
    print('\nFINAL TEST: THREE-SEED MEAN +/- SAMPLE SD (percentage points)',flush=True)
    for row in summary:
        print(f'{row["model"]}: AP50-95={row["AP50_95_mean_percent"]:.3f}% +/- {row["AP50_95_sample_std_pp"]:.3f}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=DEFAULT_PROJECT)
    args=parser.parse_args()
    project=args.project.resolve()
    diagnostics=project/'diagnostics';diagnostics.mkdir(exist_ok=True)
    with ExitStack() as locks:
        for name in ('train960_v1.lock','confirm960_v1.lock','final_test_v1.lock'):
            handle=locks.enter_context((diagnostics/name).open('a'))
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise SystemExit('A related experiment is running. Do not start a second copy.')
        run_locked(project,diagnostics)


def run_locked(project,diagnostics):
    out=diagnostics/'final_test_v1'
    if out.exists():
        path=out/'report.json'
        previous=json.loads(path.read_text()) if path.is_file() else {}
        if previous.get('status')=='complete' and out.with_suffix('.zip').is_file():
            print('FINAL TEST ALREADY COMPLETE. Reusing the saved report; no evaluation repeated.',flush=True)
            print('SEND THIS ZIP:',out.with_suffix('.zip'),flush=True)
            return
        raise SystemExit('A partial final-test directory exists. Send its report ZIP/log for diagnosis; it will not be overwritten: '+str(out))
    out.mkdir()
    shutil.copytree(PACKAGE,out/'code_snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    report=dict(status='started',package_revision='1.0',started_at=datetime.now().astimezone().isoformat(),
                training_performed=False,test_evaluated=False,test_evaluation_started=False,seeds=list(SEEDS),models=list(KINDS),
                experiments=[],test_protocol=PROTOCOL,imgsz=960,expected_counts=COUNTS,
                dataset='Pre-existing custom nighttime pedestrian test split from BDD100K official val; not the official benchmark test.',
                checkpoint_selection='Existing full-validation best.pt for each method/seed; exact hashes pinned before opening test data.',
                tie_note='All methods keep their existing native best.pt. No substitution with best_joint.pt after inspecting scores.',
                statistics='Arithmetic mean and sample SD across all three seeds; descriptive, not proof of significance/equivalence.',
                supplementary_counts='Fixed confidence thresholds .1/.25 and IoU .5/.75; original-pixel height bins, not COCO AP_small.',
                speed_note='Framework batch-32 evaluation profiling; not a controlled batch-1 deployment benchmark.',
                finalization='Report all nine evaluations. Do not use these test results for subsequent method/parameter selection.',
                archive_note='Full compressed predictions stay on the server in predictions/. The ZIP contains metrics and per-image/per-GT diagnostics.')
    started=time.perf_counter()
    try:execute(project,out,report)
    except BaseException:
        report['status']='failed';report['error']=traceback.format_exc();raise
    finally:
        report['wall_seconds']=time.perf_counter()-started
        common.dump(out/'report.json',report)
        archive=archive_report(out)
        print('\nREPORT STATUS:',report['status'],flush=True)
        print('SEND THIS ZIP:',archive,flush=True)


if __name__=='__main__':main()
