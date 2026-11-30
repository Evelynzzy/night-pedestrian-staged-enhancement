#!/usr/bin/env python3
"""Train one method with seed 0 or 123 using the shared engine."""
import argparse
from pathlib import Path

from confirmation import NEW_SEEDS, KINDS, PACKAGE, common, read_reference, seed_config, trial_path
from train_trial import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=NEW_SEEDS, required=True)
    parser.add_argument('--kind', choices=KINDS, required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    read_reference()
    common.bootstrap(project)
    cfg, baseline = seed_config(project, args.seed, args.kind)
    run = trial_path(project, args.seed, args.kind)
    print(f'CONFIRMATION TRIAL: method={args.kind}, seed={args.seed}, epochs=100, imgsz=960, batch=32', flush=True)
    train(project, args.kind, run, cfg, baseline, probe=False, frozen_epochs=30)
    common.dump(run/'confirmation_wrapper.json', dict(seed=args.seed, kind=args.kind,
                changes_from_seed42='seed and output directory only',
                source_sha256={p.name:common.sha(p) for p in PACKAGE.glob('*.py')}))


if __name__ == '__main__':
    main()
