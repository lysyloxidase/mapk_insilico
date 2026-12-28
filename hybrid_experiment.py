"""Equal-budget MAPK measurement experiment with a held-out test set."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiment import bootdiff, features, numerical_check, sample, simulate


HYBRIDS = {
    'hybrid3': (1, 2),  # MAPK-PP at 700 and 800 s, MKK-PP at 800 s
    'hybrid600_mkkpp': (0, 2),
    'hybrid700_mkkkp': (1, 0),
    'hybrid600_mkkkp': (0, 0),
}
FIT_STRATEGIES = ('current', 'history3', 'panel3', 'repeat3', 'repeat3_mean',
                  'full_state', 'hybrid3')
COMPARISONS = (
    ('panel3', 'hybrid3'),
    ('history3', 'hybrid3'),
    ('repeat3_mean', 'hybrid3'),
    ('repeat3_mean', 'history3'),
    ('repeat3', 'repeat3_mean'),
    ('panel3', 'hybrid_selected'),
)
OUTPUTS = ('scores.csv', 'paired_bootstrap.csv', 'strata.csv', 'selection.csv')


def measurement_features(trajectory, context, noise, rng):
    """Share the same noisy observations across strategies; never use future states."""
    observed, repeats = draw_measurements(trajectory, noise, rng)
    return design_measurements(observed, context, repeats)


def draw_measurements(trajectory, noise, rng):
    before = trajectory[:, :3, :]
    observed = before + rng.normal(0, noise, before.shape)
    repeats = before[:, 2, 4:5] + rng.normal(0, noise, (len(before), 2))
    return observed, repeats


def design_measurements(observed, context, repeats):
    current = observed[:, 2, 4:5]
    mean = np.column_stack((current, repeats)).mean(axis=1, keepdims=True)
    design = features(observed, context, repeats)
    design['repeat3_mean'] = np.column_stack((context, mean))
    for name, (earlier, marker) in HYBRIDS.items():
        design[name] = np.column_stack((context, observed[:, earlier, 4],
                                       current, observed[:, 2, marker]))
    return design, current, mean


def make_model(kind, args, seed):
    if kind == 'ridge':
        return make_pipeline(StandardScaler(), Ridge(alpha=10))
    return ExtraTreesRegressor(n_estimators=args.trees, min_samples_leaf=5,
                               max_features=1., random_state=seed, n_jobs=args.jobs)


def baseline(data, name, mode):
    _, current, mean = data
    if mode == 'direct':
        return np.zeros_like(current)
    return mean if name == 'repeat3_mean' else current


def fit_strategy(data, y, name, kind, mode, args, seed, train_slice):
    design, _, _ = data
    model = make_model(kind, args, seed)
    base = baseline(data, name, mode)
    model.fit(design[name][train_slice], (y - base)[train_slice])
    return model


def predict(model, data, name, mode, subset=slice(None)):
    design, _, _ = data
    base = baseline(data, name, mode)
    return np.clip(base[subset] + model.predict(design[name][subset]), 0, 1)


def choose_hybrid(train, y, kind, mode, args, seed):
    """Choose on the last 20% of training trajectories, then refit on all training data."""
    boundary = int(len(y) * .8)
    fit_slice, val_slice = slice(0, boundary), slice(boundary, None)
    losses = {}
    for name in HYBRIDS:
        model = fit_strategy(train, y, name, kind, mode, args, seed, fit_slice)
        prediction = predict(model, train, name, mode, val_slice)
        losses[name] = float(np.mean((prediction[:, 1] - y[val_slice, 1]) ** 2))
    return min(losses, key=losses.get), losses


def score_row(meta, name, errors, reference_errors):
    mse = float(errors.mean())
    denominator = float(reference_errors.mean())
    return dict(**meta, features=name, mse=mse, rmse=math.sqrt(mse),
                reference_mse=denominator,
                skill=1 - mse / denominator if denominator > 0 else None,
                n=len(errors))


def evaluate_scenario(simulations, data, feedback, noise, seed, args, thresholds, support,
                      horizons=(100, 200), fit_strategies=FIT_STRATEGIES,
                      comparisons=COMPARISONS):
    rng_noise = np.random.default_rng(np.random.SeedSequence([seed, 9481]))
    rng_boot = np.random.default_rng(np.random.SeedSequence([seed, 7234]))
    designs = {
        split: measurement_features(trajectory, np.c_[data[split][2], data[split][3]],
                                    noise, rng_noise)
        for split, trajectory in simulations.items()
    }
    y = simulations['train'][:, 3:, 4]
    scores, pairs, strata, selection = [], [], [], []
    scenario = dict(seed=seed, feedback=feedback, noise=noise)
    for kind in ('ridge', 'trees'):
        for mode in ('residual', 'direct'):
            settings = dict(**scenario, model=kind, target_mode=mode)
            selected, losses = choose_hybrid(designs['train'], y, kind, mode, args, seed)
            for name, loss in losses.items():
                selection.append(dict(**settings, candidate=name, validation_mse=loss,
                                      selected=name == selected))
            predictions = {split: {} for split in ('IID', 'OOD')}
            for name in fit_strategies:
                model = fit_strategy(designs['train'], y, name, kind, mode, args, seed, slice(None))
                for split in predictions:
                    predictions[split][name] = predict(model, designs[split], name, mode)
            if selected in fit_strategies:
                for split in predictions:
                    predictions[split]['hybrid_selected'] = predictions[split][selected]
            else:
                model = fit_strategy(designs['train'], y, selected, kind, mode, args, seed, slice(None))
                for split in predictions:
                    predictions[split]['hybrid_selected'] = predict(model, designs[split], selected, mode)

            for split, pred in predictions.items():
                trajectory = simulations[split]
                target = trajectory[:, 3:, 4]
                current = designs[split][1]
                pred['train_mean'] = np.broadcast_to(y.mean(axis=0), target.shape)
                pred['persistence'] = np.broadcast_to(np.clip(current, 0, 1), target.shape)
                dynamics = np.ptp(trajectory[:, :3, 4], axis=1)
                bins = np.searchsorted(thresholds, dynamics, side='right')
                common = (dynamics >= support[0]) & (dynamics <= support[1])
                for h, horizon in enumerate(horizons):
                    meta = dict(**settings, split=split, horizon_s=horizon)
                    errors = {name: (p[:, h] - target[:, h]) ** 2 for name, p in pred.items()}
                    for name, err in errors.items():
                        scores.append(score_row(meta, name, err, errors['train_mean']))
                        for level, label in enumerate(('low', 'middle', 'high')):
                            mask = (bins == level) & common
                            if mask.any():
                                strata.append(score_row(dict(**meta, dynamics=label), name,
                                                        err[mask], errors['train_mean'][mask]))
                    for reference, alternative in comparisons:
                        diff, lo, hi = bootdiff(errors[reference], errors[alternative], rng_boot)
                        pairs.append(dict(**meta, reference=reference, alternative=alternative,
                                          mse_gain=diff, lo=lo, hi=hi, n=len(target)))
    return dict(zip(OUTPUTS, (scores, pairs, strata, selection)))


def run_seed(seed, args):
    rng = np.random.default_rng(1000 + seed)
    data = {split: sample(n, rng, ood=split == 'OOD', hetero=args.heterogeneity)
            for split, n in (('train', args.train), ('IID', args.test), ('OOD', args.test))}
    training = {fb: simulate(data['train'], fb, args.dt) for fb in args.feedback}
    dynamics = {fb: np.ptp(traj[:, :3, 4], axis=1) for fb, traj in training.items()}
    reference = 1. if 1. in dynamics else args.feedback[0]
    thresholds = np.quantile(dynamics[reference], [1 / 3, 2 / 3])
    # When sweeping feedback, limit strata to the overlapping central training range.
    support = (0., 1.)
    if len(dynamics) > 1:
        ranges = [np.quantile(values, [.05, .95]) for values in dynamics.values()]
        support = (max(r[0] for r in ranges), min(r[1] for r in ranges))
    metadata = dict(seed=seed, reference_feedback=reference, thresholds=thresholds.tolist(),
                    common_support=list(support) if support[0] <= support[1] else None)

    result = {name: [] for name in OUTPUTS}
    for fb, train in training.items():
        simulations = dict(train=train, IID=simulate(data['IID'], fb, args.dt),
                           OOD=simulate(data['OOD'], fb, args.dt))
        for noise in args.noise:
            rows = evaluate_scenario(simulations, data, fb, noise, seed, args, thresholds, support)
            for name in OUTPUTS:
                result[name].extend(rows[name])
            print(f'seed={seed} feedback={fb} noise={noise} finished', flush=True)
    return result, metadata


def write_rows(path, rows, fieldnames):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [('train', 2000), ('test', 600), ('seeds', 5), ('seed-start', 30),
                          ('trees', 100), ('jobs', 1)]:
        parser.add_argument(f'--{name}', type=int, default=default)
    parser.add_argument('--dt', type=float, default=2.)
    parser.add_argument('--heterogeneity', type=float, default=.15)
    parser.add_argument('--feedback', type=float, nargs='+', default=[1.])
    parser.add_argument('--noise', type=float, nargs='+', default=[.03])
    parser.add_argument('--out', default='hybrid_results')
    args = parser.parse_args()
    continuous = [args.dt, args.heterogeneity, *args.feedback, *args.noise]
    if (args.train < 20 or min(args.test, args.seeds, args.trees, args.jobs) < 1
            or args.seed_start < 0 or not all(math.isfinite(x) for x in continuous)
            or args.dt <= 0 or min(continuous[1:]) < 0):
        parser.error('Invalid sizes or scenario parameters; train must be at least 20.')
    if len(set(args.feedback)) != len(args.feedback) or len(set(args.noise)) != len(args.noise):
        parser.error('Feedback and noise values must be unique.')
    return args


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = out / 'config.json'
    if not config.exists() and any(out.iterdir()):
        raise ValueError(f'Output directory already contains files: {out}')
    if config.exists() and json.loads(config.read_text()) != vars(args):
        raise ValueError(f'Configuration differs from existing run in {out}')
    config.write_text(json.dumps(vars(args), indent=2))
    start = time.time()
    checks = numerical_check(args.dt)
    print('Numerical checks:', checks, flush=True)

    all_rows = {name: [] for name in OUTPUTS}
    metadata = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        checkpoint = out / f'seed_{seed}.json'
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            rows, meta = saved['rows'], saved['metadata']
            print(f'Resuming completed seed {seed}', flush=True)
        else:
            rows, meta = run_seed(seed, args)
            temporary = checkpoint.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(rows=rows, metadata=meta)))
            temporary.replace(checkpoint)
        metadata.append(meta)
        for name in OUTPUTS:
            all_rows[name].extend(rows[name])
    for name, rows in all_rows.items():
        if name == 'strata.csv':
            fields = list(all_rows['scores.csv'][0])
            fields.insert(fields.index('features'), 'dynamics')
        else:
            fields = list(rows[0])
        write_rows(out / name, rows, fields)
    (out / 'run.json').write_text(json.dumps(dict(args=vars(args), checks=checks,
        strata=metadata, wall_seconds=time.time() - start,
        note='Synthetic data. Bootstrap conditional on fitted models. Noise draws shared across scenarios.'), indent=2))
    print(f'Completed {out}', flush=True)


if __name__ == '__main__':
    main()
