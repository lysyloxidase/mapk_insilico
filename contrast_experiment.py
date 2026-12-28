"""Predict a paired, simulated MAPK-PP response to a rate perturbation."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from experiment import (NOM, SCALE, bootdiff, numerical_check, sample,
                        simulate_before_intervention, simulate_after_intervention)
from hybrid_experiment import make_model, measurement_features, score_row, write_rows


STRATEGIES = ('context_only', 'current', 'repeat3_mean', 'history3', 'hybrid3',
              'hybrid700_mkkkp', 'panel3', 'full_state')
COMPARISONS = (
    ('context_only', 'history3'),
    ('repeat3_mean', 'history3'),
    ('history3', 'hybrid3'),
    ('history3', 'hybrid700_mkkkp'),
    ('panel3', 'hybrid3'),
    ('panel3', 'hybrid700_mkkkp'),
    ('zero_effect', 'history3'),
    ('zero_effect', 'panel3'),
)
SPLITS = ('IID', 'OOD', 'OOD_strength')
OUTPUTS = ('scores.csv', 'paired_bootstrap.csv', 'targets.csv', 'oracle.csv',
           'zero_condition.csv')


def paired_future(state, parameters, future_input, multiplier, feedback, dt):
    control = simulate_after_intervention(state, parameters, future_input,
                                          np.ones_like(multiplier), feedback, dt)
    treated = simulate_after_intervention(state, parameters, future_input,
                                          multiplier, feedback, dt)
    # Positive values mean a reduction of MAPK-PP by the intervention.
    return (control[:, :, 4] - treated[:, :, 4]) / SCALE[4]


def simulate_pair(configuration, feedback, dt):
    _, parameters, inputs, multiplier = configuration
    before = simulate_before_intervention(configuration, feedback, dt)
    response = paired_future(before[:, -1, :], parameters, inputs[:, 4], multiplier,
                             feedback, dt)
    return before / SCALE, response


def paired_checks(dt, feedback_values):
    checks = numerical_check(dt)
    configuration = sample(16, np.random.default_rng(42))
    x, p, u, multiplier = configuration
    identity = (x, p, u, np.ones_like(multiplier))
    errors = []
    for feedback in feedback_values:
        before, effect = simulate_pair(configuration, feedback, dt)
        _, fine_effect = simulate_pair(configuration, feedback, dt / 2)
        identity_before, identity_effect = simulate_pair(identity, feedback, dt)
        assert np.array_equal(before, identity_before)
        assert np.all(identity_effect == 0)
        errors.append(float(np.max(np.abs(effect - fine_effect))))
    checks['paired_step_halving_max_fraction_error'] = max(errors)
    checks['identical_control_effect'] = 0.
    assert max(errors) < 1e-3, checks
    return checks


def fit_effect(design, target, strength, kind, mode, args, seed):
    model = make_model(kind, args, seed)
    if mode == 'direct':
        model.fit(design, target)
    else:
        # Fit effect per unit of perturbation, with weights matching squared effect loss.
        slope = np.divide(target, strength, out=np.zeros_like(target), where=strength > 0)
        weights = strength[:, 0] ** 2
        if kind == 'ridge':
            model.fit(design, slope, ridge__sample_weight=weights)
        else:
            model.fit(design, slope, sample_weight=weights)
    return model


def predict_effect(model, design, strength, mode):
    prediction = model.predict(design)
    if mode == 'scaled':
        prediction = prediction * strength
    return np.clip(prediction, -1, 1)


def effect_features(before, configuration, noise, rng):
    context = np.column_stack((configuration[2], configuration[3]))
    design, _, _ = measurement_features(before, context, noise, rng)
    design['context_only'] = context
    return design, (1 - configuration[3])[:, None]


def evaluate_scenario(simulations, data, feedback, noise, seed, args, horizons=(100, 200)):
    rng_noise = np.random.default_rng(np.random.SeedSequence([seed, 9481]))
    rng_boot = np.random.default_rng(np.random.SeedSequence([seed, 7234]))
    features = {split: effect_features(simulations[split][0], data[split], noise, rng_noise)
                for split in simulations}
    train_design, train_strength = features['train']
    y = simulations['train'][1]
    # Least-squares effect from perturbation strength alone, constrained through zero.
    strength_coefficient = (train_strength * y).sum(axis=0) / (train_strength ** 2).sum()
    scenario = dict(seed=seed, feedback=feedback, noise=noise)
    scores, pairs, zero_condition = [], [], []

    for kind in ('ridge', 'trees'):
        for mode in ('direct', 'scaled'):
            settings = dict(**scenario, model=kind, target_mode=mode)
            predictions = {split: {} for split in SPLITS}
            for name in STRATEGIES:
                model = fit_effect(train_design[name], y, train_strength, kind, mode, args, seed)
                for split in SPLITS:
                    design, strength = features[split]
                    predictions[split][name] = predict_effect(model, design[name], strength, mode)
                    # Preserve the pre-intervention observations while replacing the
                    # known future rate multiplier with the control value.
                    no_intervention = design[name].copy()
                    no_intervention[:, 5] = 1.
                    null_prediction = predict_effect(model, no_intervention, np.zeros_like(strength), mode)
                    if mode == 'scaled':
                        assert np.all(null_prediction == 0)
                    for h, horizon in enumerate(horizons):
                        zero_condition.append(dict(**settings, split=split, horizon_s=horizon,
                            features=name, mean_abs_effect=float(np.abs(null_prediction[:, h]).mean()),
                            max_abs_effect=float(np.abs(null_prediction[:, h]).max())))

            for split, predictions_by_name in predictions.items():
                target = simulations[split][1]
                strength = features[split][1]
                predictions_by_name['zero_effect'] = np.zeros_like(target)
                predictions_by_name['train_mean'] = np.broadcast_to(y.mean(axis=0), target.shape)
                predictions_by_name['strength_linear'] = np.clip(strength * strength_coefficient, -1, 1)
                for h, horizon in enumerate(horizons):
                    meta = dict(**settings, split=split, horizon_s=horizon)
                    errors = {name: (prediction[:, h] - target[:, h]) ** 2
                              for name, prediction in predictions_by_name.items()}
                    for name, err in errors.items():
                        scores.append(score_row(meta, name, err, errors['zero_effect']))
                    for reference, alternative in COMPARISONS:
                        diff, lo, hi = bootdiff(errors[reference], errors[alternative], rng_boot)
                        pairs.append(dict(**meta, reference=reference, alternative=alternative,
                                          mse_gain=diff, lo=lo, hi=hi, n=len(target)))
    return scores, pairs, zero_condition


def target_diagnostics(simulations, data, feedback, seed, dt):
    targets, oracles = [], []
    for split in SPLITS:
        _, parameters, inputs, multiplier = data[split]
        before, effect = simulations[split]
        state = before[:, -1, :] * SCALE
        nominal = paired_future(state, np.broadcast_to(NOM, parameters.shape), inputs[:, 4],
                                multiplier, feedback, dt)
        for h in range(2):
            meta = dict(seed=seed, feedback=feedback, split=split, horizon_s=100*(h+1))
            y = effect[:, h]
            targets.append(dict(**meta, n=len(y), mean=float(y.mean()), sd=float(y.std()),
                                q05=float(np.quantile(y, .05)), q95=float(np.quantile(y, .95)),
                                negative_fraction=float(np.mean(y < 0)),
                                mean_abs_effect=float(np.abs(y).mean())))
            mse = float(np.mean((nominal[:, h] - y) ** 2))
            oracles.append(dict(**meta, oracle='nominal_parameters_true_state',
                                mse=mse, rmse=math.sqrt(mse), n=len(y)))
    return targets, oracles


def run_seed(seed, args):
    rng = np.random.default_rng(1000 + seed)
    data = {'train': sample(args.train, rng, hetero=args.heterogeneity)}
    for split in SPLITS:
        data[split] = sample(args.test, rng, ood=split == 'OOD', hetero=args.heterogeneity)
    # A separate independently drawn test population has larger perturbations.
    x, p, u, _ = data['OOD_strength']
    data['OOD_strength'] = (x, p, u, rng.uniform(.1, .35, args.test))
    result = {name: [] for name in OUTPUTS}
    for feedback in args.feedback:
        simulations = {split: simulate_pair(configuration, feedback, args.dt)
                       for split, configuration in data.items()}
        targets, oracles = target_diagnostics(simulations, data, feedback, seed, args.dt)
        result['targets.csv'].extend(targets)
        result['oracle.csv'].extend(oracles)
        for noise in args.noise:
            scores, pairs, zero = evaluate_scenario(simulations, data, feedback, noise, seed, args)
            result['scores.csv'].extend(scores)
            result['paired_bootstrap.csv'].extend(pairs)
            result['zero_condition.csv'].extend(zero)
            print(f'seed={seed} feedback={feedback} noise={noise} finished', flush=True)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [('train', 2000), ('test', 600), ('seeds', 5), ('seed-start', 40),
                          ('trees', 100), ('jobs', 1)]:
        parser.add_argument(f'--{name}', type=int, default=default)
    parser.add_argument('--dt', type=float, default=2.)
    parser.add_argument('--heterogeneity', type=float, default=.15)
    parser.add_argument('--feedback', type=float, nargs='+', default=[1.])
    parser.add_argument('--noise', type=float, nargs='+', default=[.03])
    parser.add_argument('--out', default='contrast_results')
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
    checks = paired_checks(args.dt, args.feedback)
    print('Numerical checks:', checks, flush=True)
    all_rows = {name: [] for name in OUTPUTS}
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        checkpoint = out / f'seed_{seed}.json'
        if checkpoint.exists():
            rows = json.loads(checkpoint.read_text())
            print(f'Resuming completed seed {seed}', flush=True)
        else:
            rows = run_seed(seed, args)
            temporary = checkpoint.with_suffix('.tmp')
            temporary.write_text(json.dumps(rows))
            temporary.replace(checkpoint)
        for name in OUTPUTS:
            all_rows[name].extend(rows[name])
    for name, rows in all_rows.items():
        write_rows(out / name, rows, list(rows[0]))
    (out / 'run.json').write_text(json.dumps(dict(args=vars(args), checks=checks,
        wall_seconds=time.time() - start, target='control MAPK-PP minus perturbed MAPK-PP',
        skill_reference='zero_effect', note='Synthetic paired labels; shared noise draws across scenarios.'),
        indent=2))
    print(f'Completed {out}', flush=True)


if __name__ == '__main__':
    main()
