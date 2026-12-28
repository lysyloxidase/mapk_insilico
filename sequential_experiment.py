"""Test a three-measurement sequential design and reconstruct hidden kinase states."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import contrast_experiment as contrast
import dynamics_experiment as dynamics
import hybrid_experiment as hybrid
from experiment import bootdiff
from huang_ferrell import HuangFerrell


EARLY_MENU = ('history3', 'early_repeat2', 'early_mkkpp', 'early_mkkkp')
FREE_MENU = dynamics.STRATEGIES
MEASUREMENT_PLANS = tuple(dict.fromkeys((*EARLY_MENU, *FREE_MENU)))
AMBIGUITY = ('low_ambiguity', 'middle_ambiguity', 'high_ambiguity')
PAIRS = (('protocol_early', 'sequential'), ('protocol_free', 'sequential'),
         ('early_repeat2', 'history3'), ('repeat3_mean', 'history3'))
FILES = ('scores.csv', 'paired_bootstrap.csv', 'policy.csv', 'ambiguity_interaction.csv',
         'hidden_scores.csv', 'hidden_paired.csv', 'ambiguity.csv')


def validation_mask(data):
    validation = np.zeros(len(data['regime']), dtype=bool)
    for i in range(len(dynamics.BANDS)):
        indices = np.flatnonzero(data['regime'] == i)
        validation[indices[int(.8*len(indices)):]] = True
    return validation


def measurement_design(data, noise, rng):
    observed, repeats = hybrid.draw_measurements(data['response'], noise, rng)
    context = data['context']
    features, current, mean = hybrid.design_measurements(observed, context, repeats)
    early = observed[:, 0, 4:5]
    pair = (current + repeats[:, :1]) / 2
    features['early_repeat2'] = np.column_stack((context, early, pair))
    features['early_mkkpp'] = np.column_stack((context, early, current, observed[:, 2, 2]))
    features['early_mkkkp'] = np.column_stack((context, early, current, observed[:, 2, 0]))
    return (features, current, mean), early[:, 0], pair


def predict_plans(train, destination, train_design, dest_design, objective, fit, test, args, seed):
    train_features, _, train_pair = train_design
    dest_features, _, dest_pair = dest_design
    predictions = {}
    for plan in MEASUREMENT_PLANS:
        if objective == 'response':
            train_response = train_features if plan != 'early_repeat2' else (train_features[0], train_pair, train_features[2])
            dest_response = dest_features if plan != 'early_repeat2' else (dest_features[0], dest_pair, dest_features[2])
            model = hybrid.fit_strategy(train_response, train['response'][:, 3:, 4], plan,
                                        'trees', 'residual', args, seed, fit)
            predictions[plan] = hybrid.predict(model, dest_response, plan, 'residual', test)[:, 1]
        else:
            model = contrast.fit_effect(train_features[0][plan][fit], train['effect'][fit],
                                        train['strength'][fit], 'trees', 'scaled', args, seed)
            predictions[plan] = contrast.predict_effect(model, dest_features[0][plan][test],
                                                         destination['strength'][test], 'scaled')[:, 1]
    return predictions


def learn_policy(errors, regime, early, fit_regime, fit_early, meta):
    """Learn fixed per-protocol baselines and an early-measurement split per protocol."""
    rules, rows = [], []
    for i, label in enumerate(dynamics.BANDS):
        mask = regime == i
        threshold = float(np.median(fit_early[fit_regime == i]))
        early_side = early > threshold
        eligible = [('protocol_early', EARLY_MENU, mask), ('protocol_free', FREE_MENU, mask),
                    ('early_low', EARLY_MENU, mask & ~early_side),
                    ('early_high', EARLY_MENU, mask & early_side)]
        winners = {}
        for rule, menu, subset in eligible:
            n = int(subset.sum())
            losses = {plan: float(errors[plan][subset].mean()) if n else None for plan in menu}
            fallback = rule.startswith('early_') and n < 20
            winners[rule] = (winners['protocol_early'] if fallback else min(losses, key=losses.get))
            for plan in menu:
                rows.append(dict(**meta, regime=label, rule=rule, features=plan,
                                 selected=plan == winners[rule], n=n, validation_mse=losses[plan],
                                 early_threshold=threshold, fallback=fallback))
        rules.append((threshold, winners))
    return rules, rows


def choose_plans(rules, regime, early):
    """Select prospective acquisitions from the protocol and the first measurement only."""
    decisions = {name: np.empty(len(regime), dtype=object)
                 for name in ('sequential', 'protocol_early', 'protocol_free')}
    for i, (threshold, winners) in enumerate(rules):
        mask = regime == i
        for name in ('protocol_early', 'protocol_free'):
            decisions[name][mask] = winners[name]
        decisions['sequential'][mask] = np.where(early[mask] <= threshold,
                                                 winners['early_low'], winners['early_high'])
    return decisions


def hidden_design(data):
    history = data['response'][:, :3, 4]
    current = np.column_stack((data['context'], history[:, 2]))
    slope = history[:, 2] - history[:, 1]
    curvature = slope - (history[:, 1] - history[:, 0])
    return dict(current=current, current_slope=np.column_stack((current, slope)),
                history=np.column_stack((current, slope, curvature)))


def hidden_state_check(train, test, val, args, seed, generator):
    """Predict upstream markers and stratify by training-estimated residual variability."""
    design, test_design = hidden_design(train), hidden_design(test)
    markers = ('MKKK-P', 'MKK-PP')
    y = train['response'][:, 2, [0, 2]]
    true = test['response'][:, 2, [0, 2]]
    mean_model = hybrid.make_model('trees', args, seed)
    mean_model.fit(design['current'][~val], y[~val])
    residual = ((mean_model.predict(design['current'][val]) - y[val])**2).mean(axis=1)
    spread_model = ExtraTreesRegressor(n_estimators=args.trees, min_samples_leaf=20,
                                       random_state=seed, n_jobs=args.jobs)
    spread_model.fit(design['current'][val], residual)
    val_spread = spread_model.predict(design['current'][val])
    test_spread = spread_model.predict(test_design['current'])
    groups = np.empty(len(true), dtype=int)
    rows = []
    for i, label in enumerate(dynamics.BANDS):
        cuts = np.quantile(val_spread[train['regime'][val] == i], [1/3, 2/3])
        mask = test['regime'] == i
        groups[mask] = np.searchsorted(cuts, test_spread[mask], side='right')
        for j, scope in enumerate(AMBIGUITY):
            cell = mask & (groups == j)
            rows.append(dict(seed=seed, generator=generator, regime=label, scope=scope,
                             threshold_low=float(cuts[0]), threshold_high=float(cuts[1]), n=int(cell.sum()),
                             estimated_mse=float(test_spread[cell].mean()) if cell.any() else None))
    scopes = dict(overall=np.ones(len(true), dtype=bool),
                  **{name: groups == i for i, name in enumerate(AMBIGUITY)})
    predictions = {}
    for name in design:
        model = hybrid.make_model('trees', args, seed)
        model.fit(design[name], y)
        predictions[name] = np.clip(model.predict(test_design[name]), 0, 1)
    scores, pairs = [], []
    rng_boot = np.random.default_rng(np.random.SeedSequence([seed, dynamics.GENERATORS.index(generator), 8012]))
    for scope, mask in scopes.items():
        if not mask.any():
            continue
        baseline = (predictions['current'][mask] - true[mask])**2
        for name, predicted in predictions.items():
            errors = (predicted[mask] - true[mask])**2
            for j, marker in enumerate(markers):
                meta = dict(seed=seed, generator=generator, objective=marker, scope=scope, noise=0.)
                scores.append(hybrid.score_row(meta, name, errors[:, j], baseline[:, j]))
            meta = dict(seed=seed, generator=generator, objective='both', scope=scope, noise=0.)
            scores.append(hybrid.score_row(meta, name, errors.mean(axis=1), baseline.mean(axis=1)))
            if name != 'current':
                gain, lo, hi = bootdiff(baseline.mean(axis=1), errors.mean(axis=1), rng_boot)
                pairs.append(dict(**meta, reference='current', alternative=name,
                                  mse_gain=gain, lo=lo, hi=hi, n=int(mask.sum())))
    return scopes, scores, pairs, rows


def interaction_gain(first, other, bounds, rng):
    """Difference in paired MSE gains between high and low ambiguity."""
    difference = first - other
    low, high = (difference[bounds[name]] for name in (AMBIGUITY[0], AMBIGUITY[2]))
    low_boot = low[rng.integers(len(low), size=(1000, len(low)))].mean(axis=1)
    high_boot = high[rng.integers(len(high), size=(1000, len(high)))].mean(axis=1)
    return float(high.mean()-low.mean()), *map(float, np.quantile(high_boot-low_boot, [.025, .975]))


def evaluate(train, test, val, scopes, generator, seed, noise, args):
    model_index = dynamics.GENERATORS.index(generator)
    rng_noise = np.random.default_rng(np.random.SeedSequence([seed, model_index, 9481]))
    rng_boot = np.random.default_rng(np.random.SeedSequence([seed, model_index, 7234]))
    train_design = measurement_design(train, noise, rng_noise)
    test_design = measurement_design(test, noise, rng_noise)
    rows, pairs, policies, interactions = [], [], [], []
    for objective in ('response', 'contrast'):
        meta = dict(seed=seed, generator=generator, objective=objective, noise=noise)
        predictions = predict_plans(train, train, train_design, train_design, objective, ~val, val, args, seed)
        validation = dynamics.target(train, objective)[val]
        val_errors = {name: (p-validation)**2 for name, p in predictions.items()}
        rules, policy_rows = learn_policy(val_errors, train['regime'][val], train_design[1][val],
                                          train['regime'][~val], train_design[1][~val], meta)
        selected = choose_plans(rules, test['regime'], test_design[1])
        for row in policy_rows:
            i = dynamics.BANDS.index(row['regime'])
            scope = test['regime'] == i
            decision = row['rule']
            if decision in ('early_low', 'early_high'):
                above = test_design[1] > row['early_threshold']
                scope &= above if decision == 'early_high' else ~above
                decision = 'sequential'
            row['test_acquisition_n'] = int(np.sum(scope & (selected[decision] == row['features'])))
        policies.extend(policy_rows)
        predictions = predict_plans(train, test, train_design, test_design, objective,
                                    slice(None), slice(None), args, seed)
        for policy, plans in selected.items():
            chosen = np.empty(len(plans))
            for plan in np.unique(plans):
                mask = plans == plan
                chosen[mask] = predictions[plan][mask]
            predictions[policy] = chosen
        target = dynamics.target(test, objective)
        errors = {name: (p-target)**2 for name, p in predictions.items()}
        for scope, mask in scopes.items():
            if not mask.any():
                continue
            meta_scope = dict(**meta, scope=scope)
            for name, err in errors.items():
                rows.append(hybrid.score_row(meta_scope, name, err[mask], errors['protocol_early'][mask]))
            for reference, alternative in PAIRS:
                gain, lo, hi = bootdiff(errors[reference][mask], errors[alternative][mask], rng_boot)
                pairs.append(dict(**meta_scope, reference=reference, alternative=alternative,
                                  mse_gain=gain, lo=lo, hi=hi, n=int(mask.sum())))
        if scopes[AMBIGUITY[0]].any() and scopes[AMBIGUITY[2]].any():
            for reference in ('early_repeat2', 'repeat3_mean'):
                gain, lo, hi = interaction_gain(errors[reference], errors['history3'], scopes, rng_boot)
                interactions.append(dict(**meta, reference=reference, alternative='history3',
                                         high_minus_low_mse_gain=gain, lo=lo, hi=hi,
                                         n_low=int(scopes[AMBIGUITY[0]].sum()),
                                         n_high=int(scopes[AMBIGUITY[2]].sum())))
    return rows, pairs, policies, interactions


def run_seed(generator, model, protocol, seed, args):
    train = dynamics.make_dataset(generator, model, protocol, args.train_per_regime, seed, 0, .15)
    test = dynamics.make_dataset(generator, model, protocol, args.test_per_regime, seed, 1, .15)
    mass = max(train['mass_error'], test['mass_error'])
    print(f'{generator} seed={seed} simulated; max mass error={mass:.3g}', flush=True)
    val = validation_mask(train)
    scopes, hidden, hidden_pairs, ambiguity = hidden_state_check(train, test, val, args, seed, generator)
    result = {name: [] for name in FILES}
    result['hidden_scores.csv'] = hidden
    result['hidden_paired.csv'] = hidden_pairs
    result['ambiguity.csv'] = ambiguity
    for noise in args.noise:
        rows = evaluate(train, test, val, scopes, generator, seed, noise, args)
        for name, data in zip(FILES[:4], rows):
            result[name].extend(data)
        print(f'{generator} seed={seed} noise={noise} complete', flush=True)
    return result, mass


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [('train-per-regime', 600), ('test-per-regime', 200), ('seeds', 3),
                          ('seed-start', 70), ('trees', 80), ('jobs', 1)]:
        parser.add_argument(f'--{name}', type=int, default=default)
    parser.add_argument('--noise', nargs='+', type=float, default=[.01, .03])
    parser.add_argument('--calibration', default='dynamics_results/calibration.json')
    parser.add_argument('--out', default='sequential_results')
    args = parser.parse_args()
    if (args.train_per_regime < 20 or min(args.test_per_regime, args.seeds, args.trees, args.jobs) < 1
            or args.seed_start < 0 or len(set(args.noise)) != len(args.noise)
            or any(not math.isfinite(n) or n < 0 for n in args.noise)):
        parser.error('Invalid size or noise.')
    return args


def main():
    args = parse_args()
    protocols = json.loads(Path(args.calibration).read_text())['protocols']
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = out/'config.json'
    settings = dict(args=vars(args), protocols=protocols)
    if not config.exists() and any(out.iterdir()):
        raise ValueError(f'Output directory already contains files: {out}')
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError(f'Configuration differs from existing run in {out}')
    config.write_text(json.dumps(settings, indent=2))
    start = time.time()
    model = HuangFerrell()
    checks = dynamics.numerical_checks(model, protocols)
    print('Numerical checks:', checks, flush=True)
    all_rows = {name: [] for name in FILES}
    mass_errors = []
    for seed in range(args.seed_start, args.seed_start+args.seeds):
        for generator in dynamics.GENERATORS:
            checkpoint = out/f'seed_{seed}_{generator}.json'
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                result, mass = saved['result'], saved['mass_error']
                print(f'Resuming {generator}, seed={seed}', flush=True)
            else:
                result, mass = run_seed(generator, model, protocols[generator], seed, args)
                temporary = checkpoint.with_suffix('.tmp')
                temporary.write_text(json.dumps(dict(result=result, mass_error=mass)))
                temporary.replace(checkpoint)
            mass_errors.append(dict(seed=seed, generator=generator, mass_error=mass))
            for name in FILES:
                all_rows[name].extend(result[name])
    for name, rows in all_rows.items():
        if rows:
            hybrid.write_rows(out/name, rows, list(rows[0]))
    for source, output, label in [('scores.csv', 'summary.csv', 'relative_to_protocol_early'),
                                   ('hidden_scores.csv', 'hidden_summary.csv', 'relative_to_current')]:
        summary = dynamics.summarize(all_rows[source])
        for row in summary:
            row[label] = row.pop('relative_to_repeat')
        hybrid.write_rows(out/output, summary, list(summary[0]))
    (out/'run.json').write_text(json.dumps(dict(**settings, checks=checks, mass_errors=mass_errors,
        wall_seconds=time.time()-start,
        note='Synthetic data. Only the early measurement and protocol enter the sequential decision.'), indent=2))
    print(f'Completed {out}', flush=True)


if __name__ == '__main__':
    main()
