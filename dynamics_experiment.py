"""Matched dynamic-range and measurement-noise benchmark for two MAPK models."""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import contrast_experiment as contrast
import hybrid_experiment as hybrid
from experiment import SCALE, advance, bootdiff, sample
from huang_ferrell import HuangFerrell


GENERATORS = ('Kholodenko', 'Huang-Ferrell')
BANDS = ('low', 'middle', 'high')
BAND_EDGES = np.array([0., .03, .10, .30])
FINE_EDGES = np.array([0., .01, .03, .06, .10, .20, .30])
STRATEGIES = ('repeat3_mean', 'history3', 'hybrid3', 'hybrid700_mkkkp', 'panel3')
COMPARISONS = (('repeat3_mean', 'history3'), ('history3', 'hybrid3'),
               ('panel3', 'hybrid3'), ('panel3', 'hybrid700_mkkkp'),
               ('fixed_selected', 'adaptive'), ('repeat3_mean', 'adaptive'))
OUTPUTS = ('scores.csv', 'paired_bootstrap.csv', 'policy.csv', 'band_diagnostics.csv')


def kholodenko_before(configuration, observation_time, dt=2.):
    state, parameters, inputs, _ = configuration
    ones = np.ones(len(state))
    history = []
    for i in range(4):
        state = advance(state, parameters, inputs[:, i], ones, 1., observation_time/8, dt)
        if i == 3:
            history.append(state.copy())
        state = advance(state, parameters, inputs[:, i], ones, 1., observation_time/8, dt)
        if i >= 2:
            history.append(state.copy())
    return np.stack(history, axis=1)


def kholodenko_simulate(configuration, observation_time, dt=2.):
    _, parameters, inputs, multiplier = configuration
    before = kholodenko_before(configuration, observation_time, dt)
    control, treated = before[:, -1].copy(), before[:, -1].copy()
    control_states, treated_states = [], []
    for _ in range(2):
        control = advance(control, parameters, inputs[:, 4], np.ones(len(control)),
                          1., observation_time/8, dt)
        treated = advance(treated, parameters, inputs[:, 4], multiplier, 1., observation_time/8, dt)
        control_states.append(control.copy())
        treated_states.append(treated.copy())
    treated_future = np.stack(treated_states, axis=1)
    response = np.concatenate((before, treated_future), axis=1) / SCALE
    effect = (np.stack(control_states, axis=1)[:, :, 4] - treated_future[:, :, 4]) / SCALE[4]
    return response, effect, 0.


def scaled_initial(configuration, factor, model=None):
    x, p, u, inh = configuration
    # Scaling the phosphorylated fractions transfers remaining mass to the
    # corresponding unphosphorylated forms, preserving all molecular pools.
    initial = x * factor if model is None else model.initial + factor*(x-model.initial)
    return initial, p, u, inh


def population(generator, model, n, rng, factor, heterogeneity=.15):
    configuration = (sample(n, rng, hetero=heterogeneity) if generator == GENERATORS[0]
                     else model.population(n, rng, heterogeneity=heterogeneity))
    return scaled_initial(configuration, factor, None if generator == GENERATORS[0] else model)


def prehistory(generator, model, configuration, observation_time):
    if generator == GENERATORS[0]:
        return kholodenko_before(configuration, observation_time) / SCALE
    model.set_observation_time(observation_time)
    history = []
    x, p, u, _ = configuration
    for state, parameters, inputs in zip(x, p, u):
        before = model.simulate_before(state, parameters, inputs)
        model.validate_states(before)
        history.append(model.markers(before))
    return np.array(history)


def calibrate(model, n, heterogeneity=.15):
    """Select three distinct protocols using only pre-intervention ranges."""
    records, selected, fine_counts = [], {}, {}
    for generator in GENERATORS:
        rng = np.random.default_rng(1059)
        model_for_generator = None if generator == GENERATORS[0] else model
        base = population(generator, model_for_generator, n, rng, 1., heterogeneity)
        times = (80, 160, 320, 640, 800) if model_for_generator is None else (4, 8, 16, 24, 32)
        candidates, ranges = [], []
        for observation_time in times:
            for factor in (0., .25, 1.):
                history = prehistory(generator, model, scaled_initial(base, factor, model_for_generator), observation_time)
                dynamics = np.ptp(history[:, :, 4], axis=1)
                counts = np.histogram(dynamics, bins=BAND_EDGES)[0]
                row = dict(generator=generator, observation_time_s=observation_time,
                           initial_phosphorylation_scale=factor, n=n,
                           median_range=float(np.median(dynamics)),
                           **{f'{band}_n': int(count) for band, count in zip(BANDS, counts)},
                           outside_n=n-int(counts.sum()), selected_regime='')
                candidates.append(row)
                ranges.append(dynamics)
        # Maximize the sum of calibration occupancy of the assigned bands.
        counts = np.array([[r[f'{band}_n'] for band in BANDS] for r in candidates])
        band_indices, protocol_indices = linear_sum_assignment(-counts.T)
        chosen = []
        for i, j in zip(band_indices, protocol_indices):
            candidates[j]['selected_regime'] = BANDS[i]
            chosen.append(dict(regime=BANDS[i], observation_time_s=candidates[j]['observation_time_s'],
                               initial_phosphorylation_scale=candidates[j]['initial_phosphorylation_scale']))
        selected[generator] = chosen
        fine_counts[generator] = np.histogram(np.concatenate([ranges[j] for j in protocol_indices]),
                                              bins=FINE_EDGES)[0]
        records.extend(candidates)
        print(f'{generator} calibrated protocols:', chosen, flush=True)
    # Fixed poststratification weights from the overlap of the two calibration
    # histograms. Ignore calibration cells with fewer than eight in either model.
    common_counts = np.minimum(fine_counts[GENERATORS[0]], fine_counts[GENERATORS[1]])
    common_counts[common_counts < 8] = 0
    if not common_counts.sum():
        raise ValueError('No common dynamic-range cells in the calibration samples.')
    weights = common_counts / common_counts.sum()
    metadata = dict(calibration_seed=59, calibration_n_per_candidate=n,
                    band_edges=BAND_EDGES.tolist(), fine_edges=FINE_EDGES.tolist(),
                    protocols=selected, fine_counts={g: v.tolist() for g, v in fine_counts.items()},
                    common_weights=weights.tolist())
    return records, metadata


def simulate(generator, model, configuration, observation_time):
    if generator == GENERATORS[0]:
        return kholodenko_simulate(configuration, observation_time)
    model.set_observation_time(observation_time)
    response, effect, error, _ = model.simulate_population(configuration)
    return response, effect, error


def numerical_checks(model, protocols, heterogeneity=.15):
    checks = {}
    for generator in GENERATORS:
        response_error, effect_error, mass_error = 0., 0., 0.
        for protocol in protocols[generator]:
            configuration = population(generator, model, 8, np.random.default_rng(42),
                                       protocol['initial_phosphorylation_scale'], heterogeneity)
            t = protocol['observation_time_s']
            response, effect, err = simulate(generator, model, configuration, t)
            if generator == GENERATORS[0]:
                fine, fine_effect, fine_mass = kholodenko_simulate(configuration, t, dt=1.)
            else:
                model.set_tolerance(1e-9, 1e-14)
                fine, fine_effect, fine_mass = simulate(generator, model, configuration, t)
                model.set_tolerance(1e-7, 1e-12)
            identity_configuration = (*configuration[:3], np.ones(len(response)))
            identity_response, identity_effect, identity_mass = simulate(generator, model, identity_configuration, t)
            assert np.array_equal(identity_response[:, :3], response[:, :3])
            assert np.max(np.abs(identity_effect)) < 1e-12
            response_error = max(response_error, float(np.max(np.abs(response-fine))))
            effect_error = max(effect_error, float(np.max(np.abs(effect-fine_effect))))
            mass_error = max(mass_error, err, fine_mass, identity_mass)
        assert max(response_error, effect_error) < 1e-3
        checks[generator] = dict(response_max_fraction_error=response_error,
                                 effect_max_fraction_error=effect_error, max_mass_error=mass_error)
    return checks


def make_dataset(generator, model, protocols, n, seed, split, heterogeneity):
    responses, effects, contexts, strengths, labels = [], [], [], [], []
    mass_error = 0.
    for i, protocol in enumerate(protocols):
        rng = np.random.default_rng(np.random.SeedSequence([seed, GENERATORS.index(generator), i, split]))
        factor, observation_time = protocol['initial_phosphorylation_scale'], protocol['observation_time_s']
        config = population(generator, model, n, rng, factor, heterogeneity)
        response, effect, error = simulate(generator, model, config, observation_time)
        mass_error = max(mass_error, error)
        responses.append(response)
        effects.append(effect)
        contexts.append(np.column_stack((config[2], config[3], np.full(n, observation_time), np.full(n, factor))))
        strengths.append((1-config[3])[:, None])
        labels.extend([i]*n)
    return dict(response=np.concatenate(responses), effect=np.concatenate(effects),
                context=np.concatenate(contexts), strength=np.concatenate(strengths),
                regime=np.array(labels), mass_error=mass_error)


def fit_strategy(objective, design, data, name, indices, args, seed):
    if objective == 'response':
        return hybrid.fit_strategy(design, data['response'][:, 3:, 4], name, 'trees',
                                   'residual', args, seed, indices)
    return contrast.fit_effect(design[0][name][indices], data['effect'][indices],
                               data['strength'][indices], 'trees', 'scaled', args, seed)


def predict_strategy(objective, model, design, data, name, indices):
    if objective == 'response':
        return hybrid.predict(model, design, name, 'residual', indices)[:, 1]
    return contrast.predict_effect(model, design[0][name][indices], data['strength'][indices], 'scaled')[:, 1]


def target(data, objective):
    return data['response'][:, -1, 4] if objective == 'response' else data['effect'][:, 1]


def range_cells(dynamics, edges):
    cells = np.searchsorted(edges, dynamics, side='right') - 1
    cells[dynamics == edges[-1]] = len(edges)-2
    return cells


def weighted_score(meta, name, err, baseline, cells, weights):
    selected = np.flatnonzero(weights)
    if any(not np.any(cells == i) for i in selected):
        return None
    mse = sum(weights[i]*err[cells == i].mean() for i in selected)
    reference = sum(weights[i]*baseline[cells == i].mean() for i in selected)
    return dict(**meta, features=name, mse=float(mse), rmse=math.sqrt(mse), reference_mse=float(reference),
                skill=float(1-mse/reference) if reference > 0 else None,
                n=int(np.sum(np.isin(cells, selected))))


def weighted_bootstrap(a, b, cells, weights, rng):
    difference = a-b
    estimate = 0.
    replicates = np.zeros(1000)
    for i in np.flatnonzero(weights):
        values = difference[cells == i]
        estimate += weights[i]*values.mean()
        replicates += weights[i]*values[rng.integers(len(values), size=(1000, len(values)))].mean(axis=1)
    return float(estimate), *map(float, np.quantile(replicates, [.025, .975]))


def evaluate(train, test, generator, seed, noise, args, weights):
    rng_noise = np.random.default_rng(np.random.SeedSequence([seed, GENERATORS.index(generator), 9481]))
    rng_boot = np.random.default_rng(np.random.SeedSequence([seed, GENERATORS.index(generator), 7234]))
    designs = [hybrid.measurement_features(data['response'], data['context'], noise, rng_noise)
               for data in (train, test)]
    train_design, test_design = designs
    # Within each assigned protocol the last 20% of training trajectories are
    # used for validation. No measurement or true range is used by the policy.
    fit_mask = np.ones(len(train['regime']), dtype=bool)
    for i in range(len(BANDS)):
        indices = np.flatnonzero(train['regime'] == i)
        fit_mask[indices[int(.8*len(indices)):]] = False
    val_mask = ~fit_mask
    val_regime = train['regime'][val_mask]
    dynamics = np.ptp(test['response'][:, :3, 4], axis=1)
    coarse = range_cells(dynamics, BAND_EDGES)
    fine = range_cells(dynamics, FINE_EDGES)
    scopes = dict(overall=np.ones(len(dynamics), dtype=bool),
                  **{band: coarse == i for i, band in enumerate(BANDS)})
    scores, pairs, policy = [], [], []
    for objective in ('response', 'contrast'):
        meta = dict(seed=seed, generator=generator, objective=objective, noise=noise)
        validation = target(train, objective)[val_mask]
        val_errors = {}
        for name in STRATEGIES:
            model = fit_strategy(objective, train_design, train, name, fit_mask, args, seed)
            predicted = predict_strategy(objective, model, train_design, train, name, val_mask)
            val_errors[name] = (predicted-validation)**2
        selections = {}
        validation_scopes = [('overall', np.ones(len(validation), dtype=bool))]
        validation_scopes.extend((band, val_regime == i) for i, band in enumerate(BANDS))
        for label, mask in validation_scopes:
            losses = {name: float(err[mask].mean()) for name, err in val_errors.items()}
            selections[label] = min(losses, key=losses.get)
            for name, loss in losses.items():
                policy.append(dict(**meta, assigned_regime=label, features=name, validation_mse=loss,
                                   selected=name == selections[label], validation_n=int(mask.sum())))

        predictions = {}
        for name in STRATEGIES:
            model = fit_strategy(objective, train_design, train, name, slice(None), args, seed)
            predictions[name] = predict_strategy(objective, model, test_design, test, name, slice(None))
        predictions['fixed_selected'] = predictions[selections['overall']]
        adaptive = np.empty(len(dynamics))
        for i, band in enumerate(BANDS):
            mask = test['regime'] == i
            adaptive[mask] = predictions[selections[band]][mask]
        predictions['adaptive'] = adaptive
        errors = {name: (p-target(test, objective))**2 for name, p in predictions.items()}
        for label, mask in scopes.items():
            if not mask.any():
                continue
            scope_meta = dict(**meta, scope=label)
            for name, err in errors.items():
                scores.append(hybrid.score_row(scope_meta, name, err[mask], errors['repeat3_mean'][mask]))
            for reference, alternative in COMPARISONS:
                gain, lo, hi = bootdiff(errors[reference][mask], errors[alternative][mask], rng_boot)
                pairs.append(dict(**scope_meta, reference=reference, alternative=alternative,
                                  mse_gain=gain, lo=lo, hi=hi, n=int(mask.sum())))
        scope_meta = dict(**meta, scope='matched')
        matched = weighted_score(scope_meta, 'repeat3_mean', errors['repeat3_mean'], errors['repeat3_mean'], fine, weights)
        if matched is not None:
            for name, err in errors.items():
                scores.append(weighted_score(scope_meta, name, err, errors['repeat3_mean'], fine, weights))
            for reference, alternative in COMPARISONS:
                gain, lo, hi = weighted_bootstrap(errors[reference], errors[alternative], fine, weights, rng_boot)
                pairs.append(dict(**scope_meta, reference=reference, alternative=alternative,
                                  mse_gain=gain, lo=lo, hi=hi, n=matched['n']))
    return scores, pairs, policy


def diagnostics(test, generator, seed):
    dynamics = np.ptp(test['response'][:, :3, 4], axis=1)
    coarse = range_cells(dynamics, BAND_EDGES)
    fine = range_cells(dynamics, FINE_EDGES)
    masks = [('assigned', band, test['regime'] == i) for i, band in enumerate(BANDS)]
    masks += [('actual', band, coarse == i) for i, band in enumerate(BANDS)]
    masks += [('fine', str(i), fine == i) for i in range(len(FINE_EDGES)-1)]
    masks += [('actual', 'outside', dynamics > BAND_EDGES[-1])]
    rows = []
    for grouping, label, mask in masks:
        d = dynamics[mask]
        rows.append(dict(seed=seed, generator=generator, grouping=grouping, label=label, n=len(d),
                         median_range=float(np.median(d)) if len(d) else None,
                         mean_range=float(d.mean()) if len(d) else None,
                         response_sd=float(target(test, 'response')[mask].std()) if len(d) else None,
                         contrast_sd=float(target(test, 'contrast')[mask].std()) if len(d) else None))
    return rows


def summarize(rows):
    keys = ('generator', 'objective', 'noise', 'scope', 'features')
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, group in sorted(grouped.items()):
        weights = np.array([1 if key[3] == 'matched' else r['n'] for r in group])
        mse = float(np.average([r['mse'] for r in group], weights=weights))
        reference = float(np.average([r['reference_mse'] for r in group], weights=weights))
        result.append(dict(zip(keys, key), pooled_rmse=math.sqrt(mse),
                           relative_to_repeat=math.sqrt(mse/reference) if reference > 0 else None,
                           n=sum(r['n'] for r in group), seeds=len(group)))
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [('train-per-regime', 600), ('test-per-regime', 200), ('seeds', 3),
                          ('seed-start', 60), ('trees', 80), ('jobs', 1), ('calibration-n', 128)]:
        parser.add_argument(f'--{name}', type=int, default=default)
    parser.add_argument('--heterogeneity', type=float, default=.15)
    parser.add_argument('--noise', type=float, nargs='+', default=[.01, .03, .08])
    parser.add_argument('--out', default='dynamics_results')
    args = parser.parse_args()
    if (args.train_per_regime < 20 or min(args.test_per_regime, args.seeds, args.trees, args.jobs) < 1
            or args.calibration_n < 32 or args.seed_start < 0 or args.seed_start <= 59 < args.seed_start+args.seeds
            or not math.isfinite(args.heterogeneity) or args.heterogeneity < 0
            or any(not math.isfinite(n) or n < 0 for n in args.noise) or len(set(args.noise)) != len(args.noise)):
        parser.error('Invalid sizes, calibration overlap, heterogeneity, or noise.')
    return args


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = out/'config.json'
    if not config.exists() and any(out.iterdir()):
        raise ValueError(f'Output directory already contains files: {out}')
    if config.exists() and json.loads(config.read_text()) != vars(args):
        raise ValueError(f'Configuration differs from existing run in {out}')
    config.write_text(json.dumps(vars(args), indent=2))
    start = time.time()
    model = HuangFerrell()
    calibration, metadata = calibrate(model, args.calibration_n, args.heterogeneity)
    hybrid.write_rows(out/'calibration.csv', calibration, list(calibration[0]))
    (out/'calibration.json').write_text(json.dumps(metadata, indent=2))
    checks = numerical_checks(model, metadata['protocols'], args.heterogeneity)
    print('Numerical checks:', checks, flush=True)
    weights = np.array(metadata['common_weights'])
    all_rows = {name: [] for name in OUTPUTS}
    mass_errors = []
    for seed in range(args.seed_start, args.seed_start+args.seeds):
        for generator in GENERATORS:
            checkpoint = out/f'seed_{seed}_{generator}.json'
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                result, mass = saved['result'], saved['mass_error']
                print(f'Resuming {generator}, seed={seed}', flush=True)
            else:
                protocols = metadata['protocols'][generator]
                train = make_dataset(generator, model, protocols, args.train_per_regime, seed, 0, args.heterogeneity)
                test = make_dataset(generator, model, protocols, args.test_per_regime, seed, 1, args.heterogeneity)
                mass = max(train['mass_error'], test['mass_error'])
                print(f'{generator} seed={seed} simulated; max mass error={mass:.3g}', flush=True)
                result = {name: [] for name in OUTPUTS}
                result['band_diagnostics.csv'] = diagnostics(test, generator, seed)
                for noise in args.noise:
                    scores, pairs, policy = evaluate(train, test, generator, seed, noise, args, weights)
                    for name, rows in zip(OUTPUTS[:3], (scores, pairs, policy)):
                        result[name].extend(rows)
                    print(f'{generator} seed={seed} noise={noise} complete', flush=True)
                temporary = checkpoint.with_suffix('.tmp')
                temporary.write_text(json.dumps(dict(result=result, mass_error=mass)))
                temporary.replace(checkpoint)
            mass_errors.append(dict(seed=seed, generator=generator, mass_error=mass))
            for name in OUTPUTS:
                all_rows[name].extend(result[name])
    for name, rows in all_rows.items():
        for row in rows:
            for key in ('features', 'reference', 'alternative'):
                if row.get(key) == 'hybrid700_mkkkp':
                    row[key] = 'hybrid_recent_mkkkp'
        hybrid.write_rows(out/name, rows, list(rows[0]))
    summary = summarize(all_rows['scores.csv'])
    hybrid.write_rows(out/'summary.csv', summary, list(summary[0]))
    (out/'run.json').write_text(json.dumps(dict(args=vars(args), checks=checks,
        calibration=metadata, mass_errors=mass_errors, wall_seconds=time.time()-start,
        note='Synthetic IID data. Adaptive policy uses only assigned protocol and known noise, not true range.'), indent=2))
    print(f'Completed {out}', flush=True)


if __name__ == '__main__':
    main()
