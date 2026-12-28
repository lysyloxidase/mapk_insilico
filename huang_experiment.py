"""Repeat the measurement and intervention benchmarks on BIOMD0000000009."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import roadrunner

import contrast_experiment as contrast
import hybrid_experiment as hybrid
from huang_ferrell import (DEFAULT_OBSERVATION_TIME, MODEL_PATH, HuangFerrell,
                          timing_calibration, validate_protocol, validate_source)


RESPONSE_FILES = (*hybrid.OUTPUTS, 'targets.csv', 'oracle.csv')
CONTRAST_FILES = contrast.OUTPUTS
RESPONSE_STRATEGIES = (*hybrid.FIT_STRATEGIES, 'hybrid700_mkkkp')
RESPONSE_PAIRS = (*hybrid.COMPARISONS, ('history3', 'hybrid700_mkkkp'),
                  ('panel3', 'hybrid700_mkkkp'))
FEATURE_NAMES = {
    'full_state': 'five_markers',
    'hybrid700_mkkkp': 'hybrid_recent_mkkkp',
    'hybrid600_mkkkp': 'hybrid_earlier_mkkkp',
    'hybrid600_mkkpp': 'hybrid_earlier_mkkpp',
}


def diagnostics(seed, split, horizons, response, effect, nominal_response, nominal_effect):
    targets = {'response': [], 'contrast': []}
    oracles = {'response': [], 'contrast': []}
    for objective, truth, nominal in [('response', response[:, 3:, 4], nominal_response),
                                       ('contrast', effect, nominal_effect)]:
        for h, horizon in enumerate(horizons):
            meta = dict(seed=seed, feedback=0., split=split, horizon_s=horizon)
            y = truth[:, h]
            targets[objective].append(dict(**meta, n=len(y), mean=float(y.mean()), sd=float(y.std()),
                q05=float(np.quantile(y, .05)), q95=float(np.quantile(y, .95)),
                negative_fraction=float(np.mean(y < 0)), mean_abs_effect=float(np.abs(y).mean())))
            mse = float(np.mean((nominal[:, h] - y) ** 2))
            oracles[objective].append(dict(**meta, oracle='nominal_parameters_true_state',
                                           mse=mse, rmse=math.sqrt(mse), n=len(y)))
    return targets, oracles


def run_seed(model, seed, args):
    rng = np.random.default_rng(1000 + seed)
    data = {'train': model.population(args.train, rng, heterogeneity=args.heterogeneity)}
    for split in contrast.SPLITS:
        data[split] = model.population(args.test, rng, ood=split == 'OOD', heterogeneity=args.heterogeneity)
    x, p, u, _ = data['OOD_strength']
    data['OOD_strength'] = (x, p, u, rng.uniform(.1, .35, args.test))
    response = {}
    paired = {}
    mass_errors = {}
    result = {'response': {name: [] for name in RESPONSE_FILES},
              'contrast': {name: [] for name in CONTRAST_FILES}}
    for split, configuration in data.items():
        simulated, effect, mass_error, states = model.simulate_population(configuration)
        response[split] = simulated
        paired[split] = (simulated[:, :3], effect)
        mass_errors[split] = mass_error
        if split != 'train':
            nominal_response, nominal_effect, oracle_mass = model.nominal_oracle(states, configuration[2][:, 4], configuration[3])
            mass_errors[f'{split}_oracle'] = oracle_mass
            targets, oracles = diagnostics(seed, split, model.horizons, simulated, effect,
                                           nominal_response, nominal_effect)
            for objective in ('response', 'contrast'):
                if objective == 'response' and split == 'OOD_strength':
                    continue
                result[objective]['targets.csv'].extend(targets[objective])
                result[objective]['oracle.csv'].extend(oracles[objective])
        print(f'seed={seed} split={split} simulated (mass error {mass_error:.2g})', flush=True)

    thresholds = np.quantile(np.ptp(response['train'][:, :3, 4], axis=1), [1/3, 2/3])
    # The response benchmark has two test populations, as in the previous stage.
    response_data = {split: data[split] for split in ('train', 'IID', 'OOD')}
    response_simulations = {split: response[split] for split in response_data}
    for noise in args.noise:
        rows = hybrid.evaluate_scenario(response_simulations, response_data, 0., noise, seed,
            args, thresholds, (0., 1.), horizons=model.horizons,
            fit_strategies=RESPONSE_STRATEGIES, comparisons=RESPONSE_PAIRS)
        for name, records in rows.items():
            result['response'][name].extend(records)
        scores, pairs, zero = contrast.evaluate_scenario(paired, data, 0., noise, seed, args,
                                                         horizons=model.horizons)
        result['contrast']['scores.csv'].extend(scores)
        result['contrast']['paired_bootstrap.csv'].extend(pairs)
        result['contrast']['zero_condition.csv'].extend(zero)
        print(f'seed={seed} noise={noise} models finished', flush=True)
    metadata = dict(seed=seed, thresholds=thresholds.tolist(), mass_errors=mass_errors)
    return result, metadata


def rename_features(rows):
    for row in rows:
        for column in ('features', 'reference', 'alternative', 'candidate'):
            if column in row:
                row[column] = FEATURE_NAMES.get(row[column], row[column])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [('train', 2000), ('test', 600), ('seeds', 5), ('seed-start', 50),
                          ('trees', 100), ('jobs', 1)]:
        parser.add_argument(f'--{name}', type=int, default=default)
    parser.add_argument('--observation-time', type=float, default=DEFAULT_OBSERVATION_TIME)
    parser.add_argument('--heterogeneity', type=float, default=.15)
    parser.add_argument('--noise', type=float, nargs='+', default=[.03, 0.])
    parser.add_argument('--out', default='huang_results')
    args = parser.parse_args()
    if (args.train < 20 or min(args.test, args.seeds, args.trees, args.jobs) < 1
            or args.seed_start < 0 or not math.isfinite(args.observation_time)
            or args.observation_time <= 0 or not math.isfinite(args.heterogeneity)
            or args.heterogeneity < 0 or any(not math.isfinite(x) or x < 0 for x in args.noise)
            or len(set(args.noise)) != len(args.noise)):
        parser.error('Invalid size, observation time, heterogeneity, or noise.')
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
    model = HuangFerrell(args.observation_time)
    checks, source_rows = validate_source(model)
    checks.update(validate_protocol(model))
    hybrid.write_rows(out / 'source_validation.csv', source_rows, list(source_rows[0]))
    calibration = timing_calibration(model)
    hybrid.write_rows(out / 'timing_calibration.csv', calibration, list(calibration[0]))
    selected_time = max(calibration, key=lambda row: row['median_history_range'])['observation_time_s']
    print('Numerical checks:', checks, flush=True)
    print('Calibration time maximizing median history range:', selected_time, flush=True)

    all_rows = {'response': {name: [] for name in RESPONSE_FILES},
                'contrast': {name: [] for name in CONTRAST_FILES}}
    seed_metadata = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        checkpoint = out / f'seed_{seed}.json'
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            result, metadata = saved['result'], saved['metadata']
            print(f'Resuming completed seed {seed}', flush=True)
        else:
            result, metadata = run_seed(model, seed, args)
            temporary = checkpoint.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(result=result, metadata=metadata)))
            temporary.replace(checkpoint)
        seed_metadata.append(metadata)
        for objective, files in result.items():
            for name, rows in files.items():
                all_rows[objective][name].extend(rows)

    for objective, files in all_rows.items():
        folder = out / objective
        folder.mkdir(exist_ok=True)
        for name, rows in files.items():
            rename_features(rows)
            if name == 'strata.csv':
                fields = list(files['scores.csv'][0])
                fields.insert(fields.index('features'), 'dynamics')
            else:
                fields = list(rows[0])
            hybrid.write_rows(folder / name, rows, fields)
    metadata = dict(args=vars(args), source='BIOMD0000000009',
        source_sha256=hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
        roadrunner_version=roadrunner.__version__, checks=checks,
        calibration_selected_time_s=selected_time, history_times_s=model.history_times,
        horizons_s=model.horizons, seed_metadata=seed_metadata, wall_seconds=time.time()-start,
        note='Synthetic data. No explicit negative feedback in this model; feedback column is a compatibility field.')
    (out / 'run.json').write_text(json.dumps(metadata, indent=2))
    print(f'Completed {out}', flush=True)


if __name__ == '__main__':
    main()
