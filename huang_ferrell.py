"""SBML-backed Huang–Ferrell model with conserved phosphorylation observables."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import roadrunner
from scipy.integrate import solve_ivp

from experiment import NOM as PREVIOUS_NOM, SCALE as PREVIOUS_SCALE, sample


MODEL_PATH = Path(__file__).parent / 'models/huang_ferrell/BIOMD0000000009.xml'
DEFAULT_OBSERVATION_TIME = 8.


def load_source():
    root = ET.parse(MODEL_PATH).getroot()
    for element in root.iter():
        element.tag = element.tag.split('}')[-1]
    return root.find('model')


def math_value(node, values):
    """Evaluate the small MathML subset used in the original SBML model."""
    if node.tag == 'ci':
        return values[node.text.strip()]
    if node.tag == 'cn':
        return float(node.text)
    if node.tag == 'math':
        return math_value(node[0], values)
    if node.tag != 'apply':
        raise ValueError(f'Unsupported MathML node {node.tag}')
    operation = node[0].tag
    operands = [math_value(child, values) for child in list(node)[1:]]
    if operation == 'times':
        return np.prod(operands, axis=0)
    if operation == 'plus':
        return sum(operands)
    if operation == 'minus':
        return operands[0] - operands[1]
    if operation == 'divide':
        return operands[0] / operands[1]
    raise ValueError(f'Unsupported MathML operation {operation}')


def source_reference():
    """Independently derive concentration ODEs from source stoichiometry and MathML."""
    source = load_source()
    species = [s for s in source.find('listOfSpecies') if 'initialConcentration' in s.attrib]
    names = [s.attrib['id'] for s in species]
    initial = np.array([float(s.attrib['initialConcentration']) for s in species])
    volume = float(source.find('listOfCompartments')[0].attrib['size'])
    reactions = list(source.find('listOfReactions'))
    stoichiometry = np.zeros((len(names), len(reactions)))
    kinetics = []
    for i, reaction in enumerate(reactions):
        for side, sign in [('listOfReactants', -1), ('listOfProducts', 1)]:
            for entry in reaction.find(side):
                stoichiometry[names.index(entry.attrib['species']), i] += sign * float(entry.attrib.get('stoichiometry', 1))
        law = reaction.find('kineticLaw')
        parameters = {p.attrib['id']: float(p.attrib['value']) for p in law.find('listOfParameters')}
        kinetics.append((reaction.attrib['id'], law.find('math'), parameters))

    def rhs(t, state, promoted_parameters=None):
        values = dict(zip(names, state))
        values['compartment'] = volume
        rates = []
        for reaction, expression, parameters in kinetics:
            if promoted_parameters is not None:
                parameters = {name: promoted_parameters[f'{reaction}_{name}'] for name in parameters}
            rates.append(math_value(expression, dict(values, **parameters)))
        return stoichiometry @ np.array(rates) / volume

    return source, names, initial, stoichiometry, rhs


class HuangFerrell:
    def __init__(self, observation_time=DEFAULT_OBSERVATION_TIME,
                 relative_tolerance=1e-7, absolute_tolerance=1e-12):
        self.source = roadrunner.RoadRunner(str(MODEL_PATH))
        self.rr = roadrunner.RoadRunner(self.source.getParamPromotedSBML(self.source.getSBML()))
        self.names = [name.attrib['id'] for name in load_source().find('listOfSpecies')
                      if 'initialConcentration' in name.attrib]
        ids = self.rr.model.getFloatingSpeciesIds()
        self.indices = np.array([ids.index(name) for name in self.names], dtype=np.int32)
        self.initial = self.rr.model.getFloatingSpeciesConcentrations(self.indices).copy()
        self.selections = ['time'] + [f'[{name}]' for name in self.names]
        parameter_names = self.rr.model.getGlobalParameterIds()
        self.parameter_names = parameter_names
        self.parameters = self.rr.model.getGlobalParameterValues().copy()
        self.rate_groups = []
        for i in range(1, 11):
            catalytic = 'k2' if i in (1, 2) else f'k{i}'
            self.rate_groups.append([parameter_names.index(f'r{i}a_a{i}'),
                                     parameter_names.index(f'r{i}a_d{i}'),
                                     parameter_names.index(f'r{i}b_{catalytic}')])
        self.rate_groups = np.array(self.rate_groups)
        self.input_rate = parameter_names.index('r1b_k2')
        self.intervention_rates = [parameter_names.index('r7b_k7'), parameter_names.index('r9b_k9')]
        # All pools include free molecules and every complex containing them.
        self.pools = self.matrix([
            ('E1', 'E1_KKK'), ('E2', 'E2_P_KKK'),
            ('KKK', 'P_KKK', 'E1_KKK', 'E2_P_KKK', 'P_KKK_KK', 'P_KKK_P_KK'),
            ('KK', 'P_KK', 'PP_KK', 'P_KKK_KK', 'P_KKK_P_KK', 'PP_KK_K',
             'PP_KK_P_K', 'KKPase_PP_KK', 'KKPase_P_KK'),
            ('K', 'P_K', 'PP_K', 'PP_KK_K', 'PP_KK_P_K', 'KPase_PP_K', 'KPase_P_K'),
            ('KPase', 'KPase_PP_K', 'KPase_P_K'),
            ('KKPase', 'KKPase_PP_KK', 'KKPase_P_KK'),
        ])
        self.marker_matrix = self.matrix([
            ('P_KKK', 'E2_P_KKK', 'P_KKK_KK', 'P_KKK_P_KK'),
            ('P_KK', 'P_KKK_P_KK', 'KKPase_P_KK'),
            ('PP_KK', 'PP_KK_K', 'PP_KK_P_K', 'KKPase_PP_KK'),
            ('P_K', 'PP_KK_P_K', 'KPase_P_K'),
            ('PP_K', 'KPase_PP_K'),
        ])
        self.marker_pools = [2, 3, 3, 4, 4]
        self.totals = self.pools @ self.initial
        self.set_observation_time(observation_time)
        self.set_tolerance(relative_tolerance, absolute_tolerance)

    def matrix(self, groups):
        return np.array([[float(name in group) for name in self.names] for group in groups])

    def set_tolerance(self, relative, absolute):
        self.rr.integrator.relative_tolerance = relative
        self.rr.integrator.absolute_tolerance = absolute

    def set_observation_time(self, time):
        self.observation_time = time
        self.history_times = (time * .75, time * .875, time)
        self.horizons = (time / 8, time / 4)
        self.input_segment = time / 4

    def population(self, n, rng, ood=False, heterogeneity=.15):
        # Reuse the initial phosphorylation fractions and the distribution of
        # ten independent kinetic multipliers from the previous benchmark.
        x, param, inputs, multiplier = sample(n, rng, ood=ood, hetero=heterogeneity)
        fractions = x / PREVIOUS_SCALE
        states = np.broadcast_to(self.initial, (n, len(self.names))).copy()
        for names, total, active in [
            (('KKK', 'P_KKK'), self.totals[2], fractions[:, 0:1]),
            (('KK', 'P_KK', 'PP_KK'), self.totals[3], fractions[:, 1:3]),
            (('K', 'P_K', 'PP_K'), self.totals[4], fractions[:, 3:5]),
        ]:
            states[:, [self.names.index(name) for name in names]] = total * np.column_stack((1 - active.sum(axis=1), active))
        return states, param / PREVIOUS_NOM, inputs, multiplier

    def rates(self, multipliers, stimulus, intervention):
        values = self.parameters.copy()
        values[self.rate_groups] *= multipliers[:, None]
        values[self.input_rate] *= stimulus
        values[self.intervention_rates] *= intervention
        return values

    def start(self, state, time):
        self.rr.reset()
        self.rr.model.setFloatingSpeciesConcentrations(self.indices, state)
        self.rr.model.setTime(time)

    def segment(self, start, end, points, parameters):
        self.rr.model.setGlobalParameterValues(parameters)
        result = self.rr.simulate(start, end, points, selections=self.selections)
        return np.asarray(result[:, 1:]).copy()

    def markers(self, states):
        return (states @ self.marker_matrix.T) / self.totals[self.marker_pools]

    def validate_states(self, states):
        mass_error = np.max(np.abs(states @ self.pools.T - self.totals) / self.totals)
        if not np.isfinite(states).all() or states.min() < -1e-9 or mass_error > 1e-5:
            raise ValueError(f'Invalid concentrations or conservation error {mass_error:g}')
        return float(mass_error)

    def paired_future(self, state, multipliers, stimulus, intervention):
        time = self.observation_time
        end = time + self.horizons[-1]
        self.start(state, time)
        control = self.segment(time, end, 3, self.rates(multipliers, stimulus, 1.))[1:]
        self.start(state, time)
        treated = self.segment(time, end, 3, self.rates(multipliers, stimulus, intervention))[1:]
        return control, treated

    def simulate_before(self, initial, multipliers, stimulus):
        self.start(initial, 0.)
        before = None
        for i in range(4):
            before = self.segment(i * self.input_segment, (i + 1) * self.input_segment,
                                  3 if i == 3 else 2, self.rates(multipliers, stimulus[i], 1.))
        return before

    def simulate_one(self, initial, multipliers, stimulus, intervention):
        before = self.simulate_before(initial, multipliers, stimulus)
        state = before[-1].copy()
        control, treated = self.paired_future(state, multipliers, stimulus[-1], intervention)
        raw = np.concatenate((before, control, treated))
        mass_error = self.validate_states(raw)
        markers = self.markers(raw)
        return np.concatenate((markers[:3], markers[5:])), markers[3:5, 4] - markers[5:, 4], mass_error, state

    def simulate_population(self, configuration):
        n = len(configuration[0])
        response = np.empty((n, 5, 5))
        contrast = np.empty((n, 2))
        states = np.empty((n, len(self.names)))
        max_mass_error = 0.
        for i, settings in enumerate(zip(*configuration)):
            response[i], contrast[i], error, states[i] = self.simulate_one(*settings)
            max_mass_error = max(max_mass_error, error)
        return response, contrast, max_mass_error, states

    def nominal_oracle(self, states, inputs, interventions):
        response = np.empty((len(states), 2))
        contrast = np.empty_like(response)
        multipliers = np.ones(10)
        max_mass_error = 0.
        for i, (state, stimulus, intervention) in enumerate(zip(states, inputs, interventions)):
            control, treated = self.paired_future(state, multipliers, stimulus, intervention)
            max_mass_error = max(max_mass_error, self.validate_states(np.concatenate((control, treated))))
            response[i] = self.markers(treated)[:, 4]
            contrast[i] = self.markers(control)[:, 4] - response[i]
        return response, contrast, max_mass_error


def validate_source(model):
    source, names, initial, stoichiometry, rhs = source_reference()
    assert names == model.names
    assert np.all(model.pools @ stoichiometry == 0)
    times = np.arange(151.)
    # Original, unmodified SBML with tighter tolerances than the benchmark.
    model.source.integrator.relative_tolerance = 1e-10
    model.source.integrator.absolute_tolerance = 1e-14
    selections = model.selections + ['[KKK_P_norm]', '[KK_PP_norm]', '[K_PP_norm]']
    original = np.asarray(model.source.simulate(0, 150, len(times), selections=selections))
    ref = solve_ivp(rhs, (0, 150), initial, t_eval=times, method='BDF', rtol=1e-10, atol=1e-13)
    assert ref.success, ref.message
    reference = ref.y.T
    error = float(np.max(np.abs(original[:, 1:23] - reference)))
    assert error < 1e-6, error

    # Compare source assignment rules directly, without changing their definitions.
    values = {name: reference[:, i] for i, name in enumerate(names)}
    values['K_PP_norm_max'] = float(source.find('listOfParameters')[0].attrib['value'])
    for rule in source.find('listOfRules'):
        values[rule.attrib['variable']] = math_value(rule.find('math'), values)
    rules = ['KKK_P_norm', 'KK_PP_norm', 'K_PP_norm']
    assigned = np.column_stack([values[name] for name in rules])
    marker_error = float(np.max(np.abs(assigned - original[:, 23:])))
    assert marker_error < 1e-5, marker_error

    # Parameter promotion alone must leave the nominal model unchanged.
    model.set_tolerance(1e-10, 1e-14)
    model.start(initial, 0.)
    promoted = model.segment(0, 150, len(times), model.parameters)
    promotion_error = float(np.max(np.abs(promoted - original[:, 1:23])))
    assert promotion_error < 1e-6, promotion_error
    model.set_tolerance(1e-7, 1e-12)
    nominal_mass_error = model.validate_states(promoted)
    rows = [dict(time_s=float(t), **{f'{name}_sbml': float(original[i, 23+j]) for j,name in enumerate(rules)},
                 **{f'{name}_scipy': float(assigned[i, j]) for j,name in enumerate(rules)})
            for i, t in enumerate(times)]
    return dict(source_state_max_concentration_error=error, source_assignment_max_fraction_error=marker_error,
                parameter_promotion_max_concentration_error=promotion_error,
                nominal_mass_error=nominal_mass_error), rows


def validate_protocol(model):
    configuration = model.population(8, np.random.default_rng(42))
    response, effect, mass_error, _ = model.simulate_population(configuration)
    model.set_tolerance(1e-9, 1e-14)
    fine, fine_effect, fine_mass, _ = model.simulate_population(configuration)
    model.set_tolerance(1e-7, 1e-12)
    identity = (*configuration[:3], np.ones(8))
    identity_response, identity_effect, identity_mass, _ = model.simulate_population(identity)
    assert np.array_equal(response[:, :3], identity_response[:, :3])
    assert np.all(identity_effect == 0)
    response_error = float(np.max(np.abs(response - fine)))
    effect_error = float(np.max(np.abs(effect - fine_effect)))
    assert max(response_error, effect_error) < 1e-4
    checks = dict(tolerance_response_max_fraction_error=response_error,
                  tolerance_effect_max_fraction_error=effect_error,
                  identity_max_effect=0., max_mass_error=max(mass_error, fine_mass, identity_mass))
    checks.update(validate_modified_protocol(model))
    return checks


def validate_modified_protocol(model):
    """Independently check the time-varying input and paired intervention on one draw."""
    _, _, _, _, rhs = source_reference()
    configuration = model.population(1, np.random.default_rng(42))
    initial, multipliers, stimuli, intervention = (values[0] for values in configuration)
    rr_response, rr_effect, _, _ = model.simulate_one(initial, multipliers, stimuli, intervention)

    def integrate(state, start, end, points, parameters):
        rates = dict(zip(model.parameter_names, parameters))
        result = solve_ivp(rhs, (start, end), state, args=(rates,), method='BDF',
                           t_eval=np.linspace(start, end, points), rtol=1e-10, atol=1e-13)
        assert result.success, result.message
        return result.y.T

    state = initial
    for i in range(4):
        before = integrate(state, i*model.input_segment, (i+1)*model.input_segment,
                           3 if i == 3 else 2, model.rates(multipliers, stimuli[i], 1.))
        state = before[-1]
    start = model.observation_time
    end = start + model.horizons[-1]
    control = integrate(state, start, end, 3, model.rates(multipliers, stimuli[-1], 1.))[1:]
    treated = integrate(state, start, end, 3, model.rates(multipliers, stimuli[-1], intervention))[1:]
    raw = np.concatenate((before, control, treated))
    model.validate_states(raw)
    markers = model.markers(raw)
    response = np.concatenate((markers[:3], markers[5:]))
    effect = markers[3:5, 4] - markers[5:, 4]
    response_error = float(np.max(np.abs(response - rr_response)))
    effect_error = float(np.max(np.abs(effect - rr_effect)))
    assert max(response_error, effect_error) < 1e-4
    return dict(modified_protocol_independent_response_error=response_error,
                modified_protocol_independent_effect_error=effect_error)


def timing_calibration(model):
    """Use a separate fixed calibration population and no fitted prediction models."""
    configuration = model.population(256, np.random.default_rng(1049))
    requested_time = model.observation_time
    rows = []
    for time in (1, 2, 4, 8, 12, 24):
        model.set_observation_time(time)
        response, effect, mass_error, _ = model.simulate_population(configuration)
        dynamics = np.ptp(response[:, :3, 4], axis=1)
        rows.append(dict(observation_time_s=time, median_history_range=float(np.median(dynamics)),
                         q95_history_range=float(np.quantile(dynamics, .95)),
                         target_sd=float(response[:, 4, 4].std()), effect_sd=float(effect[:, 1].std()),
                         effect_mean=float(effect[:, 1].mean()), current_mean=float(response[:, 2, 4].mean()),
                         max_mass_error=mass_error))
    model.set_observation_time(requested_time)
    return rows
