import assumptions as config
import numpy as np


# Computes one-period utilities for each player given participation state vector.
# no_players and retention are the iterated sweep parameters; everything else is
# a model constant read from config.
def compute_utilities(participation, no_players, retention):
    no_imp = no_players // 2
    no_exp = no_players - no_imp

    outgoing_flights_per_area = (1 / no_players) * (1 - config.internal_flights)
    agg_redistribution = config.benefit_em_red * config.terms_of_trade / config.climate_benefits
    oil_imp = config.climate_benefits / no_players + config.terms_of_trade / max(no_imp, 1)
    oil_exp = config.climate_benefits / no_players - config.terms_of_trade / max(no_exp, 1)
    oil_neutral = config.climate_benefits / no_players
    forest_benefits = config.climate_benefits / no_players

    tax_sum = sum(participation) / no_players
    donation = tax_sum * (1 - retention)
    redistribution_effect = tax_sum * agg_redistribution
    climate_benefits = config.benefit_em_red / no_players * tax_sum

    sum_tax_burden = 0
    sum_tax_income = 0
    utilities = []

    for i in range(no_players):
        other_non_participating_sum = sum(
            (1 - participation[j]) * outgoing_flights_per_area / (no_players - 1)
            for j in range(no_players) if j != i
        )
        tax_income = retention * participation[i] * (
            outgoing_flights_per_area + config.internal_flights * 1 / no_players + other_non_participating_sum
        )

        other_participating_sum = sum(
            participation[j] * 2 * outgoing_flights_per_area / (no_players - 1)
            for j in range(no_players) if j != i
        )
        tax_burden = (
            (1 - participation[i]) * other_participating_sum
            + participation[i] * (2 * config.internal_flights / no_players + 2 * outgoing_flights_per_area)
        ) * config.cost_factor

        sum_tax_burden += tax_burden
        sum_tax_income += tax_income

        if i < no_imp:
            gpgi = donation * (config.allocation[0] * oil_imp + config.allocation[1] * forest_benefits)
            utils = tax_income - tax_burden + gpgi + (redistribution_effect / no_imp if no_imp > 0 else 0) + climate_benefits
        elif i < no_imp + no_exp:
            gpgi = donation * (config.allocation[0] * oil_exp + config.allocation[1] * forest_benefits)
            utils = tax_income - tax_burden + gpgi - (redistribution_effect / no_exp if no_exp > 0 else 0) + climate_benefits
        else:
            gpgi = donation * (config.allocation[0] * oil_neutral + config.allocation[1] * forest_benefits)
            utils = tax_income - tax_burden + gpgi + climate_benefits

        utilities.append(utils)

    if abs(sum_tax_burden - sum_tax_income / retention) > 1e-6:
        raise Exception("tax burden mismatch: " + str(sum_tax_burden - sum_tax_income))

    return tuple(utilities)


# Returns (current - deviation) utility for player in state; negative means deviation is profitable
def check_one_shot_deviation_matrix(strategy, state, player, states, state_to_index):
    n_states = len(states)
    player_count = strategy.shape[1]
    transition_matrix = np.zeros((n_states, n_states))
    selection_prob = 1 / player_count

    for state_index in range(n_states):
        for player_index in range(player_count):
            next_state_index = strategy[state_index, player_index]
            transition_matrix[state_index, next_state_index] += selection_prob

    limit_matrix = np.linalg.inv(np.eye(n_states) - config.discount_factor * transition_matrix)

    s_index = state_to_index[tuple(state)]
    next_state_index = strategy[s_index, player]
    next_state = np.array(states[next_state_index])

    no_players = strategy.shape[1]
    utility_vector = np.array([compute_utilities(states[i], no_players, config.retention)[player] for i in range(n_states)])

    next_state_vector = np.zeros(n_states)
    next_state_vector[next_state_index] = 1
    current_utility = float(next_state_vector @ limit_matrix @ utility_vector)

    deviation = next_state.copy()
    deviation[player] = 1 - deviation[player]
    deviation_vector = np.zeros(n_states)
    deviation_vector[state_to_index[tuple(deviation)]] = 1
    deviation_utility = float(deviation_vector @ limit_matrix @ utility_vector)

    return current_utility - deviation_utility


# Cache keyed on (discount_factor, retention, no_players, strategy_bytes) so results stay valid across config changes
_cache = {}


# Iterates strategy by updating profitable deviations until MPE found or max_iter reached
def policy_iterate(strategy, states, state_to_index, max_iter=100):
    path = []
    s = strategy.copy()

    for _ in range(max_iter):
        key = (config.discount_factor, config.retention, config.no_players, s.tobytes())
        if key in _cache:
            result = _cache[key]
            for k in path:
                _cache[k] = result
            return result
        path.append(key)

        improved = False
        for p in range(s.shape[1]):
            for state in states:
                si = state_to_index[state]
                if check_one_shot_deviation_matrix(s, state, p, states, state_to_index) < 0:
                    ns = list(states[s[si, p]])
                    ns[p] = 1 - ns[p]
                    s[si, p] = state_to_index[tuple(ns)]
                    improved = True
                    break
            if improved:
                break

        if not improved:
            result = (True, s.copy())
            for k in path:
                _cache[k] = result
            return result

    result = (False, s.copy())
    for k in path:
        _cache[k] = result
    return result
