import ast
import itertools

import numpy as np
import pandas as pd

from config import make_params, default_params


# ======================================================================
# Stage-game utilities  (all parameters come from `p`, a config.Params)
# ======================================================================
def compute_utilities(participation, p=default_params):
    tax_sum = sum(participation) / p.no_players
    donation = tax_sum * (1 - p.retention)
    redistribution_effect = tax_sum * p.agg_redistribution
    climate_benefits = p.benefit_em_red / p.no_players * tax_sum

    sum_tax_burden = 0
    sum_tax_income = 0
    utilities = []

    for i in range(p.no_players):
        other_non_participating_sum = sum(
            (1 - participation[j]) * p.outgoing_flights_per_area / (p.no_players - 1)
            for j in range(p.no_players) if j != i
        )
        tax_income = p.retention * participation[i] * (
            p.outgoing_flights_per_area
            + p.internal_flights * 1 / p.no_players
            + other_non_participating_sum
        )

        other_participating_sum = sum(
            participation[j] * 2 * p.outgoing_flights_per_area / (p.no_players - 1)
            for j in range(p.no_players) if j != i
        )
        tax_burden = (
            (1 - participation[i]) * other_participating_sum
            + participation[i] * (2 * p.internal_flights / p.no_players + 2 * p.outgoing_flights_per_area)
        ) * p.cost_factor

        sum_tax_burden += tax_burden
        sum_tax_income += tax_income

        if i < p.no_imp:                       # importer
            gpgi = donation * (p.allocation[0] * p.oil_imp + p.allocation[1] * p.forest_benefits)
            utils = tax_income - tax_burden + gpgi + (redistribution_effect / p.no_imp if p.no_imp > 0 else 0) + climate_benefits
        elif i < p.no_imp + p.no_exp:          # exporter
            gpgi = donation * (p.allocation[0] * p.oil_exp + p.allocation[1] * p.forest_benefits)
            utils = tax_income - tax_burden + gpgi - (redistribution_effect / p.no_exp if p.no_exp > 0 else 0) + climate_benefits
        else:                                  # neutral
            gpgi = donation * (p.allocation[0] * p.oil_neutral + p.allocation[1] * p.forest_benefits)
            utils = tax_income - tax_burden + gpgi + climate_benefits

        utilities.append(utils)

    if p.retention != 0 and abs(sum_tax_burden - sum_tax_income / p.retention) > 1e-6:
        raise Exception("Warning: tax burden / income mismatch: " + str(sum_tax_burden - sum_tax_income))
    return tuple(utilities)

def compute_utility_matrix(states, p):
    """Stage-game utility of every state for every player. Independent of the
    strategy, so computed once per run."""
    return np.array([compute_utilities(s, p) for s in states])


def compute_limit_matrix(strategy, n_states, p):
    """(I - discount * transition)^-1 for the given strategy. Depends only on the
    strategy, so computed once per strategy instead of per player/state check."""
    transition_matrix = np.zeros((n_states, n_states))
    selection_prob = 1 / p.no_players
    for state_index in range(n_states):
        for player_index in range(p.no_players):
            next_state_index = strategy[state_index, player_index]
            transition_matrix[state_index, next_state_index] += selection_prob
    return np.linalg.inv(np.eye(n_states) - p.discount_factor * transition_matrix)


def check_one_shot_deviation_matrix(strategy, state, player, states, state_to_index,
                                    p=default_params, limit_matrix=None, utility_matrix=None):
    """Long-run utility difference (no-deviation minus one-shot deviation) for
    `player` at `state` under `strategy`. Negative => deviation is profitable.

    `limit_matrix` and `utility_matrix` are reused if supplied; otherwise they are
    computed here (convenient for standalone calls, slower in a loop)."""
    n_states = len(states)
    if limit_matrix is None:
        limit_matrix = compute_limit_matrix(strategy, n_states, p)
    if utility_matrix is None:
        utility_matrix = compute_utility_matrix(states, p)
    utility_vector = utility_matrix[:, player]

    s_index = state_to_index[tuple(state)]
    next_state_index = strategy[s_index, player]
    next_state = np.array(states[next_state_index])

    next_state_vector = np.zeros(n_states)
    next_state_vector[next_state_index] = 1
    current_utility = float(next_state_vector @ limit_matrix @ utility_vector)

    deviation = next_state.copy()
    deviation[player] = 1 - deviation[player]
    deviation_index = state_to_index[tuple(deviation)]
    deviation_vector = np.zeros(n_states)
    deviation_vector[deviation_index] = 1
    deviation_utility = float(deviation_vector @ limit_matrix @ utility_vector)

    return current_utility - deviation_utility


# ======================================================================
# Strategy representation helpers
# ----------------------------------------------------------------------
# A strategy DataFrame has one row per (state, player) with the chosen
# `next_state`. A player may only keep its own bit or flip it.
# ======================================================================
def get_possible_next_states(state, player_index):
    """The two next states a player can choose: keep the bit or flip it."""
    s_flip = list(state)
    s_flip[player_index] = 1 - s_flip[player_index]
    return [state, tuple(s_flip)]


def all_states(no_players):
    return list(itertools.product([0, 1], repeat=no_players))


def random_strategy_df(no_players, rng):
    """Draw one random strategy DataFrame (each player keeps or flips at random)."""
    rows = []
    for state in all_states(no_players):
        for player_index in range(no_players):
            options = get_possible_next_states(state, player_index)
            choice = options[rng.integers(2)]
            rows.append({"state": str(state), "player": player_index, "next_state": str(choice)})
    return pd.DataFrame(rows)


def rebuild_from_df(df, no_players):
    """Rebuild (states, state_to_index, strategy-matrix) from a strategy DataFrame."""
    states = all_states(no_players)
    state_to_index = {s: i for i, s in enumerate(states)}
    strategy = np.zeros((len(states), no_players), dtype=int)
    for _, r in df.iterrows():
        s_idx = state_to_index[ast.literal_eval(r["state"])]
        ns_idx = state_to_index[ast.literal_eval(r["next_state"])]
        strategy[s_idx, int(r["player"])] = ns_idx
    return states, state_to_index, strategy


def update_one_row(df, state, player_index, next_state_tuple):
    mask = (df["state"] == str(state)) & (df["player"] == player_index)
    df.loc[mask, "next_state"] = str(next_state_tuple)
    return df


def strategy_to_hash(df):
    """Canonical hashable representation of a strategy DataFrame."""
    return df.sort_values(by=["state", "player"]).reset_index(drop=True).to_csv(index=False)

def absorbing_states_from_df(df):
    """States in which no player moves: next_state == state for every player.

    These are exactly the absorbing states of the strategy's transition,
    i.e. the candidate steady states / MPE outcomes.
    """
    absorbing = []
    for state, group in df.groupby("state"):
        if (group["next_state"] == state).all():
            absorbing.append(ast.literal_eval(state))
    return absorbing


def absorbing_states_from_csv(path):
    return absorbing_states_from_df(pd.read_csv(path))


def absorbing_states_table(sweep_root="sweep_results"):
    """Scan all saved MPE CSVs and return one row per file with its parameters,
    hit count and absorbing states."""
    import re
    from pathlib import Path
 
    def unslug(s):
        return float(s.replace("p", "."))
 
    rows = []
    for d in sorted(Path(sweep_root).glob("discount_*_ret_*_players_*")):
        disc, ret, players = re.match(r"discount_(.+)_ret_(.+)_players_(.+)", d.name).groups()
        for csv in sorted(d.glob("unique_strategy_*.csv")):
            m = re.match(r"unique_strategy_(\d+)_count_(\d+)", csv.stem)
            absorbing = absorbing_states_from_csv(csv)
            rows.append({
                "no_players": int(unslug(players)),
                "retention": unslug(ret),
                "discount_factor": unslug(disc),
                "strategy_index": int(m.group(1)),
                "count": int(m.group(2)),
                "absorbing_states": absorbing,
                "file": str(csv),
            })
    return pd.DataFrame(rows)



def add_utilities(df, p):
    """Append the stage-game utility of each (state, player) row."""
    utilities = []
    for _, row in df.iterrows():
        state = ast.literal_eval(row["state"])
        player = int(row["player"])
        utilities.append(compute_utilities(state, p)[player])
    result = df.copy()
    result["state_utility"] = utilities
    return result


# ======================================================================
# Policy / strategy iteration
# ======================================================================
def check_convergence(strategy_df, cache, p, max_iterations=100):
    """Best-response (one-shot-deviation) dynamics until a fixed point.

    Returns (is_stable, final_strategy_df). A fixed point with no profitable
    one-shot deviation is an MPE. `cache` maps strategy-hash -> result.
    """
    path = []
    current_df = strategy_df.copy()

    for _ in range(max_iterations):
        current_hash = strategy_to_hash(current_df)
        if current_hash in cache:
            result = cache[current_hash]
            for h in path:
                cache[h] = result
            return result
        path.append(current_hash)

        states, state_to_index, strategy = rebuild_from_df(current_df, p.no_players)
        deviated = False

        for player_index in range(p.no_players):
            for state in states:
                s_index = state_to_index[state]
                current_next_state = states[strategy[s_index, player_index]]

                options = get_possible_next_states(state, player_index)
                deviation_state = options[0] if options[1] == current_next_state else options[1]

                gain = check_one_shot_deviation_matrix(strategy, state, player_index, states, state_to_index, p)
                if gain < 0:  # deviating is profitable -> switch this row
                    current_df = update_one_row(current_df, state, player_index, deviation_state)
                    deviated = True
                    break
            if deviated:
                break

        if not deviated:                       # fixed point reached
            result = (True, current_df)
            for h in path:
                cache[h] = result
            return result

    result = (False, current_df)               # hit the safety limit
    for h in path:
        cache[h] = result
    return result


def run_strategy_iteration(p, sweep, output_dir, seed=0):
    """Run policy iteration from `sweep` random initial strategies and save the
    distinct MPEs found.  Returns a summary dict."""
    from pathlib import Path

    rng = np.random.default_rng(seed)
    unique_mpe = {}        # hash -> {"count", "df"}
    cache = {}

    for _ in range(sweep):
        initial_df = random_strategy_df(p.no_players, rng)
        is_stable, final_df = check_convergence(initial_df, cache, p)
        if is_stable:
            h = strategy_to_hash(final_df)
            if h in unique_mpe:
                unique_mpe[h]["count"] += 1
            else:
                unique_mpe[h] = {"count": 1, "df": final_df}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for f in output_dir.glob("*.csv"):
        f.unlink()

    with (output_dir / "summary.txt").open("w", encoding="utf-8") as f:
        f.write(f"Checked {sweep} random initial strategies.\n")
        f.write(f"Found {len(unique_mpe)} unique MPE.\n\n")
        for idx, data in enumerate(unique_mpe.values()):
            filename = f"unique_strategy_{idx}_count_{data['count']}.csv"
            add_utilities(data["df"], p).to_csv(output_dir / filename, index=False)
            f.write(f"Unique Strategy {idx}: found {data['count']} times (see {filename})\n")

    return {
        "no_players": p.no_players,
        "retention": p.retention,
        "discount_factor": p.discount_factor,
        "sweep": sweep,
        "unique_mpe": len(unique_mpe),
        "output_dir": str(output_dir),
    }
