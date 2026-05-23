from unittest import result
from config import discount_factor, no_players, outgoing_flights_per_area, internal_flights, cost_factor, retention, allocation, oil_imp, oil_exp, oil_neutral, forest_benefits, agg_redistribution, benefit_em_red, no_exp, no_imp
import numpy as np
import pandas as pd
from IPython.display import display



def compute_utilities(participation):
    tax_sum = sum(participation) / no_players
    donation = tax_sum * (1-retention)
    redistribution_effect = tax_sum * agg_redistribution 
    climate_benefits = benefit_em_red / no_players *tax_sum

    sum_tax_burden = 0
    sum_tax_income = 0

    # utility importing
    tax_income = retention * participation[0] * (outgoing_flights_per_area + internal_flights * 1/no_players +(1-participation[1])*outgoing_flights_per_area/(no_players-1) + (1-participation[2])*outgoing_flights_per_area/(no_players-1))
    tax_burden = ((1-participation[0])*((participation[1]*2*outgoing_flights_per_area/(no_players-1) + participation[2]*2*outgoing_flights_per_area/(no_players-1)))
                + participation[0]*(2*internal_flights/no_players+2*outgoing_flights_per_area)) * cost_factor
    gpgi = donation * (allocation[0] * oil_imp + allocation[1] * forest_benefits)

    sum_tax_burden += tax_burden
    sum_tax_income += tax_income
    imp_utility = tax_income - tax_burden + gpgi + redistribution_effect/no_imp + climate_benefits

    # utility exporting
    tax_income = retention * participation[1] * (outgoing_flights_per_area + internal_flights * 1/no_players +(1-participation[0])*outgoing_flights_per_area/(no_players-1) + (1-participation[2])*outgoing_flights_per_area/(no_players-1))
    tax_burden = ((1-participation[1])*((participation[0]*2*outgoing_flights_per_area/(no_players-1) + participation[2]*2*outgoing_flights_per_area/(no_players-1)))
                + participation[1]*(2*internal_flights/no_players+2*outgoing_flights_per_area)) * cost_factor
    gpgi = donation * (allocation[0] * oil_exp + allocation[1] * forest_benefits)
  
    sum_tax_burden += tax_burden
    sum_tax_income += tax_income
    exp_utility = tax_income - tax_burden + gpgi - redistribution_effect/no_exp+ climate_benefits


    # utility neutral
    tax_income = retention * participation[2] * (outgoing_flights_per_area + internal_flights * 1/no_players +(1-participation[1])*outgoing_flights_per_area/(no_players-1) + (1-participation[0])*outgoing_flights_per_area/(no_players-1))
    tax_burden = ((1-participation[2])*(participation[1]*2*outgoing_flights_per_area/(no_players-1) + participation[0]*2*outgoing_flights_per_area/(no_players-1))
                + participation[2]*(2*internal_flights/no_players+2*outgoing_flights_per_area)) * cost_factor
    gpgi = donation * (allocation[0] * oil_neutral + allocation[1] * forest_benefits)

    sum_tax_burden += tax_burden
    sum_tax_income += tax_income
    
    neutral_utility = tax_income - tax_burden + gpgi + climate_benefits

    if abs(sum_tax_burden - sum_tax_income/retention) > 1e-6:
        raise Exception("Warning: tax burden exceeds tax income by " + str(sum_tax_burden - sum_tax_income))
    return imp_utility, exp_utility, neutral_utility


def write_base_matrix():
    # Tensor with axes: rows=i (Importer 0/1), cols=j (Exporter 0/1), mats=k (Neutral 0/1), utils=(I,E,N)
    util_tensor = np.zeros((2, 2, 2, 3), dtype=float)

    for i in range(2):
        for j in range(2):
            for k in range(2):
                p = np.array([i, j, k], dtype=float)
                u = compute_utilities(p)
                util_tensor[i, j, k, :] = u
    return util_tensor

def display_util_matrix(result):
    # Build two 2x2 matrices with 3D vectors in each cell (no rounding)
    idx = pd.Index(["I=0", "I=1"], name="Importer (i)")
    cols = pd.Index(["E=0", "E=1"], name="Exporter (j)")

    # Ensure no truncation in ou0 cells
    pd.set_option('display.max_colwidth', None)

    for k in [1, 0]:  # first show Neutral=1, then Neutral=0
        data = [[tuple(result[i, j, k, :]) for j in range(2)] for i in range(2)]
        df_vec = pd.DataFrame(data, index=idx, columns=cols)
        print(f"/nMatrix für Neutral = {k} (Einträge sind [I, E, N])")
        display(df_vec)


def check_indiffernce():
    return


def check_if_absorbing(state, strategy, states, state_to_index):
    state = tuple(state)
    # print(strategy)
    for player_index in range(no_players):
        s_index = state_to_index[state]
        next_state_index = strategy[s_index, player_index]
        next_state = states[next_state_index]
        # print("player index",player_index)
        # print("state",state)
        # print("next_state",next_state)
        if state != next_state:
            return False
    return True

# def check_one_shot_deviation(strategy, state, deviation, player, states,state_to_index): #strategy muss ein df sein wenn man das abruft dann ist es (0,1,1) oder so
#     current_utility = compute_utilities(state)[player] * 1/(1 - discount_factor)
#     print("current utility:", current_utility)
#     print("beta = 0",compute_utilities(state)[player])
#     deviation_utility = compute_utilities(deviation)[player]
#     for player_index in range(no_players):
#         # check if players deviate anyway
#         s_index = state_to_index[state]
#         next_state_index = strategy[s_index, player_index]
#         next_state = states[next_state_index]
#         if state != next_state:            
#             return "the state is no MPE anyway"
#         deviation_utility += discount_factor*(1/(3-discount_factor) * compute_utilities(next_state)[player]) 
#     print("deviation utility:", deviation_utility)
#     return current_utility-deviation_utility

# def check_one_shot_deviation_MPE(strategy, state, deviation, player, states,state_to_index):
#     current_utility = compute_utilities(state)[player] * 1/(1 - discount_factor)
#     if player == 1:
#         other_player=2
#     elif player ==2:
#         other_player=1
#     else:
#         return "player 0"
    
#     state_other_deviates = state.copy() 
#     state_other_deviates[other_player] = 1 - state_other_deviates[other_player]

#     state_player_deviates = state.copy()
#     state_player_deviates[player] = 1 - state_player_deviates[player]

#     state_both_deviate = state.copy()
#     state_both_deviate[player] = 1 - state_both_deviate[player]
#     state_both_deviate[other_player] = 1 - state_both_deviate[other_player]
    
    

#     s_index = state_to_index[tuple(deviation)]
#     next_state_index = strategy[s_index, other_player]
#     next_state = states[next_state_index]
#     term4 = 1-abs(next_state[other_player]-deviation[other_player])# Wahrscheinlichkeit, dass nicht abweichung gespielt wird, wenn player abweichung spielt
    
#     s_index = state_to_index[tuple(state_other_deviates)]
#     next_state_index = strategy[s_index, player]
#     next_state = states[next_state_index]    
#     term5 = 1-abs(next_state[player]-deviation[player])# wahrscheinlichkeit, dass nicht abweichung gespielt wird, wenn other player abweicht
    
#     term1 = 1/(1- discount_factor*(1+term4)/3)
#     term2 = 1/(1-discount_factor/3)-1
#     term3 = 1/(1-2/3*discount_factor)
    


#     deviation_utility = (compute_utilities(deviation)[player] * term1
#                              + compute_utilities(state_both_deviate)[player]*(1-term4)*(term2*term3*(1+(1-term5)*1/3*discount_factor*1/(1-discount_factor)))
#                             + compute_utilities(state_other_deviates)[player]*(1-term4)*term5*term2*term3**2 * discount_factor/3
#                            + compute_utilities(state)[player]*(term1 + (1-term4)*term5*term2*discount_factor/3*term3**2*1/(1-discount_factor)))
    

#     return current_utility-deviation_utility


def term4(probability):
    return (1/(1-discount_factor*(2+probability)/3))

def check_one_shot_deviation(strategy, state, player, states,state_to_index):
   
    if player == 1:
        other_player=2
    elif player ==2:
        other_player=1
    else:
        return "player 0"
    
    s_index = state_to_index[tuple(state)]
    starting_state_index = strategy[s_index, player]
    starting_state = states[starting_state_index]
    starting_state = np.array(starting_state)

    deviation = starting_state.copy()
    deviation[player] = 1 - deviation[player]

    state_other_deviates = starting_state.copy() 
    state_other_deviates[other_player] = 1 - state_other_deviates[other_player]

    state_player_deviates = starting_state.copy()
    state_player_deviates[player] = 1 - state_player_deviates[player]    
    
    state_both_deviate = starting_state.copy()
    state_both_deviate[player] = 1 - state_both_deviate[player]
    state_both_deviate[other_player] = 1 - state_both_deviate[other_player]

    s_index = state_to_index[tuple(state_player_deviates)]
    next_state_index = strategy[s_index, other_player]
    next_state = states[next_state_index]
    prob_other_dev = 1-abs(next_state[other_player]-state_player_deviates[other_player])# Wahrscheinlichkeit, dass nicht abweichung gespielt wird, wenn player abweichung spielt
    
    s_index = state_to_index[tuple(starting_state)]
    next_state_index = strategy[s_index, other_player]
    next_state = states[next_state_index]    
    prob_other_nodev = 1-abs(next_state[other_player]-starting_state[other_player])# wahrscheinlichkeit, dass nicht abweichung gespielt wird, wenn player nicht abweichung spielt

    s_index = state_to_index[tuple(state_other_deviates)]
    next_state_index = strategy[s_index, player]
    next_state = states[next_state_index]    
    prob_player_dev = 1-abs(next_state[player]-state_other_deviates[player])# wahrscheinlichkeit, dass nicht abweichung gespielt wird, wenn other other abweicht

    s_index = state_to_index[tuple(starting_state)]
    next_state_index = strategy[s_index, player]
    next_state = states[next_state_index]    
    prob_player_nodev = 1-abs(next_state[player]-starting_state[player])# wahrscheinlichkeit, dass nicht abweichung gespielt wird, wenn other other nicht abweicht
    
    term2 = discount_factor/3
    term1 = 1/(1- term2)
    term3 = 1/(1-2/3*discount_factor)
    term5 = 1/(1-discount_factor*(1+prob_other_dev)/3)


    dev_teil1 = compute_utilities(deviation)[player] * (1/(1-discount_factor*(1+prob_other_dev)/3))
    dev_teil1check = compute_utilities([1,0,1])[player] * term1
    dev_teil2= compute_utilities(state_both_deviate)[player]*(term1*term2*(1-prob_other_dev)*term4(1-prob_player_dev)+term5*term2*term3*(1-prob_other_nodev)*term2*term3*term2*(1-prob_player_dev)*term4(1-prob_other_dev))
    dev_teil2check = compute_utilities([1,1,1])[player]*(term1*term2*1/(1-discount_factor)+term1*term2**3*term3**2*1/(1-discount_factor))
    dev_teil3 =compute_utilities(starting_state)[player]*(term5*term2*term4(prob_other_nodev)+term1*term2*(1-prob_other_dev)*term3*term2*prob_player_dev*term3*term2*prob_other_nodev/(1-discount_factor))
    dev_teil3check = compute_utilities([1,0,0])[player]*(term3*term2*term1)
    
    dev_teil4 = compute_utilities(state_other_deviates)[player]*(term1*term2*(1-prob_other_dev)*term3*term2*prob_player_dev*term4(1-prob_other_nodev)+term5*term2*term3*term2*(1-prob_other_nodev)*term4(prob_player_dev))
    dev_teil4check = compute_utilities([1,1,0])[2]*(term1*term2*term3*term2*term3)

    deviation_utility = (compute_utilities(deviation)[player] * (1/(1-discount_factor*(1+prob_other_dev)/3))
                         + compute_utilities(state_both_deviate)[player]*(term1*term2*(1-prob_other_dev)*term4(1-prob_player_dev)+term5*term2*term3*(1-prob_other_nodev)*term2*term3*term2*(1-prob_player_dev)*term4(1-prob_other_dev))
                         + compute_utilities(starting_state)[player]*(term5*term2*term4(prob_other_nodev)+term1*term2*(1-prob_other_dev)*term3*term2*prob_player_dev*term3*term2*prob_other_nodev/(1-discount_factor))
                         + compute_utilities(state_other_deviates)[player]*(term1*term2*(1-prob_other_dev)*term3*term2*prob_player_dev*term4(1-prob_other_nodev)+term5*term2*term3*term2*(1-prob_other_nodev)*term4(prob_player_dev)))
    # )

    teil1 =compute_utilities(starting_state)[player] * term4(prob_other_nodev)
    teil1check = compute_utilities([1,0,0])[2]*term3
    teil2 =  compute_utilities(state_other_deviates)[player]*(1-prob_other_nodev)*term2*term3*term4(prob_player_dev)
    teil2check = compute_utilities([1,1,0])[2]*term3 *term2*term3
    teil3 = compute_utilities(state_both_deviate)[player]*term3*(1-prob_other_nodev)*term2*term3*term2*(1-prob_player_dev)*term4(1-prob_other_dev)
    teil3check = compute_utilities([1,1,1])[2]*term3*term2*term3*term2*1/(1-discount_factor)
    teil4= compute_utilities(deviation)[player]*(term1*(1-prob_other_nodev)*term2*term1*term2*(1-prob_player_dev)*term1*prob_other_dev)*1/(1 - discount_factor) # wenn das nicht 0 ist dann haben wir ein problem
    if abs(teil4) > 1e-8:
        print("circle, problem teil4 not 0:", teil4)
   

    current_utility = (teil1
                        + teil2
                        + teil3
                        + teil4)
    
    # print("player",player)
    # print("next_state:", starting_state)
    # print("current utility:", current_utility)
    
    # print("deviation utility:", deviation_utility)
    return current_utility-deviation_utility 


def check_one_shot_deviation_matrix(strategy, state, player,states,state_to_index):
    n_states = len(states)
    transition_matrix = np.zeros((n_states, n_states))
    selection_prob = 1 / no_players

    for state_index in range(n_states):  # For each starting state i
        for player_index in range(no_players):  # For each player p
            # Get the destination state j when player p moves from state i
            next_state_index = strategy[state_index, player_index]
            
            # Add the probability of this event to the matrix
            transition_matrix[state_index, next_state_index] += selection_prob

    # Sum_{t=0}^\infty (discount_factor * transition_matrix)^t = (I - discount_factor * transition_matrix)^{-1}
    transition_matrix = transition_matrix.astype(float)
    I = np.eye(n_states)
    # check spectral radius for safety
    limit_matrix = np.linalg.inv(I - discount_factor * transition_matrix)

    # next state
    s_index = state_to_index[tuple(state)]
    next_state_index = strategy[s_index, player]
    next_state = np.array(states[next_state_index])

    # utility vector
    utility_vector = np.zeros(n_states)
    for i in range(n_states):
        utility_vector[i] = compute_utilities(states[i])[player]

   
    next_state_vector = np.zeros(n_states)
    next_state_vector[next_state_index] = 1
    current_utility = float(next_state_vector @ limit_matrix @ utility_vector)

    deviation = next_state.copy()
    deviation[player] = 1 - deviation[player]

    deviation_index = state_to_index[tuple(deviation)]
    deviation_vector = np.zeros(n_states)
    deviation_vector[deviation_index] = 1
    deviation_utility = float(deviation_vector @ limit_matrix @ utility_vector)

    return current_utility-deviation_utility