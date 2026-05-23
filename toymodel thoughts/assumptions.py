import numpy as np

# --- Constants ---
terms_of_trade = 2.15 * 2
climate_benefits = 0.75 * 2
internal_flights = 0.19
cost_factor = 0.5
benefit_em_red = 0.1 * 0.04 / 0.1667
allocation = np.array([0.5, 0.5])



def update_derived():
    global outgoing_flights_per_area, agg_redistribution
    global oil_imp, oil_exp, oil_neutral, forest_benefits
    global participation, donation

    outgoing_flights_per_area = (1 / no_players) * (1 - internal_flights)
    agg_redistribution = benefit_em_red * terms_of_trade / climate_benefits
    oil_imp = climate_benefits / no_players + terms_of_trade / max(no_imp, 1)
    oil_exp = climate_benefits / no_players - terms_of_trade / max(no_exp, 1)
    oil_neutral = climate_benefits / no_players
    forest_benefits = climate_benefits / no_players
    participation = np.ones(no_players)
    donation = sum(participation) / no_players * (1 - retention)

