import numpy as np


# parameters

no_imp = 1
no_exp = 1
no_neutral = 0
no_players = no_imp + no_exp + no_neutral

# oil reward fund
terms_of_trade = 2.15*2
climate_benefits = 0.75*2

internal_flights = 0.19 #only intern international, could be higher
outgoing_flights_per_area = (1/(no_players)) * (1-internal_flights)
cost_factor = 0.5
benefit_em_red = 0.1 * 0.04 / 0.1667
agg_redistribution = benefit_em_red * terms_of_trade / climate_benefits


oil_imp = climate_benefits/(no_players) + terms_of_trade/no_imp 
oil_exp = climate_benefits/(no_players) - terms_of_trade/no_exp
oil_neutral = climate_benefits/(no_players)

# forest conservation reward fund
forest_benefits = climate_benefits/no_players

retention = 0.6
allocation = np.array([0.5,0.5])
participation = np.ones(no_players)
tax_sum = sum(participation) / no_players
donation = tax_sum * (1-retention)

discount_factor = 0#.9999999999