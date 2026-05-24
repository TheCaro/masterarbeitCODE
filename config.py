from dataclasses import dataclass, field

import numpy as np


# ----------------------------------------------------------------------
# Raw constants (do not depend on the sweep variables)
# ----------------------------------------------------------------------
terms_of_trade = 2.15 * 2
climate_benefits = 0.75 * 2

internal_flights = 0.19          # only intern. international, could be higher
cost_factor = 0.5
benefit_em_red = 0.1 * 0.04 / 0.1667

allocation = np.array([0.5, 0.5])


# ----------------------------------------------------------------------
# Per-sweep parameters
# ----------------------------------------------------------------------
@dataclass
class Params:
    """All model parameters for one sweep combination.

    Everything that used to be a fixed module-level value lives here, so that
    no_players / retention / discount_factor can change between sweep runs.
    """
    no_players: int
    retention: float
    discount_factor: float

    no_imp: int
    no_exp: int
    no_neutral: int

    outgoing_flights_per_area: float
    agg_redistribution: float
    oil_imp: float
    oil_exp: float
    oil_neutral: float
    forest_benefits: float

    # constants, copied in so the compute functions only need `params`
    terms_of_trade: float = terms_of_trade
    climate_benefits: float = climate_benefits
    internal_flights: float = internal_flights
    cost_factor: float = cost_factor
    benefit_em_red: float = benefit_em_red
    allocation: np.ndarray = field(default_factory=lambda: allocation)


def make_params(no_players, retention, discount_factor):
    """Compute all derived parameters once for a given sweep combination."""
    no_imp = no_players // 2
    no_exp = no_players - no_imp
    no_neutral = 0

    outgoing_flights_per_area = (1 / no_players) * (1 - internal_flights)
    agg_redistribution = benefit_em_red * terms_of_trade / climate_benefits

    oil_imp = climate_benefits / no_players + terms_of_trade / max(no_imp, 1)
    oil_exp = climate_benefits / no_players - terms_of_trade / max(no_exp, 1)
    oil_neutral = climate_benefits / no_players
    forest_benefits = climate_benefits / no_players

    return Params(
        no_players=no_players,
        retention=retention,
        discount_factor=discount_factor,
        no_imp=no_imp,
        no_exp=no_exp,
        no_neutral=no_neutral,
        outgoing_flights_per_area=outgoing_flights_per_area,
        agg_redistribution=agg_redistribution,
        oil_imp=oil_imp,
        oil_exp=oil_exp,
        oil_neutral=oil_neutral,
        forest_benefits=forest_benefits,
    )


# Default params (the old fixed 1-importer / 1-exporter setup) for ad-hoc use.
default_params = make_params(no_players=2, retention=0.6, discount_factor=0.9999999999)
