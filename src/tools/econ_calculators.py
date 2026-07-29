"""Small, dependency-free economics calculators used by the calculator node."""


def calculate_real_interest_rate(nominal_rate: float, inflation_rate: float) -> float:
    """Approximate real interest rate: nominal rate minus inflation rate (both in %)."""
    return nominal_rate - inflation_rate


def calculate_rule_of_72(annual_growth_rate: float) -> float:
    """Years to double a value at a given annual growth rate (in %), via the rule of 72."""
    if annual_growth_rate == 0:
        raise ValueError("Growth rate cannot be zero.")
    return 72 / annual_growth_rate


def calculate_purchasing_power(amount: float, inflation_rate: float, years: float) -> float:
    """Value of `amount` today after `years` of inflation at `inflation_rate` (in %)."""
    if inflation_rate <= -100:
        raise ValueError("Inflation rate cannot be -100% or lower.")
    return amount / ((1 + inflation_rate / 100) ** years)


def calculate_gdp_per_capita(gdp: float, population: float) -> float:
    """GDP per capita = total GDP / population."""
    if population == 0:
        raise ValueError("Population cannot be zero.")
    return gdp / population
