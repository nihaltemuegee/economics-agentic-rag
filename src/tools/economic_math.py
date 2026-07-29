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


def percent_change(old_value: float, new_value: float) -> float:
    """Percentage change from `old_value` to `new_value`.

    Raises ValueError instead of letting a ZeroDivisionError escape when
    `old_value` is zero, since a percentage change from zero is undefined.
    """
    if old_value == 0:
        raise ValueError("Old value cannot be zero — percent change from zero is undefined.")
    return ((new_value - old_value) / old_value) * 100


def year_over_year_growth(previous_year: float, current_year: float) -> float:
    """Year-over-year growth: percentage change from last year's value to this year's."""
    return percent_change(previous_year, current_year)


def inflation_rate_from_cpi(previous_cpi: float, current_cpi: float) -> float:
    """Inflation rate implied by two Consumer Price Index readings."""
    return percent_change(previous_cpi, current_cpi)


def real_growth_rate(nominal_growth: float, inflation_rate: float) -> float:
    """Approximate real growth rate: nominal growth minus inflation (both in %).

    This is the common Fisher approximation, not the exact compounding formula —
    accurate enough for typical rates and simple to explain to a beginner.
    """
    return nominal_growth - inflation_rate


def unemployment_rate_change(previous_rate: float, current_rate: float) -> float:
    """Change in the unemployment rate, in percentage points (not a percent change)."""
    return current_rate - previous_rate
