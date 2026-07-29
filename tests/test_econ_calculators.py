import pytest

from src.tools.econ_calculators import (
    calculate_gdp_per_capita,
    calculate_purchasing_power,
    calculate_real_interest_rate,
    calculate_rule_of_72,
)


def test_real_interest_rate():
    assert calculate_real_interest_rate(5, 3) == 2


def test_rule_of_72():
    assert calculate_rule_of_72(8) == pytest.approx(9.0)


def test_rule_of_72_rejects_zero_growth():
    with pytest.raises(ValueError):
        calculate_rule_of_72(0)


def test_purchasing_power():
    result = calculate_purchasing_power(100, 10, 1)
    assert result == pytest.approx(90.91, abs=0.01)


def test_gdp_per_capita():
    assert calculate_gdp_per_capita(1000, 10) == 100


def test_gdp_per_capita_rejects_zero_population():
    with pytest.raises(ValueError):
        calculate_gdp_per_capita(1000, 0)
