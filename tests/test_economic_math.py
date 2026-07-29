import pytest

from src.tools.economic_math import (
    calculate_gdp_per_capita,
    calculate_purchasing_power,
    calculate_real_interest_rate,
    calculate_rule_of_72,
    inflation_rate_from_cpi,
    percent_change,
    real_gdp_growth,
    unemployment_rate_change,
    year_over_year_growth,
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


def test_percent_change():
    assert percent_change(100, 110) == pytest.approx(10.0)


def test_percent_change_handles_decrease():
    assert percent_change(100, 80) == pytest.approx(-20.0)


def test_percent_change_rejects_zero_old_value():
    with pytest.raises(ValueError):
        percent_change(0, 50)


def test_year_over_year_growth():
    assert year_over_year_growth(current_value=110, previous_value=100) == pytest.approx(10.0)


def test_year_over_year_growth_rejects_zero_previous_value():
    with pytest.raises(ValueError):
        year_over_year_growth(current_value=50, previous_value=0)


def test_inflation_rate_from_cpi():
    assert inflation_rate_from_cpi(current_cpi=306, previous_cpi=300) == pytest.approx(2.0)


def test_inflation_rate_from_cpi_rejects_zero_previous_cpi():
    with pytest.raises(ValueError):
        inflation_rate_from_cpi(current_cpi=100, previous_cpi=0)


def test_real_gdp_growth():
    assert real_gdp_growth(nominal_gdp_growth=5, inflation_rate=2) == pytest.approx(3.0)


def test_real_gdp_growth_can_be_negative():
    assert real_gdp_growth(nominal_gdp_growth=1, inflation_rate=4) == pytest.approx(-3.0)


def test_unemployment_rate_change():
    assert unemployment_rate_change(current_rate=4.5, previous_rate=4.0) == pytest.approx(0.5)


def test_unemployment_rate_change_can_be_negative():
    assert unemployment_rate_change(current_rate=3.8, previous_rate=4.2) == pytest.approx(-0.4)
