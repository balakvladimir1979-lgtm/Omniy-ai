from decimal import Decimal

import pytest

from omnia_economy import classify_economic_action, evaluate_opportunity


def test_profitable_opportunity_is_only_referred_for_owner_review():
    result = evaluate_opportunity(
        gross_revenue="250.00",
        direct_costs="40",
        compute_costs="5.50",
        overhead_costs="14.50",
        tax_reserve="25",
        currency="EUR",
        minimum_profit="100",
        minimum_margin_percent="50",
    )
    assert result["total_costs"] == "85.00"
    assert result["expected_profit"] == "165.00"
    assert result["expected_margin_percent"] == "66.00"
    assert result["viable"] is True
    assert result["decision"] == "owner_review"
    assert result["execution_authorized"] is False
    assert result["owner_approval_required"] is True


def test_unprofitable_opportunity_is_declined_or_repriced():
    result = evaluate_opportunity(
        gross_revenue=100,
        direct_costs=60,
        compute_costs=20,
        overhead_costs=15,
        currency="USD",
        minimum_profit=10,
    )
    assert result["expected_profit"] == "5"
    assert result["viable"] is False
    assert result["decision"] == "decline_or_reprice"


def test_decimal_inputs_are_supported_without_float_rounding():
    result = evaluate_opportunity(
        gross_revenue=Decimal("10.10"),
        direct_costs=Decimal("0.10"),
        compute_costs="0",
        overhead_costs="0",
        currency="USD",
    )
    assert result["expected_profit"] == "10.00"


@pytest.mark.parametrize(
    "field,value",
    [
        ("gross_revenue", "-1"),
        ("direct_costs", "-1"),
        ("compute_costs", "NaN"),
        ("overhead_costs", "Infinity"),
        ("tax_reserve", "-0.01"),
        ("minimum_profit", "-1"),
        ("minimum_margin_percent", "101"),
    ],
)
def test_invalid_amounts_fail_closed(field, value):
    values = {
        "gross_revenue": "100",
        "direct_costs": "1",
        "compute_costs": "1",
        "overhead_costs": "1",
        "currency": "USD",
    }
    values[field] = value
    with pytest.raises(ValueError):
        evaluate_opportunity(**values)


def test_binary_float_and_bool_inputs_are_rejected():
    with pytest.raises(ValueError, match="gross_revenue_invalid"):
        evaluate_opportunity(
            gross_revenue=0.1 + 0.2,
            direct_costs=0,
            compute_costs=0,
            overhead_costs=0,
            currency="USD",
        )
    with pytest.raises(ValueError, match="direct_costs_invalid"):
        evaluate_opportunity(
            gross_revenue=10,
            direct_costs=True,
            compute_costs=0,
            overhead_costs=0,
            currency="USD",
        )


def test_currency_must_be_three_uppercase_letters():
    with pytest.raises(ValueError, match="currency_invalid"):
        evaluate_opportunity(
            gross_revenue=10,
            direct_costs=0,
            compute_costs=0,
            overhead_costs=0,
            currency="usd",
        )


def test_only_read_only_economic_actions_are_automatically_allowed():
    assert classify_economic_action("opportunity.search")["allowed"] is True
    assert classify_economic_action("opportunity.evaluate")["allowed"] is True
    assert classify_economic_action("work.execute")["reason"] == "owner_approval_required"
    assert classify_economic_action("invoice.issue")["reason"] == "owner_approval_required"


@pytest.mark.parametrize("action", ["contract.accept", "funds.spend", "payout.execute", "financial.trade"])
def test_legal_and_money_movement_actions_are_denied(action):
    result = classify_economic_action(action)
    assert result["allowed"] is False
    assert result["policy"] == "deny"


def test_unknown_action_fails_closed():
    assert classify_economic_action("shell.execute")["allowed"] is False
