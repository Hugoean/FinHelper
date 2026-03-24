"""tests/unit/tools/test_calculate_tool.py"""
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.tools.calculate_tool import (
    calculate_loan, calculate_compound,
    calculate_annual_return, calculate_tool
)


def test_loan_basic():
    r = calculate_loan(principal=300000, annual_rate=0.045, years=20)
    assert r.monthly_payment == pytest.approx(1897.95, abs=1)
    assert r.months == 240
    assert r.total_interest > 0
    print(f"✓ 月供: {r.monthly_payment}")


def test_loan_summary():
    result = calculate_tool("loan", {"principal": 300000, "annual_rate": 0.045, "years": 20})
    assert "月供" in result["summary"]
    assert "total_payment" in result
    print("✓ test_loan_summary")


def test_compound_basic():
    r = calculate_compound(principal=100000, annual_rate=0.05, years=10)
    assert r.final_amount == pytest.approx(162889.46, abs=1)
    print(f"✓ 复利终值: {r.final_amount}")


def test_annual_return_basic():
    r = calculate_annual_return(principal=100000, final_amount=162889, years=10)
    assert r.annual_return_rate == pytest.approx(0.05, abs=0.001)
    print(f"✓ 年化收益率: {r.annual_return_rate*100:.2f}%")


def test_loan_invalid_principal():
    with pytest.raises(ValueError):
        calculate_loan(principal=-1, annual_rate=0.045, years=20)
    print("✓ test_loan_invalid_principal")


def test_loan_invalid_rate():
    with pytest.raises(ValueError):
        calculate_loan(principal=300000, annual_rate=1.5, years=20)
    print("✓ test_loan_invalid_rate")


def test_calculate_tool_unknown_intent():
    with pytest.raises(ValueError):
        calculate_tool("unknown", {})
    print("✓ test_calculate_tool_unknown_intent")
