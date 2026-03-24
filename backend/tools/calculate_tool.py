"""
calculate_tool.py - 第3层：金融计算 Tool
纯函数，无 LLM，无 IO，100% 可测试
支持：等额还款月供、复利计算、年化收益率
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from backend.config.logger import get_logger

log = get_logger("calculate_tool")


@dataclass
class LoanResult:
    monthly_payment: float   # 月供（元）
    total_payment: float     # 还款总额（元）
    total_interest: float    # 总利息（元）
    principal: float         # 贷款本金（元）
    annual_rate: float       # 年利率
    months: int              # 还款期数


@dataclass
class CompoundResult:
    final_amount: float      # 最终金额（元）
    principal: float         # 本金（元）
    total_interest: float    # 总收益（元）
    annual_rate: float       # 年利率
    years: float             # 投资年数


@dataclass
class AnnualReturnResult:
    annual_return_rate: float   # 年化收益率
    total_return_rate: float    # 总收益率
    principal: float
    final_amount: float
    years: float


def calculate_loan(
    principal: float,
    annual_rate: float,
    years: float,
) -> LoanResult:
    """
    等额还款月供计算（等额还款法）。

    Args:
        principal:    贷款本金（元），如 300000
        annual_rate:  年利率（小数），如 0.045 表示 4.5%
        years:        贷款年限，如 20
    Returns:
        LoanResult 包含月供、总还款额、总利息
    Raises:
        ValueError: 参数不合法时
    """
    if principal <= 0:
        raise ValueError(f"本金必须大于0，当前: {principal}")
    if annual_rate <= 0 or annual_rate >= 1:
        raise ValueError(f"年利率必须在0-100%之间，当前: {annual_rate}")
    if years <= 0 or years > 50:
        raise ValueError(f"贷款年限必须在0-50年之间，当前: {years}")

    monthly_rate = annual_rate / 12
    months = int(years * 12)

    # 等额还款公式：M = P * r(1+r)^n / ((1+r)^n - 1)
    factor = (1 + monthly_rate) ** months
    monthly_payment = principal * monthly_rate * factor / (factor - 1)
    total_payment = monthly_payment * months
    total_interest = total_payment - principal

    result = LoanResult(
        monthly_payment=round(monthly_payment, 2),
        total_payment=round(total_payment, 2),
        total_interest=round(total_interest, 2),
        principal=principal,
        annual_rate=annual_rate,
        months=months,
    )
    log.info("贷款计算完成", extra={
        "principal": principal,
        "rate": f"{annual_rate*100:.2f}%",
        "years": years,
        "monthly": result.monthly_payment,
    })
    return result


def calculate_compound(
    principal: float,
    annual_rate: float,
    years: float,
    compound_times: int = 1,
) -> CompoundResult:
    """
    复利计算。

    Args:
        principal:       本金（元）
        annual_rate:     年利率（小数）
        years:           投资年数
        compound_times:  每年复利次数，1=年复利，12=月复利，默认1
    Returns:
        CompoundResult
    """
    if principal <= 0:
        raise ValueError(f"本金必须大于0，当前: {principal}")
    if annual_rate <= 0:
        raise ValueError(f"年利率必须大于0，当前: {annual_rate}")
    if years <= 0:
        raise ValueError(f"投资年数必须大于0，当前: {years}")
    if compound_times < 1:
        raise ValueError(f"复利次数必须≥1，当前: {compound_times}")

    # 复利公式：A = P(1 + r/n)^(nt)
    final_amount = principal * (1 + annual_rate / compound_times) ** (compound_times * years)
    total_interest = final_amount - principal

    result = CompoundResult(
        final_amount=round(final_amount, 2),
        principal=principal,
        total_interest=round(total_interest, 2),
        annual_rate=annual_rate,
        years=years,
    )
    log.info("复利计算完成", extra={
        "principal": principal,
        "rate": f"{annual_rate*100:.2f}%",
        "years": years,
        "final": result.final_amount,
    })
    return result


def calculate_annual_return(
    principal: float,
    final_amount: float,
    years: float,
) -> AnnualReturnResult:
    """
    根据本金、终值、年数，反推年化收益率。

    Args:
        principal:    本金（元）
        final_amount: 最终金额（元）
        years:        持有年数
    Returns:
        AnnualReturnResult
    """
    if principal <= 0:
        raise ValueError(f"本金必须大于0，当前: {principal}")
    if final_amount <= 0:
        raise ValueError(f"终值必须大于0，当前: {final_amount}")
    if years <= 0:
        raise ValueError(f"年数必须大于0，当前: {years}")

    # 年化收益率：r = (A/P)^(1/t) - 1
    annual_rate = (final_amount / principal) ** (1 / years) - 1
    total_rate = (final_amount - principal) / principal

    result = AnnualReturnResult(
        annual_return_rate=round(annual_rate, 6),
        total_return_rate=round(total_rate, 6),
        principal=principal,
        final_amount=final_amount,
        years=years,
    )
    log.info("年化收益率计算完成", extra={
        "principal": principal,
        "final": final_amount,
        "years": years,
        "annual_rate": f"{annual_rate*100:.4f}%",
    })
    return result


def calculate_tool(intent: str, params: dict) -> dict:
    """
    统一入口，Supervisor Agent 调用这个函数。
    根据 intent 分发到对应计算函数。

    Args:
        intent: "loan" | "compound" | "annual_return"
        params: 对应计算所需的参数 dict
    Returns:
        结果 dict，包含计算结果和格式化的文字描述
    Raises:
        ValueError: intent 不支持或参数不合法
    """
    log.info("calculate_tool 调用", extra={"intent": intent, "params": str(params)})

    if intent == "loan":
        r = calculate_loan(**params)
        return {
            "monthly_payment": r.monthly_payment,
            "total_payment": r.total_payment,
            "total_interest": r.total_interest,
            "summary": (
                f"贷款{r.principal/10000:.0f}万元，年利率{r.annual_rate*100:.2f}%，"
                f"还款{r.months//12}年，月供约{r.monthly_payment:.2f}元，"
                f"总利息{r.total_interest/10000:.2f}万元。"
            )
        }

    elif intent == "compound":
        r = calculate_compound(**params)
        return {
            "final_amount": r.final_amount,
            "total_interest": r.total_interest,
            "summary": (
                f"本金{r.principal/10000:.2f}万元，年利率{r.annual_rate*100:.2f}%，"
                f"投资{r.years:.0f}年后本息合计{r.final_amount/10000:.2f}万元，"
                f"收益{r.total_interest/10000:.2f}万元。"
            )
        }

    elif intent == "annual_return":
        r = calculate_annual_return(**params)
        return {
            "annual_return_rate": r.annual_return_rate,
            "total_return_rate": r.total_return_rate,
            "summary": (
                f"本金{r.principal/10000:.2f}万元，{r.years:.0f}年后{r.final_amount/10000:.2f}万元，"
                f"年化收益率{r.annual_return_rate*100:.2f}%，"
                f"总收益率{r.total_return_rate*100:.2f}%。"
            )
        }

    else:
        raise ValueError(f"不支持的计算类型: {intent!r}，支持: loan/compound/annual_return")
