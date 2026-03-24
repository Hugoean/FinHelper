"""
tests/eval/test_calculate_eval.py - 计算工具效果测试
对比纯LLM计算 vs calculate_tool精确计算
"""
from __future__ import annotations
import asyncio, sys, os
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.pop("SSL_CERT_FILE", None)

from backend.tools.calculate_tool import calculate_tool
from backend.models.model_router import get_llm
from langchain_core.messages import HumanMessage, SystemMessage

# 10道计算题，含标准答案（精确到元）
CALC_CASES = [
    {
        "q": "贷款30万，20年，年利率4.5%，等额本息月供多少？",
        "intent": "loan",
        "params": {"principal": 300000, "annual_rate": 0.045, "years": 20},
        "answer": 1898.0,   # 标准答案（元）
        "tolerance": 2.0,   # 允许误差
    },
    {
        "q": "贷款100万，30年，年利率4.2%，等额本息月供多少？",
        "intent": "loan",
        "params": {"principal": 1000000, "annual_rate": 0.042, "years": 30},
        "answer": 4890.0,
        "tolerance": 5.0,
    },
    {
        "q": "贷款50万，10年，年利率5%，等额本息月供多少？",
        "intent": "loan",
        "params": {"principal": 500000, "annual_rate": 0.05, "years": 10},
        "answer": 5303.0,
        "tolerance": 5.0,
    },
    {
        "q": "10万本金，年利率6%，复利5年后总金额是多少？",
        "intent": "compound",
        "params": {"principal": 100000, "annual_rate": 0.06, "years": 5},
        "answer": 133823.0,
        "tolerance": 10.0,
    },
    {
        "q": "5万本金，年利率4%，复利10年后总金额是多少？",
        "intent": "compound",
        "params": {"principal": 50000, "annual_rate": 0.04, "years": 10},
        "answer": 74012.0,
        "tolerance": 10.0,
    },
]


def extract_number(text: str) -> float | None:
    """从LLM回答中提取数字"""
    import re
    # 匹配带逗号的数字如1,898.43或不带逗号的1898.43
    nums = re.findall(r'[\d,]+\.?\d*', text.replace(',', ''))
    # 找1000以上的数字（月供/本金范围）
    for n in nums:
        try:
            v = float(n.replace(',', ''))
            if v > 100:
                return v
        except:
            pass
    return None


async def run():
    from dotenv import load_dotenv
    load_dotenv()

    llm = get_llm("chat")

    print(f"\n{'='*60}")
    print(f"计算工具效果测试 · {len(CALC_CASES)}题")
    print(f"{'='*60}")

    tool_correct, llm_correct = 0, 0

    for i, case in enumerate(CALC_CASES):
        print(f"\n[{i+1}] {case['q']}")
        print(f"     标准答案: {case['answer']:.0f}")

        # calculate_tool
        try:
            result = calculate_tool(case["intent"], case["params"])
            # 直接取结果字段，不从summary提取
            if case["intent"] == "loan":
                tool_val = result["monthly_payment"]
            elif case["intent"] == "compound":
                tool_val = result["final_amount"]
            elif case["intent"] == "annual_return":
                tool_val = result["annual_return_rate"]
            else:
                tool_val = None
            tool_ok = tool_val is not None and abs(tool_val - case["answer"]) <= case["tolerance"]
            tool_correct += int(bool(tool_ok))
            tv = f"{tool_val:.0f}" if tool_val else "None"
            ok_s = "✅" if tool_ok else "❌"
            print(f"     calculate_tool: {tv} {ok_s}")
        except Exception as e:
            print(f"     calculate_tool: 报错 {e} ❌")

        # 纯LLM
        try:
            resp = await llm.ainvoke([
                SystemMessage(content="你是金融计算助手，直接给出计算结果，只输出最终数字（元）。"),
                HumanMessage(content=case["q"]),
            ])
            llm_val = extract_number(resp.content)
            llm_ok = llm_val and abs(llm_val - case["answer"]) <= case["tolerance"]
            llm_correct += int(bool(llm_ok))
            print(f"     纯LLM:          {llm_val:.0f} {'✅' if llm_ok else '❌'} (原文:{resp.content[:40]})")
        except Exception as e:
            print(f"     纯LLM: 报错 {e} ❌")

    total = len(CALC_CASES)
    print(f"\n{'='*60}")
    print(f"calculate_tool准确率: {tool_correct}/{total} ({tool_correct/total*100:.0f}%)")
    print(f"纯LLM准确率:          {llm_correct}/{total} ({llm_correct/total*100:.0f}%)")
    print(f"工具提升:             +{tool_correct-llm_correct}题")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(run())
