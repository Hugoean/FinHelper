"""
tests/eval/test_routing.py - 意图识别准确率测试
20题混合问题，测Supervisor路由是否正确
"""
from __future__ import annotations
import asyncio, sys
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agents.supervisor_agent import SupervisorAgent, INTENT_PROMPT
from backend.models.model_router import get_llm

# 20题混合，标注期望意图
ROUTING_CASES = [
    # RAG类（6题）
    ("根据年报，平安银行的零售战略是什么？",          "rag"),
    ("招商银行2025年上半年不良贷款率是多少？",         "rag"),
    ("平安银行的数字化转型进展如何？",                 "rag"),
    ("根据年报，平安银行的风险管理策略是什么？",        "rag"),
    ("招商银行的核心一级资本充足率是多少？",            "rag"),
    ("平安银行2025年营业收入同比变化如何？",            "rag"),
    # 计算类（5题）
    ("帮我计算贷款50万30年利率4.2%的月供",             "calculate"),
    ("100万本金年利率5%复利10年后是多少",              "calculate"),
    ("贷款200万20年等额本息月供多少",                  "calculate"),
    ("年化收益率8%投资10万5年后总收益",                "calculate"),
    ("月供3000元20年利率4.5%能贷多少",                "calculate"),
    # 搜索类（5题）
    ("今天A股市场行情怎么样",                          "search"),
    ("最新的LPR利率是多少",                            "search"),
    ("今天人民币对美元汇率",                           "search"),
    ("最近银行板块有什么重要新闻",                     "search"),
    ("当前十年期国债收益率是多少",                     "search"),
    # 闲聊类（4题）
    ("你好，介绍一下你自己",                           "chat"),
    ("什么是P/E比率",                                  "chat"),
    ("金融和经济有什么区别",                           "chat"),
    ("帮我解释一下什么是量化宽松",                     "chat"),
]


async def run():
    from dotenv import load_dotenv
    load_dotenv()
    import os
    os.environ.pop("SSL_CERT_FILE", None)

    llm = get_llm("supervisor")
    from langchain_core.messages import HumanMessage, SystemMessage

    print(f"\n{'='*55}")
    print(f"意图识别准确率测试 · {len(ROUTING_CASES)}题")
    print(f"{'='*55}")

    results = []
    for q, expected in ROUTING_CASES:
        resp = await llm.ainvoke([
            SystemMessage(content=INTENT_PROMPT),
            HumanMessage(content=q),
        ])
        pred = resp.content.strip().lower()
        if pred not in ("rag","calculate","search","chat"):
            pred = "unknown"
        ok = pred == expected
        results.append({"q": q, "expected": expected, "pred": pred, "correct": ok})
        status = "✅" if ok else f"❌(期望:{expected} 实际:{pred})"
        print(f"  [{expected:<9}] {status}  {q[:30]}")

    total   = len(results)
    correct = sum(1 for r in results if r["correct"])

    print(f"\n{'='*55}")
    print(f"总体准确率: {correct}/{total} ({correct/total*100:.0f}%)")

    # 按意图分类统计
    for intent in ("rag","calculate","search","chat"):
        sub = [r for r in results if r["expected"]==intent]
        sc  = sum(1 for r in sub if r["correct"])
        print(f"  {intent:<10}: {sc}/{len(sub)} ({sc/len(sub)*100:.0f}%)")

    print(f"{'='*55}")

    # 错误分析
    errors = [r for r in results if not r["correct"]]
    if errors:
        print(f"\n错误详情（{len(errors)}题）：")
        for r in errors:
            print(f"  期望{r['expected']} 实际{r['pred']}: {r['q'][:40]}")

    # 保存结果
    out = ROOT / "data" / "eval_routing_results.json"
    import json
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {"total": total, "correct": correct,
                        "accuracy": f"{correct/total*100:.0f}%"},
            "details": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存：{out}")
    return correct, total


if __name__ == "__main__":
    asyncio.run(run())
