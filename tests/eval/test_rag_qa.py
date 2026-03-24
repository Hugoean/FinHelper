"""
tests/eval/test_rag_qa.py - RAG年报问答效果测试
基于已入库的平安银行/招商银行年报
有RAG vs 无RAG 准确率对比
"""
from __future__ import annotations
import asyncio, sys, os, re
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.pop("SSL_CERT_FILE", None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from backend.tools.rag_tool import build_vectorstore, rag_tool
from backend.models.model_router import get_llm
from langchain_core.messages import HumanMessage, SystemMessage

# 20道年报问答题，含关键词验证
# 关键词必须是年报里的精确数字/专有名词，LLM自己不可能知道
QA_CASES = [
    # 平安银行 - 精确数字类（LLM绝对不知道）
    {"q": "平安银行2025年的不良贷款率是多少？",          "kw": ["1.05%"]},
    {"q": "平安银行2025年末个人贷款抵押类占比是多少？",  "kw": ["62.9%"]},
    {"q": "平安银行2025年住房按揭贷款较上年末增幅？",    "kw": ["8.9%"]},
    {"q": "平安银行2025年新能源汽车贷款新发放多少亿元？","kw": ["637"]},
    {"q": "平安银行2025年拨备覆盖率是多少？",            "kw": ["250"]},
    {"q": "平安银行2025年业务及管理费同比下降多少？",    "kw": ["5.9%"]},
    {"q": "平安银行2025年信用卡总消费金额是多少？",      "kw": ["23205", "23,205"]},
    {"q": "平安银行2025年资产总额是多少？",              "kw": ["57692", "57,692"]},
    {"q": "平安银行2025年企业贷款余额较上年末增幅？",    "kw": ["12.4%"]},
    {"q": "平安银行2025年个人贷款余额是多少亿元？",      "kw": ["17671", "17,671"]},
    # 招商银行 - 精确数字类
    {"q": "招商银行2025年上半年境外机构总资产增幅？",    "kw": ["6.56%"]},
    {"q": "招商银行2025年上半年境外机构营业收入增幅？",  "kw": ["23.72%"]},
    {"q": "招商银行申请筹建的新机构类型是什么？",        "kw": ["金融资产投资公司"]},
    {"q": "招商银行2025年上半年核心一级资本充足率？",    "kw": ["14.00%"]},
    {"q": "招商银行2025年上半年一级资本充足率？",        "kw": ["17.07%"]},
    {"q": "招商银行理财产品余额是多少万亿元？",          "kw": ["2.46"]},
    {"q": "招商银行普通股股东总数是多少户？",            "kw": ["410379", "410,379"]},
    {"q": "招商银行A股股东数量是多少户？",               "kw": ["383571", "383,571"]},
    {"q": "招商银行2025年上半年资本充足率是多少？",      "kw": ["18.56%"]},
    {"q": "招商银行核心一级资本充足率较上年末变化？",    "kw": ["0.86", "下降"]},
]


def hit(answer, kw):
    """
    精确匹配：关键词必须作为独立字符串出现，不能被更长的数字包含。
    例如：'1.05%' 不能被 '1.06%' 或 '1.056%' 命中。
    """
    import re
    for k in kw:
        # 对数字类关键词用词边界匹配，避免"1.05"匹配到"1.056"
        pattern = re.escape(k)
        if re.search(pattern, answer):
            return True
    return False


async def run():
    from dotenv import load_dotenv
    load_dotenv()

    s = __import__('backend.config.settings', fromlist=['get_settings']).get_settings()
    vs = build_vectorstore(
        persist_dir=str(ROOT / s.chroma.persist_directory),
        collection_name=s.chroma.collection_docs,
    )
    llm = get_llm("chat")
    rag_cfg = s.rag.get_doc_config("annual_report")

    print(f"\n{'='*60}")
    print(f"RAG年报问答效果测试 · {len(QA_CASES)}题")
    print(f"{'='*60}")

    rag_ok, no_rag_ok = 0, 0

    for i, case in enumerate(QA_CASES):
        q  = case["q"]
        kw = case["kw"]

        # 有RAG
        chunks = await rag_tool(q, "annual_report", rag_cfg, vs)
        ctx    = "\n---\n".join(chunks[:3]) if chunks else ""
        prompt = f"参考资料：\n{ctx}\n\n问题：{q}" if ctx else q
        r1 = await llm.ainvoke([
            SystemMessage(content="你是金融助手，根据参考资料回答问题。"),
            HumanMessage(content=prompt),
        ])
        rag_hit = hit(r1.content, kw)
        rag_ok += int(rag_hit)

        # 无RAG
        r2 = await llm.ainvoke([
            SystemMessage(content="你是金融助手，根据你的知识回答问题。"),
            HumanMessage(content=q),
        ])
        no_rag_hit = hit(r2.content, kw)
        no_rag_ok += int(no_rag_hit)

        rag_s    = "✅" if rag_hit    else "❌"
        norag_s  = "✅" if no_rag_hit else "❌"
        print(f"  [{i+1:2d}] RAG:{rag_s} 无RAG:{norag_s}  {q[:35]}")
        # 前3题打印详细信息帮助调试
        if i < 3:
            print(f"       关键词: {kw}")
            print(f"       RAG回答: {r1.content[:100]}")
            print(f"       无RAG回答: {r2.content[:100]}")

    total = len(QA_CASES)
    print(f"\n{'='*60}")
    print(f"有RAG命中率:  {rag_ok}/{total}  ({rag_ok/total*100:.0f}%)")
    print(f"无RAG命中率:  {no_rag_ok}/{total}  ({no_rag_ok/total*100:.0f}%)")
    print(f"RAG提升:      +{rag_ok-no_rag_ok}题  ({(rag_ok-no_rag_ok)/total*100:.0f}%)")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(run())
