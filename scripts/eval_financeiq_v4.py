"""
scripts/eval_financeiq_v4.py - FinanceIQ 四组消融实验
A: 纯LLM直接答
B: 纯LLM + CoT
C: RAG + Critic（当前系统）
D: RAG + CoT + Critic（完整系统）
"""
from __future__ import annotations
import os
os.environ.pop("SSL_CERT_FILE", None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import asyncio
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

from backend.config.settings import get_settings
from backend.models.model_router import get_llm
from langchain_core.messages import HumanMessage, SystemMessage

DATA_DIR = ROOT / "data/financeiq/FinanceIQ/data/test"
SAMPLE_PER_SUBJECT = 20   # ← 验证通过后改成20
RANDOM_SEED = 42

SUBJECT_NAMES = {
    "银行从业资格.csv":      "银行从业",
    "证券从业资格.csv":      "证券从业",
    "基金从业资格.csv":      "基金从业",
    "期货从业资格.csv":      "期货从业",
    "理财规划师.csv":        "理财规划",
    "经济师.csv":            "经济师",
    "税务师.csv":            "税务师",
    "注册会计师（CPA）.csv": "注册会计师",
    "精算师-金融数学.csv":   "精算师",
}

P_DIRECT = "你是金融专业考试助手。直接回答选项字母A/B/C/D，不要任何其他内容。"

P_COT = """你是金融专业考试助手。请按以下格式作答：
【分析】逐项分析每个选项的正误
【答案】X
（X必须是A/B/C/D中的一个）"""

P_RAG = """你是金融专业考试助手。结合参考资料（若有）和专业知识作答。
直接回答选项字母A/B/C/D，不要任何其他内容。"""

P_RAG_COT = """你是金融专业考试助手。结合参考资料（若有）和专业知识，按以下格式作答：
【分析】结合参考资料逐项分析每个选项
【答案】X
（X必须是A/B/C/D中的一个）"""


def load_subject(csv_path, n, seed):
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for parts in reader:
            if len(parts) < 7:
                continue
            ans = parts[6].strip().upper()
            if ans not in ("A", "B", "C", "D"):
                continue
            rows.append({
                "id": parts[0].strip(),
                "question": parts[1].strip(),
                "A": parts[2].strip(), "B": parts[3].strip(),
                "C": parts[4].strip(), "D": parts[5].strip(),
                "answer": ans,
            })
    random.seed(seed)
    return random.sample(rows, min(n, len(rows)))


def fmt_q(item):
    return (f"题目：{item['question']}\n"
            f"A. {item['A']}\nB. {item['B']}\n"
            f"C. {item['C']}\nD. {item['D']}")


def extract(text: str) -> str:
    t = text.strip()
    up = t.upper()
    # 1. 【答案】X 或 答案：X
    m = re.search(r'[【\[]?答案[】\]]?\s*[：:]\s*([ABCD])', up)
    if m:
        return m.group(1)
    # 2. 选X类
    m = re.search(r'(?:应选|选择|故选|选)\s*([ABCD])[^A-Z]', up)
    if m:
        return m.group(1)
    # 3. 最后3行独立字母
    lines = [l.strip() for l in t.split('\n') if l.strip()]
    for line in reversed(lines[-3:]):
        if re.match(r'^[ABCD][.。）\)\s]*$', line.upper()):
            return line.upper()[0]
    # 4. 最后出现的字母
    all_letters = re.findall(r'\b([ABCD])\b', up)
    if all_letters:
        return all_letters[-1]
    # 5. 第一个
    m = re.search(r'[ABCD]', up)
    return m.group(0) if m else ""


async def ans_A(llm, item):
    r = await llm.ainvoke([
        SystemMessage(content=P_DIRECT),
        HumanMessage(content=fmt_q(item) + "\n直接回答字母："),
    ])
    pred = extract(r.content)
    return pred == item["answer"], pred, 1


async def ans_B(llm, item):
    r = await llm.ainvoke([
        SystemMessage(content=P_COT),
        HumanMessage(content=fmt_q(item)),
    ])
    pred = extract(r.content)
    return pred == item["answer"], pred, 1


async def ans_C(s, vs, item):
    """C: 纯RAG直接答（无Critic）"""
    from backend.tools.rag_tool import rag_tool
    llm = get_llm("chat")
    try:
        chunks = await rag_tool(item["question"], "default",
                                s.rag.get_doc_config("default"), vs)
        ctx = "\n---\n".join(chunks[:2]) if chunks else ""
    except Exception:
        ctx = ""
    prompt = (f"参考资料：\n{ctx}\n\n" if ctx else "") + fmt_q(item) + "\n直接回答字母："
    r = await llm.ainvoke([SystemMessage(content=P_RAG), HumanMessage(content=prompt)])
    pred = extract(r.content)
    return pred == item["answer"], pred, 1


async def ans_D(s, vs, item):
    """D: RAG+CoT（无Critic）"""
    from backend.tools.rag_tool import rag_tool
    llm = get_llm("chat")
    try:
        chunks = await rag_tool(item["question"], "default",
                                s.rag.get_doc_config("default"), vs)
        ctx = "\n---\n".join(chunks[:2]) if chunks else ""
    except Exception:
        ctx = ""
    prompt = (f"参考资料：\n{ctx}\n\n" if ctx else "") + fmt_q(item)
    r = await llm.ainvoke([SystemMessage(content=P_RAG_COT), HumanMessage(content=prompt)])
    pred = extract(r.content)
    return pred == item["answer"], pred, 1


async def run_group(label, items, fn):
    """跑一组，返回 (results, avg_time)"""
    print(f"\n【{label}】")
    results = []
    total_time = 0.0
    for i, item in enumerate(items):
        t0 = time.perf_counter()
        try:
            ok, pred, attempts = await fn(item)
        except Exception as e:
            ok, pred, attempts = False, "ERR", 1
        elapsed = time.perf_counter() - t0
        total_time += elapsed
        retry = f" 重试{attempts-1}次" if attempts > 1 else ""
        ans = item["answer"]
        status = "✅" if ok else f"❌(答:{ans} 预:{pred})"
        print(f"  [{i+1:3d}/{len(items)}][{item['subject']}]{retry} {elapsed:.1f}s {status}")
        results.append({**item, "pred": pred, "correct": ok,
                        "attempts": attempts, "elapsed": round(elapsed, 2)})
    avg = total_time / len(items) if items else 0
    print(f"  → 平均: {avg:.1f}s/题  正确: {sum(1 for r in results if r['correct'])}/{len(items)}")
    return results, avg


async def main():
    s = get_settings()

    all_items, subject_map = [], {}
    for fname, sname in SUBJECT_NAMES.items():
        fpath = DATA_DIR / fname
        if not fpath.exists():
            print(f"⚠ 跳过: {fname}")
            continue
        items = load_subject(fpath, SAMPLE_PER_SUBJECT, RANDOM_SEED)
        for it in items:
            it["subject"] = sname
        all_items.extend(items)
        subject_map[sname] = items

    total = len(all_items)
    print(f"\n{'='*65}")
    print(f"FinanceIQ 四组消融实验 · {total}题 · 每科{SAMPLE_PER_SUBJECT}题")
    print(f"  A:纯LLM  B:+CoT  C:+RAG  D:+RAG+CoT")
    print(f"{'='*65}")

    llm = get_llm("chat")
    res_A, avg_A = await run_group("A: 纯LLM直接", all_items, lambda it: ans_A(llm, it))
    res_B, avg_B = await run_group("B: 纯LLM+CoT", all_items, lambda it: ans_B(llm, it))

    from backend.tools.rag_tool import build_vectorstore
    vs = build_vectorstore(persist_dir=str(ROOT / s.chroma.persist_directory),
                           collection_name=s.chroma.collection_docs)

    res_C, avg_C = await run_group("C: RAG+Critic", all_items, lambda it: ans_C(s, vs, it))
    res_D, avg_D = await run_group("D: RAG+CoT+Critic", all_items, lambda it: ans_D(s, vs, it))

    def ok(res):      return sum(1 for r in res if r["correct"])
    def pct(n):       return f"{n/total*100:.0f}%"
    def retries(res): return sum(1 for r in res if r.get("attempts", 1) > 1)

    oA, oB, oC, oD = ok(res_A), ok(res_B), ok(res_C), ok(res_D)

    print(f"\n{'='*72}")
    print(f"{'科目':<12} {'A直接':>10} {'B+CoT':>10} {'C RAG+Cr':>10} {'D全套':>10}")
    print(f"{'-'*72}")
    for sname, items in subject_map.items():
        n = len(items)
        def sc(res): return sum(1 for r in res if r["subject"] == sname and r["correct"])
        a, b, c, d = sc(res_A), sc(res_B), sc(res_C), sc(res_D)
        print(f"{sname:<12} {a}/{n}({a/n*100:.0f}%){'':<2}"
              f"{b}/{n}({b/n*100:.0f}%){'':<2}"
              f"{c}/{n}({c/n*100:.0f}%){'':<2}"
              f"{d}/{n}({d/n*100:.0f}%)")
    print(f"{'='*72}")
    print(f"{'总体准确率':<12} {oA}/{total}({pct(oA)}){'':<2}"
          f"{oB}/{total}({pct(oB)}){'':<2}"
          f"{oC}/{total}({pct(oC)}){'':<2}"
          f"{oD}/{total}({pct(oD)})")
    print(f"{'vs A提升':<12} {'基准':>10} {f'+{oB-oA}题':>10}"
          f" {f'+{oC-oA}题':>10} {f'+{oD-oA}题':>10}")
    print(f"{'平均耗时':<12} {avg_A:.1f}s{'':<7} {avg_B:.1f}s{'':<7}"
          f"{avg_C:.1f}s{'':<7} {avg_D:.1f}s")

    print(f"{'='*72}")

    out = ROOT / "data" / "eval_financeiq_v4_results.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {
                "total": total, "sample_per_subject": SAMPLE_PER_SUBJECT,
                "A": pct(oA), "B": pct(oB), "C": pct(oC), "D": pct(oD),
                "B_vs_A": oB-oA, "C_vs_A": oC-oA, "D_vs_A": oD-oA,
                "avg_time": {"A": round(avg_A,1), "B": round(avg_B,1),
                             "C": round(avg_C,1), "D": round(avg_D,1)},
                "critic_retries": {"C": retries(res_C), "D": retries(res_D)},
            },
            "A": res_A, "B": res_B, "C": res_C, "D": res_D,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存：{out}")


if __name__ == "__main__":
    asyncio.run(main())
