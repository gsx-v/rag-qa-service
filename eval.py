# -*- coding: utf-8 -*-
"""评测脚本：逐条调用问答接口，统计三类指标，支持消融对比。

设计说明：
1. 评测集三类问题各司其职（见 eval_questions.json）：
   - normal     考端到端正确率
   - out_of_scope 考幻觉抑制（好的系统应该承认不知道，而不是编造）
   - ambiguous  考 CRAG 改写重试能否挽回
2. 两个核心指标分开统计，用于把错误归因到环节：
   - 端到端正确率（answer_hit）：关键词是否出现在最终回答里
   - 检索命中率（source_hit）：期望的源文档是否出现在引用列表里
   两者一对照就能区分"检索没找到"还是"找到了没答对"——修的方向完全不同。
3. 改写重试成功率：retried=true 的题目里最终答对的比例，证明 CRAG 路由的价值。
4. 消融对比：--mode naive 走 /ask/naive（无评分无改写），同一评测集跑两遍出对比表。

用法：
  python eval.py                 # CRAG 全量评测（30题）
  python eval.py --mode naive    # 朴素 RAG 对照组
  python eval.py --limit 3       # 只跑前3题快速冒烟
"""
import argparse
import json

import requests

REFUSAL_MARKERS = ["无法回答", "没有找到", "不知道", "无法提供", "无法确定", "未找到"]


def ask(base_url: str, mode: str, question: str) -> dict:
    path = "/ask" if mode == "crag" else "/ask/naive"
    r = requests.post(f"{base_url}{path}", json={"question": question}, timeout=120)
    r.raise_for_status()
    return r.json()


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["crag", "naive"], default="crag",
                        help="crag=完整流水线；naive=消融对照组（无评分/无改写）")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--limit", type=int, default=0, help="只跑前N题（0=全部）")
    args = parser.parse_args()

    questions = json.load(open("eval_questions.json", encoding="utf-8"))
    if args.limit:
        questions = questions[: args.limit]

    results = []
    for q in questions:
        try:
            r = ask(args.base_url, args.mode, q["question"])
        except Exception as e:
            results.append({**q, "error": str(e), "answer_hit": None, "source_hit": None,
                            "retried": False, "refusal": None, "latency_ms": None})
            print(f"[{q['id']:>2}] ERROR: {e}")
            continue

        answer = r["answer"]
        keywords = q.get("expected_keywords") or []
        answer_hit = all(k in answer for k in keywords) if keywords else None
        expected_doc = q.get("source_doc") or ""
        doc_names = [s["doc_name"] for s in r.get("sources", [])]
        source_hit = (expected_doc in doc_names) if expected_doc else None
        refusal = any(m in answer for m in REFUSAL_MARKERS) if q["type"] == "out_of_scope" else None

        results.append({**q, "answer": answer, "answer_hit": answer_hit, "source_hit": source_hit,
                        "retried": r.get("retried", False), "refusal": refusal,
                        "latency_ms": r.get("latency_ms"), "doc_names": doc_names})

        flag = "?" if q["type"] == "out_of_scope" else ("✓" if answer_hit else "✗")
        retried_flag = " [改写重试]" if r.get("retried") else ""
        print(f"[{q['id']:>2}] {flag}{retried_flag} {q['type']:<12} "
              f"{r['latency_ms']:>6}ms  {answer[:40].replace(chr(10), ' ')}")

    # ---------- 分组统计 ----------
    by_type = {}
    for t in ("normal", "out_of_scope", "ambiguous"):
        by_type[t] = [r for r in results if r["type"] == t]

    core = [r for r in results if r["type"] in ("normal", "ambiguous")]
    e2e = mean([r["answer_hit"] for r in core])
    retrieval = mean([r["source_hit"] for r in core])

    retried_qs = [r for r in results if r.get("retried")]
    retried_success = mean([r["answer_hit"] for r in retried_qs
                            if r["answer_hit"] is not None]) if retried_qs else None

    oos = by_type["out_of_scope"]
    hallucination_suppressed = mean([r["refusal"] for r in oos])
    latencies = [r["latency_ms"] for r in results if r.get("latency_ms") is not None]

    print("\n" + "=" * 72)
    print(f"评测报告（mode={args.mode}，共 {len(results)} 题）")
    print("=" * 72)
    print(f"{'类型':<14}{'题数':>4}{'答案命中':>10}{'检索命中':>10}{'触发改写':>10}{'平均延迟':>12}")
    for t in ("normal", "out_of_scope", "ambiguous"):
        group = by_type[t]
        hit = mean([r["answer_hit"] for r in group])
        src = mean([r["source_hit"] for r in group])
        retry = mean([1.0 if r.get("retried") else 0.0 for r in group])
        lat = mean([r["latency_ms"] for r in group])
        print(f"{t:<14}{len(group):>4}"
              f"{'-' if hit is None else f'{hit:.0%}':>10}"
              f"{'-' if src is None else f'{src:.0%}':>10}"
              f"{'-' if retry is None else f'{retry:.0%}':>10}"
              f"{'-' if lat is None else f'{lat:.0f}ms':>12}")

    print("-" * 72)
    def pct(x): return "-" if x is None else f"{x:.1%}"
    print(f"端到端正确率（normal+ambiguous，{len(core)}题）: {pct(e2e)}")
    print(f"检索命中率（同上）: {pct(retrieval)}")
    print(f"改写重试成功率（retried={len(retried_qs)}题）: {pct(retried_success)}")
    print(f"幻觉抑制率（out_of_scope 正确承认不知道，{len(oos)}题）: {pct(hallucination_suppressed)}")
    if latencies:
        print(f"平均延迟: {sum(latencies)/len(latencies):.0f}ms  "
              f"P95: {sorted(latencies)[int(len(latencies)*0.95)-1]:.0f}ms")

    # ---------- 落盘 ----------
    out_json = f"eval_results_{args.mode}.json"
    json.dump(results, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    out_md = f"eval_results_{args.mode}.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(f"# 评测结果（mode={args.mode}，{len(results)}题）\n\n")
        f.write(f"- 端到端正确率: {pct(e2e)}\n- 检索命中率: {pct(retrieval)}\n")
        f.write(f"- 改写重试成功率: {pct(retried_success)}（触发 {len(retried_qs)} 题）\n")
        f.write(f"- 幻觉抑制率: {pct(hallucination_suppressed)}\n\n")
        f.write("| id | 类型 | 命中 | 检索命中 | 改写 | 延迟ms | 问题 |\n|---|---|---|---|---|---|---|\n")
        for r in results:
            hit = "?" if r["answer_hit"] is None else ("✓" if r["answer_hit"] else "✗")
            src = "-" if r["source_hit"] is None else ("✓" if r["source_hit"] else "✗")
            retry = "是" if r.get("retried") else "否"
            lat = "-" if r.get("latency_ms") is None else r["latency_ms"]
            f.write(f"| {r['id']} | {r['type']} | {hit} | {src} | {retry} | {lat} | {r['question']} |\n")
    print(f"\n明细已写入 {out_json} 和 {out_md}")


if __name__ == "__main__":
    main()
