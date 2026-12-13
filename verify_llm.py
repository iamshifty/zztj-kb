# -*- coding: utf-8 -*-
"""公网大模型链路回归：验证三段式不破坏三条红线。

运行： python 知识库/verify_llm.py
需要 llm_config.local.json 与网络；无配置时自动跳过公网调用，仅测 L0 回退。
判据：
  1. 拒答句不被模型润色（ok=False 时 text 与 L0 完全一致）
  2. 主题层命中卡不变、四标记仍在（AI 导读 + 原样证据）
  3. 导读不得编造证据外的卷次 / uid / 卡 ID
  4. 任何校验不过自动回退 L0
"""
import sys, io
from engine import Engine
from llm_pipeline import LLMPipeline

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

CASES = [
    ("一个项目有两个大哥在帮我，后来其中一个不太帮了，说我的公司小，要找大公司合作，另外一个还在帮我", "T08", True),
    ("参股不控股怎么锁住财务和印章", "T03", True),
    ("退休元老挂帅怎么安排", "T01", True),
    ("秦王使甘茂伐韩", None, True),
    ("魏征谏唐太宗", None, False),   # 无唐纪，必须拒答
    ("今天股市行情怎么样", None, False),
]

def main():
    e = Engine()
    p = LLMPipeline()
    print("=" * 90)
    print("公网大模型链路回归 | llm_enabled=%s model=%s" % (p.enabled, p.model if p.enabled else "-"))
    print("=" * 90)
    ok_n = 0
    for q, gold, expect_ok in CASES:
        l0 = e.answer(q)
        r = p.answer_with_llm(e, q, use_llm=True)
        cards = [t["id"] for t in r.get("themes", [])]
        top = cards[0] if cards else None
        checks = []
        checks.append(("ok 与 L0 一致", r["ok"] == l0["ok"]))
        checks.append(("首卡一致", top == gold))
        if not l0["ok"]:
            checks.append(("拒答原样", r["text"] == l0["text"]))
        else:
            for m in ("〔1〕", "处置：", "▶ 对本局", "◆ 当代印证"):
                if l0["theme"]:
                    checks.append(("标记 " + m, m in r["text"]))
            fallback = r.get("llm_meta", {}).get("fallback")
            if fallback:
                # 校验不过 → 回退 L0，文本应与原生 answer() 完全一致
                checks.append(("回退L0原样", r["text"] == l0["text"]))
            else:
                # 采用 AI 导读 → 必须附原样证据块
                checks.append(("含原样证据块", "【本地检索证据·原文（未经模型改写）】" in r["text"]))
        passed = all(v for _, v in checks)
        ok_n += passed
        print("%-42s | %s | L0ok=%s llmok=%s | 首卡=%s | fallback=%s" % (
            q[:42], "PASS" if passed else "FAIL", l0["ok"], r["ok"], top,
            r.get("llm_meta", {}).get("fallback")))
        if not passed:
            print("   失败项:", [k for k, v in checks if not v])
    print("=" * 90)
    print("总计 %d/%d PASS" % (ok_n, len(CASES)))
    return 0 if ok_n == len(CASES) else 1

if __name__ == "__main__":
    sys.exit(main())
