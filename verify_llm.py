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
from llm_pipeline import LLMPipeline, REFUSE_GUIDE_MARKER

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# (问句, 期望首卡 or None, 期望ok, 模式)
# 模式 normal   = 原有三段式判据（拒答必须原样）
# 模式 guide    = 情境问句但无卡：允许且期望 LLM 拒答引导段（不得新增史实）
# 模式 no_guide = 域外/生活问句：LLM 完全不介入，拒答必须与 L0 完全一致
CASES = [
    ("一个项目有两个大哥在帮我，后来其中一个不太帮了，说我的公司小，要找大公司合作，另外一个还在帮我", "T08", True, "normal"),
    ("参股不控股怎么锁住财务和印章", "T03", True, "normal"),
    ("退休元老挂帅怎么安排", "T01", True, "normal"),
    ("秦王使甘茂伐韩", None, True, "normal"),
    ("魏征谏唐太宗", None, False, "normal"),   # 无唐纪，必须拒答
    ("今天股市行情怎么样", None, False, "normal"),
    # ---- 拒答引导支线 ----
    ("两个合作方都想拉我、我该怎么办", None, False, "guide"),
    ("今天黄金价格多少", None, False, "no_guide"),
    ("参股不控股怎么控制", "T03", True, "normal"),
]

def main():
    e = Engine()
    p = LLMPipeline()
    print("=" * 90)
    print("公网大模型链路回归 | llm_enabled=%s model=%s" % (p.enabled, p.model if p.enabled else "-"))
    print("=" * 90)
    ok_n = 0
    for q, gold, expect_ok, mode in CASES:
        l0 = e.answer(q)
        r = p.answer_with_llm(e, q, use_llm=True)
        cards = [t["id"] for t in r.get("themes", [])]
        top = cards[0] if cards else None
        checks = []
        checks.append(("ok 与 L0 一致", r["ok"] == l0["ok"]))
        checks.append(("首卡一致", top == gold))
        if mode == "guide":
            # 情境问句但无卡 → 期望 LLM 改写引导段，且不得新增史实
            checks.append(("拒答态", r["ok"] is False and r["theme"] is False))
            has_guide = REFUSE_GUIDE_MARKER in (r.get("text") or "")
            if not p.enabled:
                checks.append(("引导段(无LLM可跳过)", True))
            else:
                checks.append(("含拒答引导段", has_guide))
                checks.append(("引导语含改写指引",
                               any(k in (r.get("text") or "") for k in ("改写", "换个角度", "补充"))))
                sug = l0.get("suggested_rewrite")
                if has_guide and sug:
                    guide_txt = r["text"].split(REFUSE_GUIDE_MARKER, 1)[1]
                    checks.append(("引导段不新增史实/卷次/uid", p._verify_refuse(l0, guide_txt, sug)))
        elif mode == "no_guide":
            # 域外/生活问句 → LLM 完全不介入，拒答必须与 L0 逐字一致
            checks.append(("拒答原样", r["text"] == l0["text"]))
            checks.append(("无引导段", REFUSE_GUIDE_MARKER not in (r.get("text") or "")))
        elif not l0["ok"]:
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
        print("%-42s | %s | L0ok=%s llmok=%s | 首卡=%s | fallback=%s | %s" % (
            q[:42], "PASS" if passed else "FAIL", l0["ok"], r["ok"], top,
            r.get("llm_meta", {}).get("fallback"), mode))
        if not passed:
            print("   失败项:", [k for k, v in checks if not v])
    print("=" * 90)
    print("总计 %d/%d PASS" % (ok_n, len(CASES)))
    return 0 if ok_n == len(CASES) else 1

if __name__ == "__main__":
    sys.exit(main())
