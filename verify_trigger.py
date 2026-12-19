# -*- coding: utf-8 -*-
"""触发链路独立回归验证脚本（只读调用 engine.Engine，不写业务文件、不改数据）。

运行：  py -3.12 "D:/Documents/个人/学习/资治通鉴/知识库/verify_trigger.py"
退出码：全部 PASS -> 0；有 FAIL -> 1

前置：engine.py 须由 kb-retrieval-tuner 改完后再跑；未改完时的 FAIL 不作最终结论。

用例来源：调优 §5 的 13 条 + 检优协作消息中明确给出的问句，合并去重后 16 条。
期望按 Phase 3 单一口径裁决填写：
  - 主题层过 R11 的情境问句 -> 返回对应案例卡（ok=True, theme=True）
  - 情境问句零准入 -> 按 R14 直接拒答、不回退原文层（ok=False, theme=False）
  - 纯史料问句 -> 走原文层（ok=True, theme=False, 无主题卡）

指标口径（输出同时打印分子/分母）：
  - 首卡准确率 = 期望首卡非空的用例中，实际首卡 == gold 的比例
  - 串台率     = 期望首卡非空的用例中，返回卡集合含非 gold 卡（多返/返错）的比例
  - 误认率     = gold=空 的用例中，仍返回主题卡（themes 非空）的比例

端点测试分两层：
  - 严格层：theme=False 时四种标记（〔1〕/处置：/▶ 对本局/◆ 当代印证）一个都不出现
  - 兼容层：theme=False 时三个「案例卡专属标记」不出现；〔1〕 因原文层溯源也用它编号，
            仅作 INFO 报告。mobile.html 靠 data.theme 布尔分流，theme=False 走 rawanswer，
            〔1〕 出现在原文层不破坏渲染，故以兼容层为判据。
"""
import sys

from engine import Engine

CARD_MARKS = ("处置：", "▶ 对本局", "◆ 当代印证")   # 案例卡专属
NUM_MARK = "〔1〕"                                  # 案例卡与原文溯源共用
ALL_MARKS = (NUM_MARK,) + CARD_MARKS
NEW_FIELDS = ("score", "confidence", "reason")
RETURN_KEYS = {"ok", "theme", "text", "sources", "themes"}

# (问句, 期望首卡 or None, 类别, 期望ok；期望theme由 gold 是否为 None 推导)
CASES = [
    ("上游公司技术骨干说不想干了", "T06", "投诉1-骨干流失(旧Vt误召T03)", None),
    ("上游骨干不想干了怎么办",     "T06", "投诉1b-TF-IDF口语改写",       None),
    ("以甲方名义对外、默许但不在编", "T07", "投诉2-借名行事",             None),
    ("以甲方的名义对外服务，不在正式编制", "T07", "投诉2b-T07借名改写",  None),
    ("两个大哥帮我，一个嫌公司小去傍大公司了", "T08", "投诉3-盟友撤退(T08已建卡)", None),
    ("两个大哥帮我，一个想合作去傍大公司了",   "T08", "投诉3b-合作泛词不串T03", None),
    ("一个项目有两个大哥在帮我，后来其中一个不太帮了，说我的公司小，要找大公司合作，另外一个还在帮我", "T08", "用户原句-贵人转向", None),
    ("退休老领导怎么安排",         "T01", "T01-TF-IDF口语改写",          None),
    ("退休元老挂帅怎么安排",       "T01", "T01-扩展词不串T03",           None),
    ("在职处长能不能持股",         "T02", "T02-旧Vt误召T04",            None),
    ("参股不控股怎么锁住财务和印章", "T03", "T03-参股控制",              None),
    ("接班的年轻人被元老架空",     "T04", "T04-继任梯队",                None, {"T01"}),
    ("三个合伙人吵架怎么办",       "T05", "T05-防内耗",                  None),
    ("秦王使甘茂伐韩",             None, "端点-纯史料走原文层",          True),
    ("今天股市行情怎么样",         None, "域外提问-应拒答",              None),
    ("",                           None, "R0-空词素",                    None),
    ("！！！",                     None, "R0-纯标点",                    None),
]


def one(e, query, gold, category, expect_ok, allow=None):
    """跑一条用例，返回 (passed, 记录 dict)。

    allow：允许与 gold 并存返回的合法次卡集合（双意图/弱二卡用例）。
    如「接班的年轻人被元老架空」= T04 继任 + T01 元老 双意图，两卡都相关。
    """
    try:
        a = e.answer(query)
    except Exception as ex:
        return False, dict(query=query, category=category, gold=gold,
                           err="%s: %s" % (type(ex).__name__, ex))

    themes = a.get("themes") or []
    ids = [t.get("id") for t in themes]
    top = ids[0] if ids else None
    ok_flag, theme_flag = bool(a.get("ok")), bool(a.get("theme"))
    text = a.get("text") or ""

    want_ok = (gold is not None) if expect_ok is None else expect_ok
    want_theme = gold is not None

    allow = allow or set()
    top_ok = (top == gold)
    crosstalk = any(x != gold and x not in allow for x in ids) if gold else False
    misaccept = (gold is None) and bool(ids)

    structure_ok = RETURN_KEYS <= set(a)
    fields_ok = all(set(NEW_FIELDS) <= set(t) for t in themes)
    matched_ok = all("matched" in t for t in themes)
    refusal_clean = ok_flag or ("T0" not in text)
    flags_ok = (ok_flag, theme_flag) == (want_ok, want_theme)

    passed = (top_ok and not crosstalk and not misaccept and structure_ok
              and fields_ok and matched_ok and refusal_clean and flags_ok)

    if theme_flag:
        endpoint_ok = all(m in text for m in ALL_MARKS)
        num_info = ("缺:" + ",".join(m for m in ALL_MARKS if m not in text)
                    if not endpoint_ok else "齐全")
    else:
        endpoint_ok = not any(m in text for m in CARD_MARKS)
        num_info = "〔1〕出现" if NUM_MARK in text else "〔1〕未现"

    rec = dict(query=query, category=category, gold=gold, ok=ok_flag, theme=theme_flag,
               top=top, score=(themes[0].get("score") if themes else None), ncard=len(themes),
               want_ok=want_ok, want_theme=want_theme, passed=passed,
               top_ok=top_ok, crosstalk=crosstalk, misaccept=misaccept,
               negative=(gold is None), fields_ok=fields_ok, matched_ok=matched_ok,
               refusal_clean=refusal_clean, structure_ok=structure_ok,
               endpoint_ok=endpoint_ok, num_info=num_info, text=text, themes=themes)
    return passed, rec


def main():
    e = Engine()
    print("=" * 104)
    print("逐条回归：问句 | ok | theme | 首卡id | score | 卡数 | 期望(ok/theme/首卡) | PASS/FAIL")
    print("=" * 104)
    print("%-40s | %-3s | %-5s | %-4s | %-6s | %-3s | %-22s | %s" % (
        "问句", "ok", "theme", "首卡", "score", "卡数", "期望", "结果"))

    recs = []
    for row in CASES:
        query, gold, category, expect_ok = row[:4]
        allow = row[4] if len(row) > 4 else None
        passed, rec = one(e, query, gold, category, expect_ok, allow)
        rec["category"] = category
        if "err" in rec:
            print("%-40s | 调用异常: %s | FAIL" % ((query or "(空串)")[:40], rec["err"]))
            recs.append(rec)
            continue
        print("%-40s | %-3s | %-5s | %-4s | %-6s | %-3d | %-22s | %s" % (
            (query or "(空串)")[:40],
            "T" if rec["ok"] else "F", "T" if rec["theme"] else "F",
            rec["top"] or "-",
            "-" if rec["score"] is None else rec["score"],
            rec["ncard"],
            "%s/%s/%s" % ("T" if rec["want_ok"] else "F",
                          "T" if rec["want_theme"] else "F", rec["gold"] or "-"),
            "PASS" if passed else "FAIL"))
        recs.append(rec)

    valid = [r for r in recs if "err" not in r]
    print()
    print("=" * 104)
    print("指标统计")
    print("=" * 104)
    pos = [r for r in valid if not r["negative"]]
    neg = [r for r in valid if r["negative"]]
    top1 = sum(r["top_ok"] for r in pos)
    cross = sum(r["crosstalk"] for r in pos)
    mis = sum(r["misaccept"] for r in neg)
    if pos:
        print("首卡准确率 = %d/%d = %.1f%%  (期望首卡非空用例中首卡命中)" %
              (top1, len(pos), 100.0 * top1 / len(pos)))
        print("串台率     = %d/%d = %.1f%%  (期望首卡非空用例中返回了非gold卡)" %
              (cross, len(pos), 100.0 * cross / len(pos)))
    if neg:
        print("误认率     = %d/%d = %.1f%%  (gold=空 用例中仍返回主题卡)" %
              (mis, len(neg), 100.0 * mis / len(neg)))
    pass_n = sum(1 for r in recs if r.get("passed"))
    print("用例 PASS  = %d/%d" % (pass_n, len(CASES)))

    print()
    print("=" * 104)
    print("额外断言")
    print("=" * 104)
    bad_t0 = [(r["category"], r["query"]) for r in valid
              if not r["ok"] and not r["refusal_clean"]]
    print("断言1 拒答文本无 'T0' 字样 : %s (拒答案例 %d 条)" %
          ("PASS" if not bad_t0 else "FAIL " + str(bad_t0),
           sum(1 for r in valid if not r["ok"])))

    themed = [r for r in valid if r["theme"]]
    field_bad = [(r["category"], r["top"]) for r in themed if not r["fields_ok"]]
    matched_bad = [(r["category"], r["top"]) for r in themed if not r["matched_ok"]]
    print("断言2 主题卡含 score/confidence/reason : %s (主题命中 %d 条)" %
          ("PASS" if not field_bad else "FAIL " + str(field_bad), len(themed)))
    print("断言3 主题卡 matched 字段存在(原样保留前置) : %s" %
          ("PASS" if not matched_bad else "FAIL " + str(matched_bad)))

    cmp_bad = []
    for r in themed:
        try:
            raw = e.theme_search(r["query"], 2)
            raw_map = {t.get("id"): t.get("matched") for t in raw}
            for t in r["themes"]:
                tid = t.get("id")
                want = raw_map.get(tid)
                if isinstance(want, list) and t.get("matched") != want:
                    cmp_bad.append("%s/%s" % (r["category"], tid))
        except Exception as ex:
            cmp_bad.append("%s: %s" % (r["category"], type(ex).__name__))
    print("断言4 matched 与 theme_search 逐项一致(原样) : %s" %
          ("PASS" if not cmp_bad else "FAIL " + str(cmp_bad)))

    print()
    print("=" * 104)
    print("端点测试（前端渲染兼容）")
    print("=" * 104)
    ep_bad = [(r["category"], r["query"]) for r in valid if not r["endpoint_ok"]]
    strict_bad = [(r["category"], r["query"]) for r in valid
                  if (not r["theme"]) and NUM_MARK in r["text"]]
    print("兼容层(theme=True含4标记 / theme=False无案例卡专属标记) : %s (检查 %d 条)" %
          ("PASS" if not ep_bad else "FAIL " + str(ep_bad), len(valid)))
    for r in valid:
        print("   - %-24s theme=%s 〔N〕标记=%s" %
              (r["category"][:24], "T" if r["theme"] else "F", r["num_info"]))
    print("严格层(theme=False 连 〔1〕 也不得出现) : %s" %
          ("PASS" if not strict_bad else "INFO " + str(strict_bad)))
    print("注：原文层溯源也用 〔N〕 编号，但 mobile.html 在 theme=False 时走 rawanswer，"
          "不解析该编号，故严格层命中仅作提示，不影响兼容判定。")

    print()
    print("=" * 104)
    total_fail = (pass_n != len(CASES)) or bool(bad_t0) or bool(field_bad) or bool(matched_bad) or bool(cmp_bad) or bool(ep_bad)
    print("总计：用例 %d/%d PASS；断言失败 %d；端点失败 %d => %s" %
          (pass_n, len(CASES), len(bad_t0) + len(field_bad) + len(matched_bad) + len(cmp_bad),
           len(ep_bad), "PASS" if not total_fail else "FAIL"))
    print("=" * 104)
    return 0 if not total_fail else 1


if __name__ == "__main__":
    sys.exit(main())
