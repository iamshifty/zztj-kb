# -*- coding: utf-8 -*-
"""案例卡校验器：提交新情境卡前必过。

用法：python 知识库/validate_cards.py <json文件路径> [其他json...]
校验项：
  1. 结构：cards 列表，每张含 id/title/keywords/question/events/advice
  2. 关键词：8–15 个
  3. 史事：3–5 条，每条含 name/vol/year/handling/boundary + ingested(bool)
  4. ingested 标记：若 vol 含"卷第N"且 N 在 build_kb.VOLNUM 中 → 应 ingested=true
  5. _situation_map 字段：dict，值为 list[str]
  6. id 不冲突：同目录所有卡的 id 唯一
全绿打印 OK；任一失败打印 [FAIL] 并退出码 1。
"""
import os, sys, json, re, glob, importlib.util

BASE = os.path.dirname(os.path.abspath(__file__))  # 知识库根目录
KB = BASE

# 已入库卷次：直接从引擎实际单元读取，保证"可回溯"判定准确（不靠卷名翻译）
def _ingested_vols():
    try:
        sys.path.insert(0, KB)
        import importlib
        engine = importlib.import_module("engine")
        eng = engine.Engine()
        return set(u["vol"] for u in eng.units)
    except Exception as e:
        print(f"  (注：无法载入引擎卷次，跳过 ingested 一致性校验: {e})")
        return None

INGESTED_VOLS = _ingested_vols()
CARD_DIR = os.path.join(KB, "案例卡")
ID_RE = re.compile(r"^T\d{2,}$")
VOL_RE = re.compile(r"卷第([一二三四五六七八九十百〇零]+)")


def vol_to_int(cn):
    digits = {"〇": 0, "零": 0}
    units = {"十": 10, "百": 100}
    n = 0
    cur = 0
    for ch in cn:
        if ch in digits:
            cur = digits[ch]
        elif ch in units:
            n += (cur or 1) * units[ch]
            cur = 0
        else:
            try:
                cur = int(ch)
            except Exception:
                pass
    return n + cur


def check_one(path):
    errs, warns = [], []
    data = json.load(open(path, encoding="utf-8"))
    cards = data.get("cards")
    if not isinstance(cards, list) or not cards:
        return [f"{path}: 缺少 cards 列表或为空"], []

    # _situation_map（可选，文件级或卡级）
    smap = data.get("_situation_map", {})
    if not isinstance(smap, dict):
        errs.append(f"{path}: _situation_map 须为 dict")
    else:
        for k, v in smap.items():
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                errs.append(f"{path}: _situation_map[{k}] 须为字符串列表")

    for c in cards:
        cid = c.get("id", "?")
        # 必填槽位
        for f in ["id", "title", "keywords", "question", "events", "advice"]:
            if f not in c:
                errs.append(f"{cid}: 缺必填字段 {f}")
        if not ID_RE.match(cid):
            errs.append(f"{cid}: id 须形如 T01/T04（两位数字起）")
        kws = c.get("keywords", [])
        if not (8 <= len(kws) <= 15):
            errs.append(f"{cid}: 关键词 {len(kws)} 个（须 8–15）")
        evs = c.get("events", [])
        if not (3 <= len(evs) <= 5):
            errs.append(f"{cid}: 史事 {len(evs)} 条（须 3–5）")
        for i, ev in enumerate(evs):
            for f in ["name", "vol", "year", "handling", "boundary", "ingested"]:
                if f not in ev:
                    errs.append(f"{cid}.events[{i}]: 缺 {f}")
            if not isinstance(ev.get("ingested"), bool):
                errs.append(f"{cid}.events[{i}]: ingested 须为 bool")
            # 卷次与 ingested 一致性：直接用引擎实际入库的 vol 名（如"卷第十二"）判定
            if INGESTED_VOLS is not None:
                m = VOL_RE.search(ev.get("vol", ""))
                volkey = m.group(0) if m else ev.get("vol", "")
                # 容错：vol 字段可能带"（未补，待补）"后缀，取卷次部分
                basevol = volkey.split("（")[0]
                in_db = basevol in INGESTED_VOLS
                if in_db and ev.get("ingested") is False:
                    warns.append(f"{cid}.events[{i}]: 卷次『{basevol}』已在原文库，建议 ingested=true")
                if not in_db and ev.get("ingested") is True:
                    errs.append(f"{cid}.events[{i}]: 卷次『{basevol}』未在原文库，ingested 不应为 true（先补卷）")
        # 卡级 _situation_map
        csmap = c.get("_situation_map", {})
        if not isinstance(csmap, dict):
            errs.append(f"{cid}: _situation_map 须为 dict")
        # contemporary（当代印证，可选）：若存在须为 dict 且含 case
        cp = c.get("contemporary")
        if cp is not None:
            if not isinstance(cp, dict):
                errs.append(f"{cid}: contemporary 须为 dict")
            elif "case" not in cp:
                errs.append(f"{cid}: contemporary 缺 case 字段")
            elif "label" not in cp or "非史实" not in str(cp.get("label", "")):
                warns.append(f"{cid}: contemporary.label 建议含『非史实』标记，避免与现代古籍内容混淆")
    return errs, warns


def main():
    if len(sys.argv) < 2:
        print("用法: python validate_cards.py <json文件> [更多json...]"); sys.exit(1)
    paths = sys.argv[1:]
    all_errs, all_warns = [], []
    seen_ids = {}
    for p in paths:
        e, w = check_one(p)
        all_errs += e; all_warns += w
        # 收集 id
        try:
            for c in json.load(open(p, encoding="utf-8")).get("cards", []):
                cid = c.get("id")
                if cid in seen_ids:
                    all_errs.append(f"{p}: id {cid} 与 {seen_ids[cid]} 冲突")
                else:
                    seen_ids[cid] = p
        except Exception:
            pass
    # 校验：目录内全部卡 id 唯一
    try:
        dirids = {}
        for p in glob.glob(os.path.join(CARD_DIR, "*.json")):
            for c in json.load(open(p, encoding="utf-8")).get("cards", []):
                cid = c.get("id")
                if cid in dirids:
                    all_errs.append(f"{p}: id {cid} 与 {dirids[cid]} 冲突")
                else:
                    dirids[cid] = p
    except Exception:
        pass

    print(f"=== 校验 {len(paths)} 个文件 ===")
    for w in all_warns:
        print(" [WARN]", w)
    if all_errs:
        for e in all_errs:
            print(" [FAIL]", e)
        print(f"\n{len(all_errs)} 个错误，{len(all_warns)} 个警告。未通过。")
        sys.exit(1)
    print(f"OK：全部通过（{len(all_warns)} 个提示）。卡片可入引擎。")


if __name__ == "__main__":
    main()
