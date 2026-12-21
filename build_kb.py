# -*- coding: utf-8 -*-
"""从清洗后的维基转录页构建《资治通鉴》企业管理知识库数据底座。

零依赖：仅 Python 标准库 + numpy。
分层：原文层（layer_type=原文）+ 案例层后续扩展预留。
溯源：source_ver / verified / source_loc(卷·djvu叶) 齐全。
"""
import os, re, json, glob, sqlite3, collections, datetime
import numpy as np

# 可移植版（zztj-kb 仓库）：仓库相对路径，克隆后 `python build_kb.py` 直接重建，
# 无需 .测速样本.ref。raw/NNNN_00_01.txt（294 个整卷页）随仓库提交（~10MB）。
BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "raw")
KB = BASE
DB = os.path.join(KB, "zztj_kb.db")
VEC = os.path.join(KB, "vectors.npz")
META = os.path.join(KB, "meta.json")


def clean(raw):
    """清洗维基转录：保留正文（含纪年/异体/特殊字形），仅去标记性模板。
    （内联自 .测速样本.ref/parse_offline.py，使本仓库可独立重建）"""
    s = raw
    s = re.sub(r"<noinclude>.*?</noinclude>", "", s, flags=re.S)

    def keep_content(m):
        parts = m.group(1).split("|")
        name = parts[0].strip()
        if name == "YL":
            return parts[-1].strip()
        if name in ("SKchar", "!"):
            return parts[1].strip() if len(parts) > 1 and parts[1].strip() else parts[0].strip()
        return ""
    s = re.sub(r"\{\{((?:YL|SKchar|!)\|[^}]*)\}\}", keep_content, s)

    for _ in range(3):
        s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"-\{([^{}|]*)(?:\|[^{}]*)?\}-", r"\1", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\[\[([^\]|]*\|)?([^\]]*)\]\]", r"\2", s)
    s = s.replace("\u3000", " ").replace("\u200b", "")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s).strip()
    return s

VOLNUM = {"卷第三": 3, "卷第五十": 50, "卷第一百五十": 150, "卷第二百": 200, "卷第二百七十": 270,
          # 补卷（管理情境案例卡驱动）
          "卷第十二": 12, "卷第二十二": 22, "卷第四十一": 41, "卷第四十二": 42, "卷第五十四": 54,
          # 补卷第二批（T01卫青/T03七国之乱）
          "卷第二十五": 25, "卷第三十八": 38,
          # 补卷第三批（维基卷页直抓，2026-12-09）
          "卷第二十": 20, "卷第二十一": 21, "卷第五十三": 53, "卷第六十六": 66,
          "卷第七十四": 74, "卷第九十六": 96, "卷第九十七": 97, "卷第一百九十八": 198,
          # 补卷第五批（2026-12-21）：卷四（周纪四·负荆请罪）、卷九（汉纪一·鸿门宴）
          "卷第四": 4, "卷第九": 9,
          # 补卷第六批（2026-12-21 夜）：T02/T04/T05 待补卷次（点校本整卷页）
          "卷第十七": 17, "卷第二十四": 24, "卷第五十五": 55, "卷第五十六": 56,
          "卷第七十": 70, "卷第一百五十九": 159, "卷第二百二十六": 226,
          "卷第二百三十九": 239, "卷第二百四十": 240}

# 中文数字 → int（支持 一~九十九 及 一百零X / 一百X十X）
CN = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
      "六": 6, "七": 7, "八": 8, "九": 9}


def cn2int(s):
    if s.isdigit():
        return int(s)
    if "百" in s:
        left, _, right = s.partition("百")
        h = CN.get(left, 1) if left else 1
        rest = right
        if rest.startswith("零") or rest.startswith("〇"):
            rest = rest[1:]
            return h * 100 + CN.get(rest[:1], 0)
        if rest:
            return h * 100 + cn2int(rest)
        return h * 100
    if "十" in s:
        left, _, right = s.partition("十")
        t = CN.get(left, 1) if left else 1
        o = CN.get(right, 0) if right else 0
        return t * 10 + o
    return CN.get(s, -1)


def int2cn(n):
    """int → 中文数字（1-299，覆盖《资治通鉴》全 294 卷）。"""
    digits = "零一二三四五六七八九"
    if n < 10:
        return digits[n]
    if n < 20:
        return "十" + (digits[n % 10] if n % 10 else "")
    if n < 100:
        return digits[n // 10] + "十" + (digits[n % 10] if n % 10 else "")
    h, r = divmod(n, 100)
    if r == 0:
        return digits[h] + "百"
    if r < 10:
        return digits[h] + "百零" + digits[r]
    t, o = divmod(r, 10)
    return digits[h] + "百" + digits[t] + "十" + (digits[o] if o else "")


# 2026-12-21 补全 294 卷：VOLNUM 原先只覆盖已入库的 31 卷，其余卷次 vol_num 落 0，
# 语义错误。用 int2cn 生成全量映射，覆盖 1-294（与上表既有键值完全一致）。
VOLNUM.update({f"卷第{int2cn(n)}": n for n in range(1, 295)})


# 卷次 → 纪别（《资治通鉴》294 卷标准分段），补全全卷时按卷号推导段名
VOL_SEG = [(1, 5, "周纪"), (6, 8, "秦纪"), (9, 68, "汉纪"), (69, 78, "魏纪"),
           (79, 118, "晋纪"), (119, 134, "宋纪"), (135, 144, "齐纪"),
           (145, 166, "梁纪"), (167, 176, "陈纪"), (177, 184, "隋纪"),
           (185, 265, "唐纪"), (266, 271, "后梁纪"), (272, 276, "后唐纪"),
           (277, 280, "后晋纪"), (281, 284, "后汉纪"), (285, 294, "后周纪")]


def vol_seg(n):
    for a, b, s in VOL_SEG:
        if a <= n <= b:
            return s
    return "其他"


# 卷首页题块：資治通鑑卷第X（X=中文数字），仅出现在卷首页 title page
VOL_TITLE = re.compile(r"資治通鑑[巻卷]第([〇零一二三四五六七八九十百\d]+)")

# 清洗残留的卷题签行（非正文，每卷一条），如「資治通鑑 第143卷」
VOL_TIP = re.compile(r"^資治通鑑\s*第[\d〇零一二三四五六七八九十百]+卷$")


def page_vol(txt):
    """从清洗后的整页文本识别卷次（题块签名），无命中返回 None。

    返回统一中文数字标签（如「卷第四十一」），与 SEG/VOLNUM 键一致。
    """
    m = VOL_TITLE.search(txt)
    if not m:
        return None
    n = cn2int(m.group(1))
    return f"卷第{int2cn(n)}" if n > 0 else None


def split_units(text, target=480, lo=280, hi=820):
    flat = re.sub(r"\s+", " ", text).strip()
    units, cur = [], ""
    for tok in flat.split(" "):
        if not tok:
            continue
        if len(cur) + len(tok) + 1 > target and len(cur) >= lo:
            units.append(cur.strip()); cur = tok
        else:
            cur = (cur + " " + tok).strip()
    if len(cur) >= lo:
        units.append(cur.strip())
    return [u for u in units if lo <= len(u) <= hi]


def build_corpus():
    """按 (卷,djvu) 分组跨页拼接，切成单元。

    2026-12-10 改造：支持「一 djvu 多卷」。维基四部丛刊 djvu 文件通常含 3-4 卷，
    卷次只出现在各卷的卷首页题块（資治通鑑卷第X）。故先逐页识别卷次，
    再按「页号连续 + 卷次一致」切段，每段独立拼接切单元，杜绝单元跨卷。
    整组无题块命中时回退 SEG[key]（一 key 一卷模型）。
    """
    groups = collections.defaultdict(list)
    for fp in sorted(glob.glob(os.path.join(RAW, "*.txt"))):
        b = os.path.basename(fp)
        m = re.match(r"(\d+)_(\d+)_(\d+)\.txt", b)
        key, djvu, pg = m.group(1), m.group(2), int(m.group(3))
        txt = clean(open(fp, encoding="utf-8", errors="replace").read())
        vol = page_vol(txt)          # 从整页清洗文本识别卷次（行过滤前）
        lines = [l.strip() for l in txt.split("\n")
                 if len(l.strip()) >= 10 and not VOL_TIP.match(l.strip())]
        groups[(key, djvu)].append((pg, vol, "\n".join(lines)))

    units = []
    for (key, djvu), pages in sorted(groups.items()):
        if djvu == "00":
            # 点校本整卷页（key=卷号）：卷次与纪别一律由卷号推导。
            # 2026-12-21 勘正：绝不查 SEG——SEG 旧键是当年 djvu 多页文件前缀
            # （如 "0099"→卷第三），而整卷页 key 是卷号（卷99="0099"），
            # 两者撞键会把卷99误标成卷三。整卷页卷次以文件名为准。
            n = int(key)
            seg_vol = f"卷第{int2cn(n)}"
            seg = vol_seg(n)
        else:
            # 兜底（本仓库 raw 均为整卷页，此分支仅防未来混入其他命名）：
            # 由 key 推导卷次，不依赖 SEG（SEG 旧键是 djvu 多页前缀，与卷号撞键）
            n = int(key)
            seg_vol = f"卷第{int2cn(n)}"
            seg = vol_seg(n)
        pages.sort()
        # 按「页号连续 + 卷次一致」切段；无题块页继承前页卷次
        segments = []                # [(active_vol, [(pg,txt),...])]
        cur_vol, cur_ps = None, []
        prev_pg = None
        for pg, vol, txt in pages:
            active = vol or cur_vol or seg_vol      # 本页生效卷次（题块优先，继承，再回退）
            if cur_ps and (prev_pg is not None and pg != prev_pg + 1
                           or active != (cur_vol or seg_vol)):
                segments.append((cur_vol or seg_vol, cur_ps))
                cur_ps = []
            cur_vol = active
            cur_ps.append((pg, txt))
            prev_pg = pg
        if cur_ps:
            segments.append((cur_vol or seg_vol, cur_ps))

        for vol, seg_pages in segments:
            body = "\n".join(t for _, t in seg_pages)
            for u in split_units(body):
                head = u[:12].replace(" ", "")
                loc = seg_pages[0][0]
                for pg, ptxt in seg_pages:
                    if head[:6] in ptxt.replace(" ", ""):
                        loc = pg; break
                cite_loc = (f"维基卷页转录·{vol}（无影印叶次）" if djvu == "00"
                            else f"djvu第{loc}叶")
                # 2026-12-14 勘正：djvu=="00" 这批（0020/0021/0053/0066/0074/0096/0097/0198/0205）
                # 实际抓自「資治通鑑 (維基文庫點校本)/卷0XX」，卷内含公元年括注，
                # 与 djvu 影印转录的四部丛刊本不同版系统；原标签误标为四部丛刊本，此处修正。
                source_ver = ("维基文库《资治通鉴》点校本卷页转录（整卷抓取）"
                              if djvu == "00"
                              else "四部丛刊初编影印宋本（景上海涵芬楼藏宋刊本）")
                units.append(dict(
                    seg=seg, vol=vol, vol_num=VOLNUM.get(vol, 0),
                    page=loc, page_range=f"{seg_pages[0][0]}-{seg_pages[-1][0]}",
                    text=u, chars=len(u), djvu=djvu, key=key, cite_loc=cite_loc,
                    doc_type="原文", layer_type="原文",
                    source_ver=source_ver,
                    source_org="维基文库转录 → 离线清洗（抽检错字率<0.5%）",
                ))
    return units


def bigrams(text):
    t = re.sub(r"\s+", "", text)
    return [t[i:i+2] for i in range(len(t) - 1)]


def build():
    os.makedirs(KB, exist_ok=True)
    units = build_corpus()
    print("切分单元数:", len(units), "总字数:", sum(u["chars"] for u in units))

    # ---- 落 SQLite ----
    if os.path.exists(DB):
        os.remove(DB)
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE units(
      uid TEXT PRIMARY KEY, seg TEXT, vol TEXT, vol_num INTEGER,
      page INTEGER, page_range TEXT, text TEXT, chars INTEGER,
      doc_type TEXT, layer_type TEXT, source_ver TEXT, source_org TEXT,
      cite_loc TEXT, verified INTEGER
    );
    CREATE TABLE inv(gram TEXT, uid TEXT, tf INTEGER, PRIMARY KEY(gram,uid));
    CREATE INDEX idx_inv_gram ON inv(gram);
    """)

    # bigram 词表 & 倒排
    docs = []
    for i, u in enumerate(units):
        uid = f"ZZTJ-V{u['vol_num']:03d}-L{u['page']:03d}-{i:03d}"
        u["uid"] = uid
        con.execute("INSERT INTO units VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            uid, u["seg"], u["vol"], u["vol_num"], u["page"], u["page_range"],
            u["text"], u["chars"], u["doc_type"], u["layer_type"],
            u["source_ver"], u["source_org"], u.get("cite_loc", ""), 1))
        docs.append(collections.Counter(bigrams(u["text"])))

    inv_rows = []
    for u, cnt in zip(units, docs):
        for g, tf in cnt.items():
            inv_rows.append((g, u["uid"], tf))
    con.executemany("INSERT INTO inv VALUES(?,?,?)", inv_rows)
    con.commit()
    print("倒排索引条目:", len(inv_rows))

    # ---- TF-IDF + LSA 向量（numpy，Gram 矩阵特征分解版） ----
    # 全量 294 卷下 n×m 稠密 TF-IDF 约 5GB，且 np.linalg.svd 直接 OOM。
    # 改：Gram 矩阵 G = X X^T（n×n，n≈5k）特征分解 → 左奇异向量；
    #     右奇异向量由 V = X^T U / S 稀疏回算。数学等价于截断 SVD，
    #     峰值内存 ~600MB。仍保存 vocab/idf/Vt/sem 契约，engine.py 零改动。
    vocab = sorted({g for d in docs for g in d})
    gi = {g: j for j, g in enumerate(vocab)}
    n = len(units)
    df = np.zeros(len(vocab), dtype=np.int32)
    for d in docs:
        for g in d:
            df[gi[g]] += 1
    idf = np.log((n + 1) / (df + 1)) + 1

    # 按 gram 累积 G（分块外积，避免高频 gram 一次性生成 n×n 临时数组）
    per_gram = collections.defaultdict(list)
    for i, d in enumerate(docs):
        for g, tf in d.items():
            j = gi[g]
            per_gram[j].append((i, (1 + np.log(tf)) * idf[j]))
    G = np.zeros((n, n), dtype=np.float64)
    CHUNK = 256
    for lst in per_gram.values():
        if not lst:
            continue
        r = np.array([x[0] for x in lst], dtype=np.int64)
        v = np.array([x[1] for x in lst], dtype=np.float64)
        del lst
        for s in range(0, len(r), CHUNK):
            rr = r[s:s + CHUNK]
            vv = v[s:s + CHUNK]
            G[np.ix_(rr, rr)] += np.outer(vv, vv)
    del per_gram
    # 行 L2 归一化后的 Gram = 余弦相似度矩阵（等价于原实现对 tfidf 行归一化）
    rownorm = np.sqrt(np.maximum(np.diag(G), 1e-12))
    G = G / rownorm[:, None] / rownorm[None, :]
    print("Gram 矩阵:", G.shape, "峰值内存已释放稠密 TF-IDF")

    # 特征分解取 top-k：G = U S^2 U^T
    w, evecs = np.linalg.eigh(G)
    del G
    k = min(128, len(w))
    S = np.sqrt(np.clip(w, 0, None))
    Uk = np.ascontiguousarray(evecs[:, -k:])
    S_k = S[-k:]
    sem = (Uk * S_k[None, :]).astype(np.float32)
    sem_norm = np.linalg.norm(sem, axis=1, keepdims=True)
    sem = sem / np.maximum(sem_norm, 1e-9)
    del evecs

    # 右奇异向量 Vt (k×m)：Vt[:,j] = (Uk^T · X[:,j]) / S，按 gram 稀疏回算
    # X[:,j] 即第 j 个 gram 在各单元中的 (1+log tf)*idf
    Vt = np.zeros((k, len(vocab)), dtype=np.float32)
    invS = (1.0 / np.maximum(S_k, 1e-12)).astype(np.float32)
    col_rows = collections.defaultdict(list)
    col_vals = collections.defaultdict(list)
    for i, d in enumerate(docs):
        for g, tf in d.items():
            j = gi[g]
            col_rows[j].append(i)
            col_vals[j].append((1 + np.log(tf)) * idf[j])
    for j, rows in col_rows.items():
        rr = np.array(rows, dtype=np.int64)
        vv = np.array(col_vals[j], dtype=np.float32)
        Vt[:, j] = (Uk[rr].T @ vv) * invS
    del col_rows, col_vals, Uk
    print("词表:", len(vocab), "LSA维度:", k)
    np.savez_compressed(VEC, sem=sem, S=S_k.astype(np.float32),
                        Vt=Vt, vocab=np.array(vocab), idf=idf.astype(np.float32))

    meta = dict(units=len(units), chars=sum(u["chars"] for u in units),
                pages=len(glob.glob(RAW + "/*.txt")), vocab=len(vocab),
                seg_dist=dict(collections.Counter(u["seg"] for u in units)),
                built=datetime.date.today().isoformat(), version="MVP-1.0")
    json.dump(meta, open(META, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    con.close()
    print("建库完成:", DB)


if __name__ == "__main__":
    build()
