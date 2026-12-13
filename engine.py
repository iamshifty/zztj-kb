# -*- coding: utf-8 -*-
"""《资治通鉴》企业管理知识库 · 混合检索与问答引擎

链路：查询归一 → bigram词法召回 + LSA语义召回 → RRF融合 → 溯源输出
原则（严格遵循方案）：史实可溯源、解读不杜撰、无据拒答。
零依赖：标准库 + numpy。数据全内存加载，线程安全。
"""
import os, re, json, sqlite3, math
from collections import Counter
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "zztj_kb.db")
VEC = os.path.join(BASE, "vectors.npz")

# 古今词映射（承接方案 §查询改写：古今词映射 + 别名归一）
ALIAS = {
    "曹操": ["曹孟德", "魏武帝"], "唐太宗": ["李世民"], "刘邦": ["汉高祖", "沛公"],
    "授权": ["无为"], "纳谏": ["谏言", "进谏"], "用人": ["任人", "知人"],
    "改革": ["变法", "改制"], "危机": ["败亡", "祸乱"],
}
REV = {a: k for k, vs in ALIAS.items() for a in vs}


def normalize(q):
    """查询归一：别名→标准词，去标点。"""
    for a, std in REV.items():
        q = q.replace(a, std)
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", " ", q).strip()


def bigrams(text):
    t = re.sub(r"\s+", "", text)
    return [t[i:i+2] for i in range(len(t) - 1)]


def card_feats(text, stop):
    """卡片轻量向量特征：中文单字 + bigram，过滤通用词素。

    原文 LSA 的 Vt 用词表在古汉语语料上训练，对案例卡的现代口语覆盖极低
    （实测卡 question 仅 2–9 个 bigram 在 vocab 内），故主题层另建卡内向量，
    不复用 Vt、不重建 vectors.npz。
    """
    t = re.sub(r"\s+", "", normalize(text))
    grams = [t[i:i+2] for i in range(len(t) - 1)]
    return [g for g in grams + list(t) if len(g) == 1 or g not in stop]


class Engine:
    def __init__(self):
        # 全量预加载，避免线程间共享 SQLite 连接
        con = sqlite3.connect(DB)
        con.row_factory = sqlite3.Row
        self.units = [dict(r) for r in con.execute("SELECT * FROM units ORDER BY uid")]
        # 倒排表 -> {gram: [(uid_idx, tf), ...]}
        self.inv = {}
        for r in con.execute("SELECT gram,uid,tf FROM inv"):
            self.inv.setdefault(r[0], []).append((r[1], r[2]))
        con.close()
        self.uids = [u["uid"] for u in self.units]
        self.uid2i = {u: i for i, u in enumerate(self.uids)}
        self.byuid = {u["uid"]: u for u in self.units}

        d = np.load(VEC)
        self.vocab = {g: i for i, g in enumerate(d["vocab"])}
        self.idf = d["idf"]
        self.Vt = d["Vt"]
        self.sem = d["sem"]

    def lexical(self, q, topk=40):
        """bigram 词法召回：BM25 近似打分。"""
        grams = [g for g in bigrams(q) if g in self.inv]
        if not grams:
            return {}
        scores = {}
        N = len(self.units)
        for g in grams:
            rows = self.inv[g]
            df = len(rows)
            idf = np.log((N - df + 0.5) / (df + 0.5) + 1)
            for uid, tf in rows:
                scores[uid] = scores.get(uid, 0) + idf * (1 + np.log(tf))
        return dict(sorted(scores.items(), key=lambda x: -x[1])[:topk])

    def semantic(self, q, topk=40):
        """LSA 语义召回：查询投影到潜在空间后余弦相似度。"""
        grams = [g for g in bigrams(q) if g in self.vocab]
        if not grams:
            return {}
        v = np.zeros(len(self.vocab), dtype=np.float32)
        for g in grams:
            j = self.vocab[g]
            v[j] += 1 + np.log(self.idf[j])
        n = np.linalg.norm(v)
        if n > 0:
            v /= n
        qsem = v @ self.Vt.T
        qn = np.linalg.norm(qsem)
        if qn > 0:
            qsem /= qn
        sims = self.sem @ qsem
        order = np.argsort(-sims)[:topk]
        return {self.uids[i]: float(sims[i]) for i in order if sims[i] > 0.01}

    @staticmethod
    def rrf(a, b, k=60):
        """RRF 融合：score = Σ 1/(k+rank)。"""
        out = {}
        for src in (a, b):
            for rank, uid in enumerate(src, 1):
                out[uid] = out.get(uid, 0) + 1.0 / (k + rank)
        return dict(sorted(out.items(), key=lambda x: -x[1]))

    def search(self, query, topk=5):
        q = normalize(query)
        if not q:
            return []
        lex = self.lexical(q)
        sem = self.semantic(q)
        fused = self.rrf(list(lex), list(sem))
        results = []
        for uid, score in list(fused.items())[:topk]:
            d = dict(self.byuid[uid])
            d["score"] = round(score, 5)
            d["lex_hit"] = round(float(lex.get(uid, 0)), 3)
            d["sem_hit"] = round(sem.get(uid, 0), 3)
            # 命中片段：展示查询词实际命中的位置上下文，避免长单元开头看似不相关
            text = d["text"]
            grams = [g for g in bigrams(q) if g in text]
            if grams:
                pos = min(text.find(g) for g in grams if text.find(g) >= 0)
                lo, hi = max(0, pos - 24), min(len(text), pos + 60)
                d["excerpt"] = ("…" if lo > 0 else "") + text[lo:hi].strip() + ("…" if hi < len(text) else "")
            else:
                d["excerpt"] = text[:84].strip() + ("…" if len(text) > 84 else "")
            results.append(d)
        return results

    def evidence(self, query):
        """证据充分性门禁：查询词的命中覆盖是否足以支撑作答。

        方案红线「无据拒答」的工程落地。误召回典型：查询「魏征谏唐太宗」，
        仅「太宗」1 个 bigram 命中（1/5），LSA 语义投影到无关文档，
        若不设门禁会返回假答案。
        """
        grams = set(bigrams(normalize(query)))
        if not grams:
            return False, 0, 0, []
        hit = [g for g in grams if g in self.inv]
        coverage = len(hit) / len(grams)
        # 门槛：至少 2 个不同 bigram 命中；查询本身仅 1 个 bigram 时要求全部命中
        sufficient = (len(hit) >= 2) or (len(grams) == 1 and len(hit) == 1)
        return sufficient, round(coverage, 3), len(grams), hit

    # ---------- 管理主题层（案例卡）情境检索 ----------
    CARD_DIR = os.path.join(BASE, "案例卡")

    # 基础情境映射（内置）；新卡可在 JSON 内用 _situation_map 字段扩充，自动合并
    SITUATION_MAP = {
        "元老": ["退休元老", "致仕", "挂帅", "元老"], "挂帅": ["挂帅", "镇场", "董事长不理事"],
        "退": ["致仕", "善后安置", "元老恋栈"], "在职": ["在职", "公务员", "事业单位"],
        "经商": ["在职官员经商", "代持", "利益冲突"], "持股": ["代持", "亲属持股", "利益冲突"],
        "参股": ["参股不控股", "合资", "股权控制"], "推广": ["复制失控", "推恩", "中央地方"],
        "控制": ["印章共管", "财务委派", "垂直监督"], "全国": ["复制失控", "推恩", "郡县制"],
        "合作": ["合资", "参股不控股"], "合资": ["合资", "参股不控股"],
    }

    # ---------- 触发层调优参数（单一口径；不读写卡片 JSON / vectors.npz） ----------
    # 只过滤 bigram 通道，完整关键词不受影响；"名义/身份/编制/在职/合作"是卡片
    # 完整关键词的组成部分，不能全局停用，改由映射置信度处理。
    STOP_BIGRAMS = {"如何", "怎么", "什么", "是否", "能否", "可以", "应该", "现在",
                    "我们", "一个", "这个", "问题", "情况", "公司", "服务", "对外"}
    # 泛化触发词：字面覆盖广、易把别卡带出来（如 合作→T03、上游→T07）
    WEAK_TRIGGERS = {"合作", "合资", "全国", "控制", "推广", "上游", "上游是一家"}
    MAP_CONF = 0.35          # 映射命中词的基础置信度（原为 1.0，虚高主因）
    AMBIG_PENALTY = 0.5      # 触发词出现在 >=2 张卡（数据驱动判歧义）
    WEAK_PENALTY = 0.5       # 泛化触发词再降一档
    RESIDUAL_W = 0.25        # 散 bigram 单价（完整关键词=1.0）
    RESIDUAL_CAP = 0.6       # 单卡散 bigram 贡献上限，抑制长卡堆分
    ALPHA = 0.5              # 词法 L / 整句语义 S 的融合权重
    L_MIN = 0.15             # 词法准入线
    S_SOFT = 0.10            # 语义软下限（与 L_MIN 联合准入）
    S_HARD = 0.28            # 纯语义兜底准入线（零字面命中时）
    ACCEPT = 0.20            # 终分门槛
    DELTA = 0.10             # 多卡裁决：top1-top2 < DELTA 才保留第二张
    SITUATION_MARKERS = ("如何", "怎么", "怎样", "怎么办", "能否", "可不可以",
                         "该不该", "要不要", "是否", "什么办法", "如何处理", "怎么处理",
                         "多少", "几", "为什么", "多少钱", "价格", "价钱")
    # 史料问句短路：纯史料问法不走情境拒答，保留现网原文检索链路
    HISTORY_MARKERS = ("卷", "第", "年", "帝", "王", "使", "伐", "谏", "诏",
                       "侯", "将", "军", "即位", "在位", "主")
    # 史料短路标记拆强/弱：强标记歧义低，直接判史料问句；弱标记「年」「第」过于通用，
    # 仅在不含现代时间词时才作为史料判据，否则「今年黄金价格」「明年房价」会被误判纯
    # 史料问句、滑过域外门禁走原文层（"无据拒答"红线破口）。古年份问句（贞明三年/
    # 公元六二六年）不含现代时间词，仍靠弱标记「年」正常识别。
    HISTORY_STRONG = ("卷", "帝", "王", "使", "伐", "谏", "诏", "侯", "将", "军",
                      "即位", "在位", "主")
    HISTORY_WEAK = ("年", "第")
    MODERN_TIME_MARKERS = ("今年", "明年", "去年", "前年", "今天", "明天", "昨天",
                           "本周", "上周", "本月", "上月", "这周", "下周", "下月")
    MANAGEMENT_MARKERS = ("公司", "合伙", "团队", "骨干", "离职", "甲方", "乙方",
                          "股东", "董事", "股权", "编制", "退休", "接班", "交班",
                          "元老", "老板", "上游", "下游", "分包", "项目", "服务",
                          "合作", "身份", "名义", "挂靠", "内耗", "派系", "大哥", "傍")
    # 域外/现代生活商业主题词：命中即判为域外情境问句（R1 拒答），不再滑入原文层。
    # 「价格」「价钱」已并入 SITUATION_MARKERS，此处不重复；「Python」大小写各一，
    # 因 normalize() 不改大小写。构成史事问法（含 HISTORY_MARKERS）时不在此拦截。
    OUT_OF_SCOPE_MARKERS = ("预算", "金价", "股市", "股票", "房价", "工资", "薪水",
                            "装修", "菜谱", "食谱", "编程", "python", "Python", "减肥",
                            "天气", "快递", "发票", "报税", "社保", "公积金", "考试", "作业")

    def load_theme(self):
        """自动发现案例卡目录内所有 *.json；保留原始 keywords，一次性建索引。"""
        if getattr(self, "_theme_idx", None) is not None:
            return self._theme_idx["cards"]
        import glob as _glob
        cards, smap = [], {}
        for fp in sorted(_glob.glob(os.path.join(self.CARD_DIR, "*.json"))):
            try:
                data = json.load(open(fp, encoding="utf-8"))
            except Exception:
                continue
            smap.update(data.get("_situation_map", {}))
            for c in data.get("cards", []):
                smap.update(c.get("_situation_map", {}))
                kws_raw = list(c.get("keywords", []))
                kws = set(kws_raw)
                for w in kws_raw:
                    kws |= set(bigrams(w))
                cards.append(dict(id=c.get("id"), title=c.get("title"), question=c.get("question", ""),
                                   events=c.get("events", []), advice=c.get("advice", ""),
                                   contemporary=c.get("contemporary"),
                                   keywords=kws_raw, kw_set=kws, src=os.path.basename(fp)))
        self._extra_situation = smap
        self._theme_idx = self._build_card_index(cards)
        return cards

    def _theme(self):
        """懒加载并返回主题层索引（幂等）。"""
        if getattr(self, "_theme_idx", None) is None:
            self.load_theme()
        return self._theme_idx

    def _build_card_index(self, cards):
        """建卡级 IDF、触发词歧义度与卡内轻量情境向量；纯内存，不写盘。"""
        n = len(cards)
        # 卡级 DF：df=出现在几张卡的 kw_set 里；df>=4 丢弃，3->0.4，2->0.7
        df = Counter()
        for c in cards:
            df.update(set(c["kw_set"]))
        idf = {g: math.log((n + 1) / (df[g] + 1)) + 1 for g in df}
        mx = max(idf.values()) if idf else 1.0
        idf = {g: v / mx for g, v in idf.items()}
        for g, d in list(df.items()):
            if d >= 4:
                idf.pop(g, None)
            elif d == 3:
                idf[g] *= 0.4
            elif d == 2:
                idf[g] *= 0.7

        full_map = dict(self.SITUATION_MAP)
        full_map.update(getattr(self, "_extra_situation", {}))
        # 触发词歧义度：出现在 >=2 张卡的题面/关键词即视为全局歧义词
        amb = {}
        for phrase in full_map:
            amb[phrase] = sum(1 for c in cards
                              if phrase in (c["title"] + c["question"] + " ".join(c["keywords"])))

        # 卡内向量：title + question + keywords 的单字/bigram TF-IDF（question 为主信号）
        docs = [card_feats(c["title"] + " " + c["question"] + " " + " ".join(c["keywords"]),
                           self.STOP_BIGRAMS) for c in cards]
        sdf = Counter()
        for d in docs:
            sdf.update(set(d))
        sv = {g: i for i, g in enumerate(sdf)}
        sf = {g: math.log((n + 1) / (d + 1)) + 1 for g, d in sdf.items()}
        S = np.zeros((n, len(sv)), dtype=np.float32)
        for i, d in enumerate(docs):
            tf = Counter(d)
            for g, cnt in tf.items():
                S[i, sv[g]] = (1 + math.log(cnt)) * sf[g]
        S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
        return dict(cards=cards, full=full_map, idf=idf, amb=amb, S=S, sv=sv, sf=sf)

    def _card_vec(self, text):
        """查询投影到卡内轻量向量空间，与 _build_card_index 同一套特征与权重。"""
        ix = self._theme_idx
        tf = Counter(card_feats(text, self.STOP_BIGRAMS))
        v = np.zeros(len(ix["sv"]), dtype=np.float32)
        for g, cnt in tf.items():
            if g in ix["sf"]:
                v[ix["sv"][g]] = (1 + math.log(cnt)) * ix["sf"][g]
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def theme_search(self, query, topk=3):
        """情境检索：词法概念分 L + 整句情境语义分 S，单一打分/准入/裁决口径。"""
        ix = self._theme()
        cards = ix["cards"]
        q_raw = normalize(query)
        q_compact = re.sub(r"\s+", "", q_raw)
        qk = {g for g in bigrams(q_raw) if g not in self.STOP_BIGRAMS}

        # 旧 matched 口径原样保留（扩展词参与），供展示兼容；新字段另算。
        qk_legacy = set(bigrams(q_raw))
        for phrase, kws in ix["full"].items():
            if phrase in query:
                for kw in kws:
                    qk_legacy.add(kw)
                    qk_legacy |= set(bigrams(kw))

        # 映射词只作弱证据，不再把其 bigram 免费灌进概念通道
        mapped = {}
        for phrase, kws in ix["full"].items():
            if phrase in q_raw:
                conf = self.MAP_CONF
                if ix["amb"].get(phrase, 0) >= 2:
                    conf *= self.AMBIG_PENALTY
                if phrase in self.WEAK_TRIGGERS:
                    conf *= self.WEAK_PENALTY
                for kw in kws:
                    mapped[kw] = max(mapped.get(kw, 0.0), conf)

        qv = self._card_vec(q_raw)
        out = []
        for i, c in enumerate(cards):
            L, covered = 0.0, set()
            direct, weak, residual = [], [], set()
            for kw in c["keywords"]:
                conf = 1.0 if kw in q_compact else mapped.get(kw, 0.0)
                if conf <= 0:
                    continue
                if conf == 1.0:
                    direct.append(kw)
                else:
                    weak.append(kw)
                L += conf * ix["idf"].get(kw, 0.8)
                covered |= set(bigrams(kw))
            residual = {g for g in (qk | {g for k in mapped for g in bigrams(k)})
                        if g in c["kw_set"] and g not in covered}
            L += min(self.RESIDUAL_CAP,
                     sum(self.RESIDUAL_W * ix["idf"].get(g, 0.5) for g in residual))
            total = sum(ix["idf"].get(k, 0.8) for k in c["keywords"])
            L = L / math.sqrt(total) if total else 0.0

            S = float(ix["S"][i] @ qv)
            score = self.ALPHA * L + (1 - self.ALPHA) * S
            admit = ((L >= self.L_MIN and S >= self.S_SOFT) or S >= self.S_HARD) and score >= self.ACCEPT
            if not admit:
                continue

            d = dict(c)
            d.pop("kw_set", None)
            d.pop("keywords", None)
            d["matched"] = sorted(qk_legacy & c["kw_set"])[:8]
            d["matched_original"] = sorted(qk & c["kw_set"])[:8]
            d["score"] = round(score, 3)
            d["lex_score"] = round(L, 3)
            d["sem_score"] = round(S, 3)
            if direct:
                reason = "直接命中关键词：" + "、".join(direct[:3]) + f"；情境语义相似度 {S:.2f}"
            elif weak:
                reason = "命中情境扩展词（已降权）：" + "、".join(weak[:3]) + f"；情境语义相似度 {S:.2f}"
            elif residual:
                reason = "命中词素：" + "、".join(sorted(residual)[:4]) + f"；情境语义相似度 {S:.2f}"
            else:
                reason = f"整句情境语义接近（{S:.2f}），无字面命中"
            d["reason"] = reason
            d["confidence"] = "high" if score >= 0.8 else ("medium" if score >= 0.55 else "low")
            out.append(d)

        out.sort(key=lambda x: -x["score"])
        # 多卡裁决：分差小于 DELTA 才附带弱二卡，否则只返回 top1
        if len(out) > 1 and (out[0]["score"] - out[1]["score"]) >= self.DELTA:
            out = out[:1]
        return out[:topk]

    def _is_situation_query(self, query):
        """情境问句判定：疑问词 / 任一触发词 / S_max>=0.10 任一成立即为情境问句。

        纯史料问句（卷次/人物/年号/史事动词且无企业治理角色词）短路，保留原文链路。
        """
        q = normalize(query)
        # 有效史料判据：强标记直接算；弱标记「年/第」仅在不含现代时间词时才算——
        # 避免「今年黄金价格」「明年房价」被误判纯史料问句而滑过域外门禁。
        modern_time = any(m in q for m in self.MODERN_TIME_MARKERS)
        hist = (any(m in q for m in self.HISTORY_STRONG)
                or ((not modern_time) and any(m in q for m in self.HISTORY_WEAK)))
        if hist and not any(m in q for m in self.MANAGEMENT_MARKERS):
            return False
        # 域外主题拒答门禁（"无据拒答"红线）：现代生活/商业词且不构成史事问法时，
        # 直接判为域外情境问句，交 answer() 的 R1 分支如实拒答；避免「预算多少」
        # 「黄金价格」这类高词频 bigram 被原文层 search()+evidence() 门禁误放行。
        if any(m in q for m in self.OUT_OF_SCOPE_MARKERS) and not hist:
            return True
        if any(m in q for m in self.SITUATION_MARKERS):
            return True
        ix = self._theme()
        if any(p in q for p in ix["full"]):
            return True
        qv = self._card_vec(q)
        smax = max((float(ix["S"][i] @ qv) for i in range(len(ix["cards"]))), default=0.0)
        return smax >= self.S_SOFT

    @staticmethod
    def _theme_text(themes):
        lines = ["【命中的管理情境案例卡】"]
        for i, t in enumerate(themes, 1):
            lines.append(f"\n〔{i}〕{t['id']}·{t['title']}\n情境：{t['question']}")
            for ev in t["events"]:
                tag = "〔已入库〕" if ev.get("ingested") else "〔待补卷〕"
                lines.append(f"  · {ev['name']}（{ev['vol']}）{tag}")
                lines.append(f"    处置：{ev['handling']}")
                lines.append(f"    边界：{ev['boundary']}")
            lines.append(f"  ▶ 对本局：{t['advice']}")
            cp = t.get("contemporary")
            if cp:
                tag = cp.get("label", "非史实")
                # label 若已含"非史实"则不再重复加前缀，避免"当代印证（当代印证（非史实））"
                tagshort = tag if "非史实" in tag else f"{tag}（非史实）"
                lines.append(f"  ◆ 当代印证 [{tagshort}]：{cp.get('case', '')}")
                lines.append(f"    （来源：{cp.get('source', '公开案例，非本库古籍内容')}）")
        lines.append("\n【说明】『对本局』与『当代印证』均为基于史事的提炼解读，非原文直引；当代印证非史实，仅作管理对照。标〔待补卷〕史事引用前须补对应卷核对原文。（若本卡与你的问题不符，可补充更具体的情境词——如人物身份、关键动作、所在行业——再问一次；本库不会仅凭相似词面强行套用。）")
        return "\n".join(lines)

    def answer(self, query):
        """检索式问答：主题层单一口径准入 → 情境拒答 → 原文检索+溯源。"""
        # R0 空词素
        if not normalize(query).strip():
            return {"ok": False, "theme": False,
                    "text": "未能识别有效的提问词素，请补充卷次、人物或具体情境后再问。",
                    "sources": [], "themes": []}

        themes = self.theme_search(query, 2)
        if themes:
            return {"ok": True, "theme": True, "text": self._theme_text(themes),
                    "sources": [], "themes": [dict(id=t["id"], title=t["title"], matched=t["matched"],
                                                   score=t["score"], confidence=t["confidence"],
                                                   reason=t["reason"], matched_original=t["matched_original"])
                                              for t in themes]}
        # R1 情境问句零准入：如实拒答，不回退原文层，不牵强类比
        if self._is_situation_query(query):
            return {"ok": False, "theme": False,
                    "text": ("本库未找到与你的情境可靠对应的史事；为避免牵强类比，不给出类比回答。"
                             "请补充更具体的人物身份、关键动作或行业背景后再问。"),
                    "sources": [], "themes": []}

        rs = self.search(query, topk=3)
        sufficient, coverage, ngram, hit = self.evidence(query)
        if not rs or rs[0]["score"] < 0.008:
            return {"ok": False, "theme": False,
                    "text": "知识库未检索到相关记载，无法作答。请补充卷次/人物/年份，或换用原文中的关键词。",
                    "sources": [], "themes": []}
        # R2 证据不足（原口径保留）
        if not sufficient or rs[0]["lex_hit"] < 5:
            return {"ok": False, "theme": False,
                    "text": (f"证据不足，暂不作答：查询 {ngram} 个词素中仅命中 {len(hit)} 个"
                             f"（覆盖率 {coverage:.0%}），不足以定位可靠史实。"
                             "请补充卷次、年份或原文中的完整人名/事件名。"),
                    "sources": [], "themes": [],
                    "evidence": {"coverage": coverage, "hits": hit}}
        lines = ["【检索到的相关记载】"]
        sources = []
        for i, r in enumerate(rs, 1):
            loc_label = r.get("cite_loc") or f"djvu第{r['page']}叶"
            cite = f"《资治通鉴·{r['vol']}》 {loc_label} [{r['uid']}]"
            lines.append(f"\n〔{i}〕{r['text']}\n　　溯源：{cite}")
            sources.append(dict(uid=r["uid"], vol=r["vol"], page=r["page"], cite=cite))
        lines.append("\n【说明】以上为原文片段与溯源定位。管理解读需人工基于史实撰写，本库不自动推断。")
        return {"ok": True, "theme": False, "text": "\n".join(lines),
                "sources": sources, "themes": []}

    def stats(self):
        return json.load(open(BASE + "/meta.json", encoding="utf-8"))


if __name__ == "__main__":
    e = Engine()
    print("=== 知识库统计 ===")
    print(json.dumps(e.stats(), ensure_ascii=False, indent=2))
    for q in ["秦王使甘茂伐韩", "纳谏", "贞明三年蜀主", "魏征谏唐太宗"]:
        print("\n=== 检索:", q, "===")
        for r in e.search(q, 3):
            print(f"  {r['score']:.4f} [{r['uid']}] {r['text'][:50]}...")
        a = e.answer(q)
        print("  问答:", "OK" if a["ok"] else "拒答", "|", a["text"][:40])
