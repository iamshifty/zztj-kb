# -*- coding: utf-8 -*-
"""公网大模型三段式链路：语义分析 → 本地知识库检索 → 带溯源回复。

设计红线（与《资治通鉴知识库_大模型演进方案.md》一致）：
  1. 判定层不交给模型：ok/theme/命中哪张卡/是否有据，全部由本地 engine.answer() 决定。
  2. 模型第一步只做「检索扩展词」，不参与命中判定；扩展词只用于原文层召回增强，
     主题层仍用原始 query 判定，防"员工离职"式误读串台。
  3. 模型第二步只做「受约束转述」：只使用 engine 已给出的证据字段，不得新增史实/卷次/uid。
  4. 任何一步失败或校验不过，自动回退 L0（engine.answer 原生 text），断网时亦然。

用法：
  from llm_pipeline import LLMPipeline
  pipe = LLMPipeline()                      # 读 llm_config.local.json，缺文件则纯 L0
  result = pipe.answer_with_llm("...", use_llm=True)
"""
import os, json, re, ssl, time, datetime, hashlib, urllib.request, urllib.error

BASE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(BASE, "llm_config.local.json")
DEFAULT_BASE = "https://api.agnes-ai.cn/v1"
DEFAULT_MODEL = "agnes-2.5-flash"
REFUSE_GUIDE_MARKER = "【换个角度试试】"
# 审计留痕（P0-2）：提示词版本号。STEP1_SYSTEM / STEP2_SYSTEM / REFUSE_GUIDE_SYSTEM
# 任一改动时手动递增此常量，使 llm_meta.context_hash 可区分不同提示词版本。
PROMPT_VERSION = "2026-12-21"
# P0-1：API Key 可经此环境变量注入（不落盘、不进版本库）。
ENV_KEY_VAR = "ZZTJ_LLM_API_KEY"

STEP1_SYSTEM = """你是《资治通鉴》知识库的「检索扩展器」，不是判断者。
任务：把用户的现代口语提问，改写成适合检索古代史书的关键词，帮助召回相关原文。
严格约束：
1. 只输出 JSON：{"terms": ["词1", "词2", ...]}，最多 6 个词，不要解释。
2. 每个词 2–6 字，优先古汉语史事用语（如 继任/交接/退位/避祸/结盟/背弃/用人/纳谏），不要现代管理术语。
3. 不要判断该不该回答，不要给结论，不要编造史实。
4. 若问题与古代史事完全无关，terms 返回空数组。"""

STEP2_SYSTEM = """你是《资治通鉴》知识库的「AI 导读助手」。
任务：把【证据】里的内容写成一段 200–450 字的通俗中文导读，帮用户快速抓住要点。
你可以重新组织语言、调整顺序、把古汉语说成白话，但必须遵守：
1. 只使用【证据】里出现的信息。不得编造史实、人物、卷次、年份、数字、单元ID。
2. 如果引用卷次，必须逐字照抄证据里的卷次写法，不得自己换算或补写。
3. 【对本局】【处置】【边界】是人工提炼的解读，不是《通鉴》原文——不要说成"原文记载""通鉴曰""史载"。
4. 提到【当代印证】内容时必须带"[非史实]"字样，不得说成古籍里的案例。
5. 不得输出〔N〕、处置：、▶ 对本局、◆ 当代印证 这些结构化标记（系统会自动附上原文）。
6. 不得写"证据中未提供""以上基于证据"这类关于证据本身的评论。
7. 直接输出导读正文，不要开场白、不要结语、不要 Markdown 标题。"""

REFUSE_GUIDE_SYSTEM = """你是《资治通鉴》知识库的「改写建议助手」。
本地知识库判定你的提问没有对应的治理情境案例卡。请帮用户把问题改得更具体，
使其能命中库里已有的治理情境案例卡。严格约束：
1. 只基于下方【库内案例卡清单】给出 2–3 条改写建议（"换个角度/补充情境"式）。
2. 每条引导用户补充：人物身份、关键动作、所在行业或股权关系。
3. 明说"本库当前这些卡都没有与你情境可靠对应"。
4. 只能引用清单里已有的案例卡标题；不得新增任何史事、人物名、卷次、单元ID。
5. 输出 2–3 条编号建议，每条不超过 40 字，不要开场白、不要结语、不要 Markdown 标题。"""


class LLMPipeline:
    def __init__(self, cfg_path=CFG_PATH):
        self.cfg = None
        self.base = DEFAULT_BASE
        self.model = DEFAULT_MODEL
        self.key = ""
        self.timeout = 30
        self.enabled = False
        self._last_resp_id = None      # 审计留痕：最近一次成功的 provider 响应 id
        # 先读 local 配置（仅取 base_url/model/timeout；key 优先级见下，绝不打印 key）
        c = None
        if os.path.exists(cfg_path):
            try:
                c = json.load(open(cfg_path, encoding="utf-8"))
                self.base = (c.get("base_url") or DEFAULT_BASE).rstrip("/")
                self.model = c.get("model") or DEFAULT_MODEL
                self.timeout = int(c.get("timeout") or 30)
            except Exception:
                c = None
        # P0-1：API Key 优先取环境变量（非空且非占位即用；此时即使无 local 文件也 enabled=True）。
        # key 只驻留内存，绝不写入文件、绝不打印。
        env_key = (os.environ.get(ENV_KEY_VAR) or "").strip()
        if env_key and not env_key.startswith("sk-REPLACE"):
            self.cfg = c
            self.key = env_key
            self.enabled = True
            return
        # 回退：读 local 配置文件里的 api_key（现状逻辑）。
        if c:
            key = (c.get("api_key") or "").strip()
            if key and not key.startswith("sk-REPLACE"):
                self.cfg = c
                self.key = key
                self.enabled = True

    # ---------- 公网调用（标准库 urllib，零第三方依赖） ----------
    def _chat(self, system, user, max_tokens=700, json_mode=False, retries=5):
        """调用公网 chat/completions；对 429 限流/5xx 退避重试，失败抛异常由上层回退。"""
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last = None
        self._last_resp_id = None      # 审计：每次调用重置，避免残留旧响应 id
        for attempt in range(retries):
            req = urllib.request.Request(
                self.base + "/chat/completions", data=data,
                headers={"Authorization": "Bearer " + self.key,
                         "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout,
                                            context=ssl.create_default_context()) as r:
                    d = json.load(r)
                # 审计留痕：记录 provider 响应 id（若有），供 llm_meta.provider_resp_id
                self._last_resp_id = d.get("id")
                return d["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as ex:
                last = ex
                # 429 限流 / 5xx 服务端错误 → 指数退避重试；其余（401/403 等）立即失败
                if ex.code == 429 or 500 <= ex.code < 600:
                    time.sleep(min(2 ** attempt * 3, 30))
                    continue
                raise
            except Exception as ex:
                last = ex
                if attempt < retries - 1:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise
        raise last if last else RuntimeError("llm call failed")

    # ---------- 第一段：语义分析 → 检索扩展词 ----------
    def expand_terms(self, query):
        if not self.enabled:
            return []
        try:
            out = self._chat(STEP1_SYSTEM, "用户问题：" + query,
                             max_tokens=150, json_mode=True)
            obj = json.loads(out)
            terms = obj.get("terms") or []
            if not isinstance(terms, list):
                return []
            clean = []
            for t in terms:
                if isinstance(t, str):
                    t = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", t)
                    if 1 <= len(t) <= 12:
                        clean.append(t)
            return clean[:6]
        except Exception:
            return []

    # ---------- 第二段：本地检索（判定层不外迁） ----------
    def local_retrieve(self, engine, query, terms):
        """主题层命中 → 完全跳过语义扩展（防串台）；原文层才用扩展词增强召回。

        命中判定（ok/theme/哪张卡/是否有据）永远只来自 engine.answer(query) 的原始 query 结果。
        扩展词只在原文层补充低优先级证据，且不得让它覆盖原查询的首条命中。
        """
        base = engine.answer(query)          # 唯一判定入口
        if base.get("theme") or not base.get("ok") or not terms:
            return base                      # 主题层/拒答：语义扩展一律不介入
        extra = []
        for t in terms:
            for r in engine.search(t, topk=2):
                extra.append(r)
        have = {s["uid"] for s in base.get("sources", [])}
        merged = list(base["sources"])       # 原查询命中排前面，保持首位不被替换
        for r in extra:
            if r["uid"] in have:
                continue
            have.add(r["uid"])
            loc = r.get("cite_loc") or f"djvu第{r['page']}叶"
            merged.append(dict(uid=r["uid"], vol=r["vol"], page=r["page"],
                               cite=f"《资治通鉴·{r['vol']}》 {loc} [{r['uid']}]",
                               text=r.get("excerpt") or r["text"][:200],
                               _extra=True))
        base = dict(base)
        base["sources"] = merged[:4]
        base["_expanded"] = True
        return base

    # ---------- 一致性校验：AI 导读不得编造（原文证据原样附加，不受影响） ----------
    def _verify(self, base, generated, terms, engine=None):
        if not base.get("ok"):
            return generated == base["text"]
        if not generated or len(generated) < 30:
            return False
        # uid 白名单：导读里出现的 [XXX] 必须都在证据里（防编造单元ID）
        allowed_uids = {s["uid"] for s in base.get("sources", [])}
        for tok in re.findall(r"\[([A-Za-z0-9_-]+)\]", generated):
            if tok not in allowed_uids:
                return False
        # 卷次白名单：不得冒出证据里没有的卷
        allowed_vols = set()
        for s in base.get("sources", []):
            allowed_vols.add(s["vol"])
        for t in base.get("themes", []):
            for ev in t.get("events", []):
                allowed_vols.add(ev.get("vol", ""))
        for vol in re.findall(r"卷第[一二三四五六七八九十百〇零]+", generated):
            if vol not in allowed_vols:
                return False
        # 卡 ID 白名单：不得串到未命中的卡
        allowed_ids = {t["id"] for t in base.get("themes", [])}
        for cid in re.findall(r"\bT\d{2}\b", generated):
            if cid not in allowed_ids:
                return False
        # 不得把人工解读说成原文
        for bad in ("通鉴曰", "史载：", "《通鉴》记载："):
            if bad in generated:
                return False
        # 不得输出结构化标记（那些由本地原文块提供）
        for m in ("〔1〕", "▶ 对本局", "◆ 当代印证"):
            if m in generated:
                return False
        # 专名闸（收紧版）：只查"人名候选"——证据原文里完全没有的 2–4 字人名才拦。
        # 国名/单字/泛称不查（战国国名到处都是，查了会误杀）；
        # 只针对模型最爱编的"某某王/某某君/某某侯/某某相"这类带称谓的专名。
        evidence_text = ""
        for s in base.get("sources", []):
            evidence_text += s.get("text", "")
            if engine is not None and s["uid"] in engine.byuid:
                evidence_text += engine.byuid[s["uid"]]["text"]
        for t in base.get("themes", []):
            for ev in t.get("events", []):
                evidence_text += ev.get("name", "") + ev.get("vol", "") + ev.get("handling", "")
        for name in self._extract_proper_names(generated):
            if name not in evidence_text:
                return False
        return True

    @staticmethod
    def _extract_proper_names(text):
        """抽取高危史事专名：形如「X王/X君/X侯/X相」的 2–4 字称谓人名。
        只取称谓前 1–3 个汉字且整体构成完整词，避免"面临以公"这类噪声。"""
        names = set()
        # 2–4 字、以王/君/侯/相结尾，且前面是正常汉字（用词边界降低误切）
        for m in re.findall(r"[\u4e00-\u9fff]{1,3}(?:王|君|侯|相)(?![^\u4e00-\u9fff])", text):
            # 过滤明显不是人名的普通词组
            if any(w in m for w in ("面临", "采纳", "提供", "担心", "主要", "相关")):
                continue
            names.add(m)
        return names

    # ---------- 第三段：基于证据的受约束回复 ----------
    def _build_evidence(self, base, engine=None):
        lines = []
        if base.get("theme"):
            for i, t in enumerate(base.get("themes", []), 1):
                lines.append(f"〔{i}〕{t['id']}·{t['title']}\n情境：{t.get('question','')}")
                for ev in t.get("events", []):
                    tag = "〔已入库〕" if ev.get("ingested") else "〔待补卷〕"
                    lines.append(f"· {ev['name']}（{ev['vol']}）{tag}")
                    lines.append(f"  处置：{ev.get('handling','')}")
                    lines.append(f"  边界：{ev.get('boundary','')}")
                advice = t.get("advice", "")
                lines.append(f"▶ 对本局：{advice[:600]}" + ("…（原文更长，不得续写）" if len(advice) > 600 else ""))
                cp = t.get("contemporary")
                if cp:
                    case = cp.get("case", "")
                    lines.append(f"◆ 当代印证 [非史实]：{case[:500]}" +
                                 ("…（原文更长，不得续写）" if len(case) > 500 else ""))
                    lines.append(f"  （来源：{cp.get('source','')}）")
        else:
            for i, s in enumerate(base.get("sources", []), 1):
                text = s.get("text", "")
                if not text and engine is not None:
                    # engine.answer() 的 sources 只有 uid/vol/page/cite，正文回查本地单元
                    u = engine.byuid.get(s["uid"])
                    if u:
                        text = u["text"]
                text = (text or "")[:300]
                lines.append(f"〔{i}〕{text}\n  溯源：{s['cite']}")
        return "\n".join(lines)

    def _context_hash(self, query, evidence):
        """审计留痕：对『实际送入模型的内容』做 sha256。
        规范化串 = query | model | prompt_version | evidence（证据串或本地文本）。
        """
        norm = f"{query} | {self.model} | {PROMPT_VERSION} | {evidence}"
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()

    def _evidence_for_hash(self, base, query, engine=None):
        """取与实际送入模型一致的证据串（与 rewrite 内联展开逻辑保持一致）。"""
        if base.get("theme") and engine is not None:
            full = {t["id"]: t for t in engine.theme_search(query, 2)}
            base = dict(base)
            base["themes"] = [full.get(t["id"], t) for t in base["themes"]]
        return self._build_evidence(base, engine)

    def rewrite(self, base, query, terms, engine=None):
        if not base.get("ok"):
            return base["text"]              # 拒答：原样输出，绝不润色
        # answer().themes 是精简版（无 events/advice），主题层证据须回查 theme_search 原始卡
        if base.get("theme") and engine is not None:
            full = {t["id"]: t for t in engine.theme_search(query, 2)}
            base = dict(base)
            base["themes"] = [full.get(t["id"], t) for t in base["themes"]]
        evidence = self._build_evidence(base, engine)
        if not evidence:
            return base["text"]
        user = (f"用户问题：{query}\n\n【证据】\n{evidence}\n\n"
                "请按系统要求只重组上述证据，输出通顺中文回答。")
        try:
            gen = self._chat(STEP2_SYSTEM, user, max_tokens=900)
            if self._verify(base, gen, terms, engine):
                # AI 导读在前，本地原始证据原样附后——可溯源内容始终未经模型改写
                return ("【AI 导读】（基于本地检索结果，非原文）\n" + gen +
                        "\n\n" + "——" * 20 + "\n\n【本地检索证据·原文（未经模型改写）】\n" + base["text"])
        except Exception:
            pass
        return base["text"]                  # 失败回退 L0

    # ---------- 拒答引导支线：仅「情境问句但无卡命中」时介入 ----------
    def _verify_refuse(self, base, generated, sug):
        """改写建议白名单校验：引导段只能是「换角度/补情境」文本，不得引入史实内容。

        红线：不得出现卷次、单元ID、库外卡 ID、史事人名，不得把解读说成原文，
        不得输出案例卡结构化标记。任一违反 → 整段丢弃，回退本地三段式拒答。
        """
        if not generated or len(generated.strip()) < 20:
            return False
        if len(generated) > 1200:
            return False
        # 不得引入卷次
        if re.search(r"卷第[一二三四五六七八九十百〇零]+", generated):
            return False
        # 不得引入单元ID
        if re.findall(r"\[[A-Za-z0-9_-]+\]", generated):
            return False
        # 卡 ID 必须在库内清单内
        allowed = set(sug.get("all_ids") or [])
        for cid in re.findall(r"\bT\d{2}\b", generated):
            if cid not in allowed:
                return False
        # 不得出现史事人名
        if self._extract_proper_names(generated):
            return False
        # 不得出现库内史事专名（黑名单来自案例卡 events[].name，如"推恩令""董仲舒"）
        for t in (sug.get("history_terms") or []):
            if t in generated:
                return False
        # 不得把解读说成原文
        for bad in ("通鉴曰", "史载：", "《通鉴》记载："):
            if bad in generated:
                return False
        # 不得输出案例卡结构化标记
        for m in ("〔1〕", "▶ 对本局", "◆ 当代印证", "处置：", "溯源："):
            if m in generated:
                return False
        return True

    def refuse_guide(self, base, query, terms, engine=None):
        """拒答引导：仅在「情境问句但无卡命中」且 LLM 可用时，出 2–3 条改写建议。

        红线（与三段式一致）：
          - 域外/生活/史料问句（suggested_rewrite 缺失或为 None）直接原样返回，
            LLM 完全不介入，保留「无据拒答」红线。
          - LLM 只出改写建议，不得引入卷次/单元ID/人物名/库外卡 ID（_verify_refuse 校验）。
          - 任何失败或校验不过 → 原样返回 base（回退本地三段式拒答）。
        """
        sug = base.get("suggested_rewrite")
        if not sug or not self.enabled:
            return base
        if REFUSE_GUIDE_MARKER in (base.get("text") or ""):
            return base                       # 幂等：已加过引导段
        closest = (f"{sug.get('closest_theme_id')}·{sug.get('closest_title')}"
                   if sug.get("closest_theme_id") else "（无明显最近邻卡）")
        titles = "\n".join("- " + t for t in (sug.get("all_titles") or []))
        user = (f"用户问题：{query}\n\n"
                f"【本地判定】{sug.get('reason', '')}\n"
                f"【最接近的案例卡】{closest}（相似度 {sug.get('closest_score', 0)}）\n\n"
                f"【库内案例卡清单】\n{titles}\n\n"
                "请按系统要求给出 2–3 条改写建议。")
        try:
            gen = self._chat(REFUSE_GUIDE_SYSTEM, user, max_tokens=400)
            if self._verify_refuse(base, gen, sug):
                out = dict(base)
                out["text"] = (base["text"] + "\n\n" + REFUSE_GUIDE_MARKER + "（AI 生成的改写建议，"
                                "不含史实内容）\n" + gen.strip())
                meta = dict(out.get("llm_meta") or {})
                meta["refuse_guide"] = True
                meta["provider_resp_id"] = getattr(self, "_last_resp_id", None)   # 审计留痕
                out["llm_meta"] = meta
                return out
        except Exception:
            pass
        return base

    # ---------- 对外主入口 ----------
    def answer_with_llm(self, engine, query, use_llm=True):
        terms = self.expand_terms(query) if use_llm and self.enabled else []
        base = self.local_retrieve(engine, query, terms)
        llm_active = bool(use_llm and self.enabled)      # LLM 本可介入
        meta = {"llm_used": llm_active,
                "terms": terms,
                "model": self.model if self.enabled else None,
                "fallback": False,
                # ---- 审计留痕（P0-2）----
                "ts": datetime.datetime.now().astimezone().isoformat(),
                "prompt_version": PROMPT_VERSION,
                "context_hash": None,
                "provider_resp_id": None}
        if not llm_active or not base.get("ok"):
            # fallback 语义统一：True = LLM 本可介入（enabled 且 use_llm）但最终产出是
            # 本地文本（未用模型输出）；纯 L0（llm_active=False）时 fallback 不适用，保持 False。
            out = dict(base)
            if llm_active and not base.get("ok"):
                # 拒答引导支线：context_hash 基于本地拒答文本（未交模型润色）
                meta["context_hash"] = self._context_hash(query, base.get("text") or "")
                out["llm_meta"] = meta
                local_text = out.get("text") or ""
                self._last_resp_id = None       # 审计：只记录引导支线本身的响应 id
                out = self.refuse_guide(out, query, terms, engine)
                final_meta = out.get("llm_meta") or meta
                # 引导追加成功（含模型输出）→ fallback=False；未追加/校验不过→本地文本→True
                final_meta["fallback"] = (out.get("text") == local_text)
                final_meta["provider_resp_id"] = getattr(self, "_last_resp_id", None)
                out["llm_meta"] = final_meta
            else:
                meta["fallback"] = False        # 纯 L0：fallback 不适用
                out["llm_meta"] = meta
            return out
        # ok=True 主路径：context_hash 对『实际送入模型的证据串』做哈希（_build_evidence 拼出的原文）
        evidence = self._evidence_for_hash(base, query, engine)
        meta["context_hash"] = self._context_hash(query, evidence)
        text = self.rewrite(base, query, terms, engine)
        meta["fallback"] = (text == base["text"])
        meta["provider_resp_id"] = getattr(self, "_last_resp_id", None)
        out = dict(base)
        out["text"] = text
        out["llm_meta"] = meta
        return out
