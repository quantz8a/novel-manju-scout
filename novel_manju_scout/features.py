"""可解释的确定性规则特征：给小说的“漫剧改编爆款潜力”打底分。"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from . import lexicon as lex
from .loader import Novel, count_chars

# 确定性规则分维度权重（合计 1.0）
RULE_WEIGHTS: Dict[str, float] = {
    "hook": 0.20,
    "conflict": 0.18,
    "cliffhanger": 0.15,
    "dialogue": 0.12,
    "visual": 0.15,
    "character": 0.10,
    "pacing": 0.10,
}

# LLM 评委维度权重（合计 1.0）
LLM_WEIGHTS: Dict[str, float] = {
    "hook": 0.18,
    "conflict": 0.18,
    "cliffhanger": 0.14,
    "dialogue": 0.10,
    "visual": 0.15,
    "character": 0.10,
    "pacing": 0.08,
    "adaptation": 0.07,
}

DIMENSION_LABELS: Dict[str, str] = {
    "hook": "开场钩子",
    "conflict": "冲突/爽点",
    "cliffhanger": "章末悬念",
    "dialogue": "对白驱动",
    "visual": "视觉化/可拍性",
    "character": "角色关系张力",
    "pacing": "短剧节奏",
    "adaptation": "漫剧改编适配",
}

# 档位阈值（从高到低）
TIERS: Sequence[Tuple[float, str, str]] = (
    (82.0, "S", "爆款相突出"),
    (72.0, "A", "强改编潜力"),
    (60.0, "B", "可做需改"),
    (48.0, "C", "改编难度大"),
    (0.0, "D", "不建议优先"),
)

QUOTE_RE = re.compile(r"[“「『]([^”」』\n]{1,600})[”」』]|\"([^\"\n]{1,600})\"")
SENTENCE_SPLIT_RE = re.compile(r"[。！？!?…]+|\n+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_SPEECH_ALT = "|".join(re.escape(v) for v in sorted(lex.SPEECH_VERBS, key=len, reverse=True))
_COMPOUND_SPEECH = (
    r"(?:吼道|喊道|说道|问道|笑道|答道|喝道|骂道|叫道|低声道|沉声道|冷声道|"
    r"轻声道|开口道|开口说|回答说|回答道|嘀咕道|叹了口气|冷哼道|淡淡道)"
)
NAME_PATTERNS = [
    re.compile(r"([\u4e00-\u9fff]{2,3})(?:" + _SPEECH_ALT + r")[，,：:]?\s*[“「『\"]"),
    re.compile(r"[”」』\"]\s*([\u4e00-\u9fff]{2,3})(?:" + _SPEECH_ALT + r")"),
    re.compile(r"([\u4e00-\u9fff]{2,3})" + _COMPOUND_SPEECH),
    re.compile(r"([\u4e00-\u9fff]{2,3})的声音"),
]


def clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def saturate(density: float, scale: float) -> float:
    """把每千字命中数压到 0-100：等于 scale 时约 63 分，2 倍约 86 分。"""
    if density <= 0:
        return 0.0
    return 100.0 * (1.0 - math.exp(-density / max(scale, 1e-9)))


def tier_for(score: float) -> Tuple[str, str]:
    for threshold, grade, label in TIERS:
        if score >= threshold:
            return grade, label
    return "D", "不建议优先"


def count_hits(text: str, words: Sequence[str]) -> int:
    return sum(text.count(w) for w in words if w)


def per_thousand(hits: float, chars: int) -> float:
    if chars <= 0:
        return 0.0
    return hits * 1000.0 / chars


def extract_quotes(text: str) -> List[str]:
    quotes: List[str] = []
    for m in QUOTE_RE.finditer(text):
        q = m.group(1) or m.group(2) or ""
        if q.strip():
            quotes.append(q)
    return quotes


def _is_valid_name(candidate: str) -> bool:
    if not candidate or len(candidate) < 2:
        return False
    if candidate in lex.NAME_STOPWORDS:
        return False
    if any(ch in lex.NAME_BAD_CHARS for ch in candidate):
        return False
    if candidate.endswith(("说", "道", "问", "答", "喊", "叫", "笑", "吼", "骂", "声", "着", "了", "的")):
        return False
    if candidate.startswith(("说", "道", "问", "答", "喊", "叫")):
        return False
    return True


def detect_names(text: str) -> List[str]:
    counts: Counter = Counter()
    for idx, pattern in enumerate(NAME_PATTERNS):
        for m in pattern.finditer(text):
            cand = m.group(1)
            if _is_valid_name(cand):
                counts[cand] += 1
    # 再按全文出现频次确认，过滤只出现一次的误捕
    ranked: List[Tuple[str, int]] = []
    for name, pattern_hits in counts.items():
        total = text.count(name)
        if total >= 2 and pattern_hits >= 1:
            ranked.append((name, total))
    ranked.sort(key=lambda kv: (-kv[1], kv[0]))
    return [name for name, _ in ranked[:12]]


def analysis_segments(novel: Novel, target_chars: int = 3000) -> Tuple[List[str], bool]:
    """返回用于章末悬念/节奏分析的段落集合；无分章长文按约 3000 字切伪章节。"""
    chapters = [c.text for c in novel.chapters if count_chars(c.text) > 0]
    if len(chapters) >= 2:
        return chapters, False
    text = novel.text
    if count_chars(text) <= 5000:
        return [text], False
    paragraphs = [p for p in re.split(r"\n+", text) if p.strip()]
    segments: List[str] = []
    buf: List[str] = []
    size = 0
    for p in paragraphs:
        plen = count_chars(p)
        if buf and size + plen > target_chars:
            segments.append("\n".join(buf))
            buf = []
            size = 0
        buf.append(p)
        size += plen
    if buf:
        segments.append("\n".join(buf))
    return segments or [text], True


def _split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n+", text) if p.strip()]


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s and s.strip()]


def _sentence_shortness_score(avg_len: float) -> float:
    if avg_len <= 18:
        return 100.0
    if avg_len <= 40:
        return clamp(100.0 - (avg_len - 18.0) * 2.5)
    return clamp(45.0 - (avg_len - 40.0) * 1.5, 10.0, 100.0)


def _hook_score(text: str) -> Tuple[float, Dict[str, float]]:
    opening = text[: min(1500, max(250, int(len(text) * 0.10)))]
    early = text[:300]
    hits_early = count_hits(early, lex.CONFLICT_WORDS + lex.PAYOFF_WORDS + lex.HOOK_WORDS)
    a = min(100.0, hits_early * 18.0)
    has_quote_early = bool(QUOTE_RE.search(early))
    has_quote_open = bool(QUOTE_RE.search(opening))
    b = 100.0 if has_quote_early else (55.0 if has_quote_open else 15.0)
    sentences = _split_sentences(opening)
    avg_len = (sum(count_chars(s) for s in sentences) / len(sentences)) if sentences else 999.0
    c = _sentence_shortness_score(avg_len)
    d = min(100.0, count_hits(opening, lex.HOOK_WORDS + lex.PAYOFF_WORDS) * 25.0)
    score = 0.35 * a + 0.20 * b + 0.20 * c + 0.25 * d
    return clamp(score), {
        "opening_conflict_hits": float(hits_early),
        "opening_avg_sentence_len": round(avg_len, 2) if avg_len < 900 else 0.0,
        "opening_hook_hits": float(count_hits(opening, lex.HOOK_WORDS)),
    }


def _conflict_score(text: str, chars: int) -> float:
    conflict_density = per_thousand(count_hits(text, lex.CONFLICT_WORDS), chars)
    payoff_density = per_thousand(count_hits(text, lex.PAYOFF_WORDS), chars)
    return clamp(0.6 * saturate(conflict_density, 6.0) + 0.4 * saturate(payoff_density, 3.0))


def _cliffhanger_score(segments: Sequence[str]) -> float:
    if not segments:
        return 0.0
    scores: List[float] = []
    for seg in segments:
        body = seg.rstrip()
        if not body:
            continue
        last = body[-40:]
        tail = body[-160:]
        value = 0.15
        if re.search(r"[？?…]\s*$", last) or last.endswith("——") or last.endswith("—"):
            value = 1.0
        elif "？" in tail or "?" in tail or "……" in tail:
            value = 0.85
        elif any(w in tail for w in lex.CLIFFHANGER_STRONG):
            value = 0.75
        elif last.endswith(("！", "!")):
            value = 0.55
        elif QUOTE_RE.search(last):
            value = 0.5
        if body[-1] not in "。！？!?…”」』\"”":
            value = max(value, 0.8)
        scores.append(value)
    if not scores:
        return 0.0
    return clamp(100.0 * sum(scores) / len(scores))


def _dialogue_score(text: str, paragraphs: Sequence[str], chars: int) -> Tuple[float, float]:
    quotes = extract_quotes(text)
    quote_chars = sum(count_chars(q) for q in quotes)
    ratio = quote_chars / chars if chars else 0.0
    dialogue_lines = 0
    for p in paragraphs:
        s = p.strip()
        if s.startswith(("“", "「", "『", "\"")) or re.match(r"^[^，。！？\s]{1,12}[：:]", s):
            dialogue_lines += 1
    line_ratio = dialogue_lines / len(paragraphs) if paragraphs else 0.0
    effective = max(ratio, line_ratio * 0.6)
    if effective < 0.18:
        score = 100.0 * (effective / 0.18) ** 0.85 if effective > 0 else 0.0
    elif effective <= 0.60:
        score = 100.0
    else:
        score = max(30.0, 100.0 - (effective - 0.60) / 0.40 * 70.0)
    return clamp(score), ratio


def _visual_score(text: str, chars: int, avg_sentence_len: float) -> float:
    vn = per_thousand(count_hits(text, lex.VISUAL_NOUNS), chars)
    av = per_thousand(count_hits(text, lex.ACTION_VERBS), chars)
    ab = per_thousand(count_hits(text, lex.ABSTRACT_WORDS), chars)
    density = 0.6 * saturate(vn, 12.0) + 0.4 * saturate(av, 8.0)
    sent = _sentence_shortness_score(avg_sentence_len)
    abstract_penalty = min(25.0, ab * 3.0)
    return clamp(0.75 * density + 0.25 * sent - abstract_penalty)


def _character_score(text: str, names: Sequence[str]) -> Tuple[float, List[str], float]:
    rels = [w for w in lex.RELATIONSHIP_WORDS if w in text]
    n = len(names)
    if n <= 0:
        names_score = 10.0
    elif n == 1:
        names_score = 35.0
    elif n == 2:
        names_score = 62.0
    elif n == 3:
        names_score = 82.0
    elif n == 4:
        names_score = 92.0
    else:
        names_score = 100.0
    rel_score = min(100.0, len(rels) * 18.0)

    quotes = list(QUOTE_RE.finditer(text))
    if quotes:
        attributed = 0
        for m in quotes:
            before = text[max(0, m.start() - 12) : m.start()]
            after = text[m.end() : m.end() + 8]
            if any((nm in before) or (nm in after) for nm in names):
                attributed += 1
        attr_ratio = attributed / len(quotes)
    else:
        attr_ratio = 0.0
    attr_score = 100.0 * min(1.0, attr_ratio / 0.35)
    score = 0.5 * names_score + 0.25 * rel_score + 0.25 * attr_score
    return clamp(score), rels[:10], attr_ratio


def _pacing_score(
    paragraphs: Sequence[str],
    sentences: Sequence[str],
    segments: Sequence[str],
    synthetic_segments: bool,
) -> Tuple[float, Dict[str, float]]:
    para_lens = [count_chars(p) for p in paragraphs] or [0]
    avg_para = sum(para_lens) / len(para_lens)
    if avg_para <= 70:
        para_score = 100.0
    elif avg_para <= 200:
        para_score = 100.0 - (avg_para - 70.0) * 0.45
    else:
        para_score = max(15.0, 41.5 - (avg_para - 200.0) * 0.08)
    short_ratio = sum(1 for n in para_lens if n <= 50) / len(para_lens)
    short_score = 100.0 if short_ratio >= 0.6 else 40.0 + short_ratio / 0.6 * 60.0

    sent_lens = [count_chars(s) for s in sentences] or [0]
    avg_sent = sum(sent_lens) / len(sent_lens)
    sent_score = _sentence_shortness_score(avg_sent)

    seg_lens = [count_chars(s) for s in segments] or [0]
    mean_seg = sum(seg_lens) / len(seg_lens)
    if synthetic_segments:
        chapter_score = 75.0
    elif mean_seg < 1200:
        chapter_score = 60.0 + mean_seg / 1200.0 * 40.0
    elif mean_seg <= 5000:
        chapter_score = 100.0
    else:
        chapter_score = max(35.0, 100.0 - (mean_seg - 5000.0) / 15000.0 * 50.0)

    score = 0.35 * para_score + 0.25 * short_score + 0.20 * sent_score + 0.20 * chapter_score
    return clamp(score), {
        "avg_paragraph_len": round(avg_para, 1),
        "short_paragraph_ratio": round(short_ratio, 3),
        "mean_segment_len": round(mean_seg, 1),
    }


def _risk_profile(
    text: str, chars: int, paragraphs: Sequence[str], sentences: Sequence[str]
) -> Tuple[Dict[str, float], float, float]:
    # 1) 4-gram 重复率（只取前 20 万汉字，控制耗时）
    cjk = "".join(CJK_RE.findall(text))[:200000]
    if len(cjk) >= 8:
        grams = Counter(cjk[i : i + 4] for i in range(len(cjk) - 3))
        total_grams = len(cjk) - 3
        repeated = sum(c - 1 for c in grams.values() if c >= 4)
        repeat_ratio = repeated / total_grams
    else:
        repeat_ratio = 0.0
    repetition_score = min(100.0, repeat_ratio * 2000.0)

    # 2) 水词密度
    water_density = per_thousand(count_hits(text, lex.WATER_PHRASES), chars)
    water_score = min(100.0, water_density * 10.0)

    # 3) 超长无对白叙述段占比
    long_narr_chars = sum(
        count_chars(p) for p in paragraphs if count_chars(p) > 500 and not QUOTE_RE.search(p)
    )
    long_narr_ratio = long_narr_chars / chars if chars else 0.0
    long_narr_score = min(100.0, long_narr_ratio * 250.0)

    # 4) 长段占比
    long_para_ratio = (
        sum(count_chars(p) for p in paragraphs if count_chars(p) > 350) / chars if chars else 0.0
    )
    long_para_score = min(100.0, long_para_ratio * 300.0)

    # 5) 超长句占比
    sent_total = sum(count_chars(s) for s in sentences) or 1
    long_sent_ratio = sum(count_chars(s) for s in sentences if count_chars(s) > 60) / sent_total
    long_sent_score = min(100.0, long_sent_ratio * 500.0)

    risk = (
        0.25 * repetition_score
        + 0.25 * water_score
        + 0.20 * long_narr_score
        + 0.15 * long_para_score
        + 0.15 * long_sent_score
    )
    risk = clamp(risk)
    penalty = 10.0 * risk / 100.0
    detail = {
        "repetition": round(repetition_score, 2),
        "water": round(water_score, 2),
        "long_narration": round(long_narr_score, 2),
        "long_paragraph": round(long_para_score, 2),
        "long_sentence": round(long_sent_score, 2),
        "repeat_ratio": round(repeat_ratio, 4),
        "water_density_per_1k": round(water_density, 2),
    }
    return detail, risk, penalty


@dataclass
class FeatureReport:
    title: str
    path: str
    chars: int
    chapter_count: int
    segment_count: int
    synthetic_segments: bool
    avg_sentence_len: float
    avg_paragraph_len: float
    dialogue_ratio: float
    names: List[str] = field(default_factory=list)
    relationships: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    risk: Dict[str, float] = field(default_factory=dict)
    risk_score: float = 0.0
    penalty: float = 0.0
    scores: Dict[str, float] = field(default_factory=dict)
    total: float = 0.0
    tier: str = "D"
    tier_label: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "title": self.title,
            "path": self.path,
            "chars": self.chars,
            "chapter_count": self.chapter_count,
            "segment_count": self.segment_count,
            "synthetic_segments": self.synthetic_segments,
            "avg_sentence_len": round(self.avg_sentence_len, 2),
            "avg_paragraph_len": round(self.avg_paragraph_len, 2),
            "dialogue_ratio": round(self.dialogue_ratio, 3),
            "names": self.names,
            "relationships": self.relationships,
            "metrics": self.metrics,
            "risk": self.risk,
            "risk_score": round(self.risk_score, 2),
            "penalty": round(self.penalty, 2),
            "scores": {k: round(v, 1) for k, v in self.scores.items()},
            "total": round(self.total, 1),
            "tier": self.tier,
            "tier_label": self.tier_label,
        }

    def evidence_lines(self) -> List[str]:
        lines = [
            "字数: %d" % self.chars,
            "分章数: %d" % self.chapter_count,
            "平均句长: %.1f 字" % self.avg_sentence_len,
            "平均段长: %.1f 字" % self.avg_paragraph_len,
            "对白占比: %.1f%%" % (self.dialogue_ratio * 100.0),
            "检出角色名: %s" % ("、".join(self.names) if self.names else "无"),
            "关系词: %s" % ("、".join(self.relationships) if self.relationships else "无"),
        ]
        for key, weight in RULE_WEIGHTS.items():
            lines.append("%s: %.1f" % (DIMENSION_LABELS[key], self.scores.get(key, 0.0)))
        lines.append("注水/风险扣分: -%.1f" % self.penalty)
        lines.append("规则总分: %.1f（%s %s）" % (self.total, self.tier, self.tier_label))
        return lines


def analyze_novel(novel: Novel) -> FeatureReport:
    text = novel.text
    chars = count_chars(text)
    if chars <= 0:
        raise ValueError("空文本: %s" % novel.path)
    paragraphs = _split_paragraphs(text)
    sentences = _split_sentences(text)
    segments, synthetic = analysis_segments(novel)

    avg_sentence_len = (
        sum(count_chars(s) for s in sentences) / len(sentences) if sentences else 0.0
    )
    avg_paragraph_len = (
        sum(count_chars(p) for p in paragraphs) / len(paragraphs) if paragraphs else 0.0
    )

    hook, hook_meta = _hook_score(text)
    conflict = _conflict_score(text, chars)
    cliffhanger = _cliffhanger_score(segments)
    dialogue, dialogue_ratio = _dialogue_score(text, paragraphs, chars)
    visual = _visual_score(text, chars, avg_sentence_len)
    names = detect_names(text)
    character, rels, attr_ratio = _character_score(text, names)
    pacing, pacing_meta = _pacing_score(paragraphs, sentences, segments, synthetic)
    risk_detail, risk_score, penalty = _risk_profile(text, chars, paragraphs, sentences)

    scores = {
        "hook": round(hook, 2),
        "conflict": round(conflict, 2),
        "cliffhanger": round(cliffhanger, 2),
        "dialogue": round(dialogue, 2),
        "visual": round(visual, 2),
        "character": round(character, 2),
        "pacing": round(pacing, 2),
    }
    weighted = sum(RULE_WEIGHTS[k] * scores[k] for k in RULE_WEIGHTS)
    total = round(clamp(weighted - penalty), 1)
    grade, label = tier_for(total)

    metrics: Dict[str, float] = {}
    metrics.update(hook_meta)
    metrics.update(pacing_meta)
    metrics["attribution_ratio"] = round(attr_ratio, 3)
    metrics["quote_count"] = float(len(extract_quotes(text)))
    metrics["conflict_density_per_1k"] = round(
        per_thousand(count_hits(text, lex.CONFLICT_WORDS), chars), 2
    )
    metrics["payoff_density_per_1k"] = round(
        per_thousand(count_hits(text, lex.PAYOFF_WORDS), chars), 2
    )
    metrics["visual_density_per_1k"] = round(
        per_thousand(count_hits(text, lex.VISUAL_NOUNS), chars), 2
    )
    metrics["action_density_per_1k"] = round(
        per_thousand(count_hits(text, lex.ACTION_VERBS), chars), 2
    )

    return FeatureReport(
        title=novel.title,
        path=novel.path,
        chars=chars,
        chapter_count=len(novel.chapters),
        segment_count=len(segments),
        synthetic_segments=synthetic,
        avg_sentence_len=avg_sentence_len,
        avg_paragraph_len=avg_paragraph_len,
        dialogue_ratio=dialogue_ratio,
        names=names,
        relationships=rels,
        metrics=metrics,
        risk=risk_detail,
        risk_score=risk_score,
        penalty=penalty,
        scores=scores,
        total=total,
        tier=grade,
        tier_label=label,
    )
