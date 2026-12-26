"""LLM 评委：兼容 OpenAI Chat Completions 接口（默认适配本机 Qwen4 / pagoda）。"""

from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional

from .features import (
    DIMENSION_LABELS,
    LLM_WEIGHTS,
    FeatureReport,
    tier_for,
)
from .loader import Novel, count_chars

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MAX_CHARS = 12000
DEFAULT_TIMEOUT = 300.0

SYSTEM_PROMPT = """你是一位资深竖屏漫剧（AI 漫剧 / 动态漫短剧）策划主编，擅长判断小说改编成 1-3 分钟竖屏漫剧后的爆款潜力。
你只评价「适不适合改漫剧、改了能不能抓住观众」，不评价文学史价值。
按以下 8 个维度各打 0-100 的整数分：
- hook 开场钩子：前 3 秒 / 前 300 字能否让人停止划走，是否直接抛出冲突或高概念。
- conflict 冲突与爽点密度：对抗、反转、打脸、危机是否密集且持续升级。
- cliffhanger 章末/集末悬念：每段/每章收尾是否留钩子，让人想看下一集。
- dialogue 对白驱动：对白是否承担主要冲突和人物塑造，是否足够"可听"。
- visual 视觉化与可拍性：是否有具象动作、场景、道具和强画面，少抽象心理与说明文。
- character 角色关系张力：人物是否鲜明，关系与立场冲突是否一眼看懂。
- pacing 短剧节奏：短段落、快推进、少注水，信息密度高。
- adaptation 漫剧改编适配：分集切点是否清晰、场景数量与 AI 动态漫制作难度是否可控。

严格要求：只输出一个 JSON 对象，不要 Markdown 代码块，不要任何额外文字。
JSON 结构：
{"scores":{"hook":0,"conflict":0,"cliffhanger":0,"dialogue":0,"visual":0,"character":0,"pacing":0,"adaptation":0},"highlights":["爆点1","爆点2","爆点3"],"risks":["风险1","风险2"],"suggestions":["改法1","改法2","改法3"]}
highlights / risks 每条不超过 30 字，suggestions 每条不超过 40 字。"""

_SCORE_ALIASES = {
    "hook": "hook",
    "opening_hook": "hook",
    "opening": "hook",
    "conflict": "conflict",
    "conflict_payoff": "conflict",
    "payoff": "conflict",
    "cliffhanger": "cliffhanger",
    "suspense": "cliffhanger",
    "chapter_end": "cliffhanger",
    "dialogue": "dialogue",
    "dialogue_driven": "dialogue",
    "visual": "visual",
    "visualization": "visual",
    "visual_score": "visual",
    "character": "character",
    "characters": "character",
    "character_score": "character",
    "pacing": "pacing",
    "pace": "pacing",
    "rhythm": "pacing",
    "adaptation": "adaptation",
    "adaptation_fit": "adaptation",
    "adaptation_score": "adaptation",
}


class JudgeError(RuntimeError):
    """LLM 评审失败（网络、超时或输出无法解析）。"""


@dataclass
class LLMConfig:
    base_url: str = DEFAULT_BASE_URL
    model: Optional[str] = None
    api_key: Optional[str] = None
    timeout: float = DEFAULT_TIMEOUT
    max_chars: int = DEFAULT_MAX_CHARS
    temperature: float = 0.0
    max_tokens: int = 1200
    enable_thinking: Optional[bool] = False
    retries: int = 1


def default_config() -> LLMConfig:
    base_url = (
        os.environ.get("MANJU_LLM_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or DEFAULT_BASE_URL
    )
    model = os.environ.get("MANJU_LLM_MODEL") or os.environ.get("OPENAI_MODEL")
    api_key = os.environ.get("MANJU_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    return LLMConfig(base_url=base_url, model=model, api_key=api_key)


def build_excerpt(novel: Novel, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """在字数预算内采样：开头 + 均匀抽取的章节首尾节选（单章取前/中/后）。"""
    max_chars = max(1500, int(max_chars))
    text = novel.text
    if count_chars(text) <= max_chars:
        return text.strip()

    chapters = [c for c in novel.chapters if count_chars(c.text) > 0]
    parts: List[str] = []
    used = 0

    def add(block: str) -> bool:
        nonlocal used
        blen = count_chars(block)
        if used + blen > max_chars:
            return False
        parts.append(block)
        used += blen
        return True

    if len(chapters) <= 1:
        total = len(text)
        content_budget = max(1000, max_chars - 160)
        ratio = min(1.0, content_budget / max(1, count_chars(text)))
        head_len = max(1, int(total * 0.45 * ratio))
        mid_len = max(1, int(total * 0.20 * ratio))
        tail_len = max(1, int(total * 0.25 * ratio))
        head = text[:head_len]
        mid_start = max(0, total // 2 - mid_len // 2)
        mid = text[mid_start : mid_start + mid_len]
        tail = text[-tail_len:]
        add("【开头节选】\n" + head)
        add("【中段节选】\n" + mid)
        add("【结尾节选】\n" + tail)
        if not parts:
            return text[:content_budget].strip()
        return "\n\n".join(parts).strip()

    head_budget = min(2400, max_chars // 4)
    add("【开头节选】\n" + text[:head_budget])

    n = len(chapters)
    max_excerpts = max(1, min(n, 10))
    if n <= max_excerpts:
        indices = list(range(n))
    else:
        indices = sorted({int(round(i * (n - 1) / (max_excerpts - 1))) for i in range(max_excerpts)})
    remaining_chars = max_chars - used
    per_excerpt = max(350, remaining_chars // max(1, len(indices)))
    per_head = int(per_excerpt * 0.65)
    per_tail = max(120, per_excerpt - per_head)

    for idx in indices:
        ch = chapters[idx]
        body = ch.text.strip()
        label = ch.title if len(ch.title) <= 30 else ch.title[:30]
        if count_chars(body) <= per_excerpt:
            block = "【%s】\n%s" % (label, body)
        else:
            block = "【%s 节选】\n%s\n……\n%s" % (
                label,
                body[:per_head],
                body[-per_tail:],
            )
        if not add(block):
            break
    return "\n\n".join(parts).strip()


def build_messages(novel: Novel, report: FeatureReport, max_chars: int) -> List[Dict[str, str]]:
    excerpt = build_excerpt(novel, max_chars=max_chars)
    evidence = "\n".join("- " + line for line in report.evidence_lines())
    user = (
        "请评价下面这部小说改编成竖屏 AI 漫剧的爆款潜力。\n"
        "作品名：%s\n\n"
        "【规则初筛数据（仅供参考，可以不同意）】\n%s\n\n"
        "【正文节选】\n%s"
    ) % (novel.title, evidence, excerpt)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def extract_json_object(raw: str) -> Dict[str, object]:
    if not raw or not raw.strip():
        raise JudgeError("模型返回为空")
    text = raw.strip()
    # 去掉代码块围栏（\x60 是反引号，避免源码里直接写围栏）
    text = re.sub(r"^\x60\x60\x60(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\x60\x60\x60$", "", text)
    start = text.find("{")
    if start < 0:
        raise JudgeError("模型输出中没有 JSON 对象: %s" % raw[:120].replace("\n", " "))
    depth = 0
    in_str = False
    escape = False
    end = -1
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        raise JudgeError("模型输出的 JSON 不完整: %s" % raw[:120].replace("\n", " "))
    candidate = text[start : end + 1]
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise JudgeError("模型输出的 JSON 无法解析: %s (%s)" % (exc, candidate[:120]))
    if not isinstance(obj, dict):
        raise JudgeError("模型输出的 JSON 不是对象")
    return obj


def _to_score(value: object) -> float:
    if isinstance(value, bool):
        raise JudgeError("分数字段不能是布尔值")
    try:
        num = float(str(value).strip())
    except (TypeError, ValueError):
        raise JudgeError("分数字段不是数字: %r" % (value,))
    if num != num:  # NaN
        raise JudgeError("分数字段为 NaN")
    return max(0.0, min(100.0, num))


def _string_list(value: object, limit: int = 5, max_len: int = 120) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple)):
        items = [str(v) for v in value if str(v).strip()]
    else:
        return []
    out: List[str] = []
    for item in items[:limit]:
        s = re.sub(r"\s+", " ", item).strip()
        if s:
            out.append(s[:max_len])
    return out


def normalize_llm_payload(payload: Dict[str, object], model: str) -> Dict[str, object]:
    raw_scores = payload.get("scores")
    if not isinstance(raw_scores, dict):
        raw_scores = payload
    mapped: Dict[str, float] = {}
    for key, value in raw_scores.items():
        if not isinstance(key, str):
            continue
        canonical = _SCORE_ALIASES.get(key.strip().lower())
        if canonical and canonical not in mapped:
            mapped[canonical] = _to_score(value)
    missing = [k for k in LLM_WEIGHTS if k not in mapped]
    if missing:
        missing_labels = ["%s(%s)" % (DIMENSION_LABELS.get(k, k), k) for k in missing]
        raise JudgeError("模型缺少评分维度: %s" % ", ".join(missing_labels))

    scores = {k: round(mapped[k], 1) for k in LLM_WEIGHTS}
    total = round(sum(LLM_WEIGHTS[k] * mapped[k] for k in LLM_WEIGHTS), 1)
    grade, label = tier_for(total)

    highlights = _string_list(
        payload.get("highlights")
        or payload.get("hit_reasons")
        or payload.get("reasons"),
        limit=3,
        max_len=100,
    )
    risks = _string_list(payload.get("risks") or payload.get("risk"), limit=3, max_len=100)
    suggestions = _string_list(
        payload.get("suggestions") or payload.get("advice") or payload.get("improvements"),
        limit=3,
        max_len=140,
    )
    return {
        "model": model,
        "scores": scores,
        "total": total,
        "tier": grade,
        "tier_label": label,
        "highlights": highlights,
        "risks": risks,
        "suggestions": suggestions,
    }


def _request_json(
    url: str,
    payload: Optional[Dict[str, object]],
    api_key: Optional[str],
    timeout: float,
    method: str = "POST",
) -> Dict[str, object]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        raise JudgeError("LLM 接口返回 HTTP %s: %s" % (exc.code, detail.strip()))
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
        raise JudgeError("LLM 接口连接失败 (%s): %s" % (url, exc))
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        raise JudgeError("LLM 接口返回非 JSON 内容: %s" % body[:160].replace("\n", " "))
    if not isinstance(obj, dict):
        raise JudgeError("LLM 接口返回格式异常")
    return obj


class LLMJudge:
    def __init__(self, config: LLMConfig):
        self.cfg = config
        self.base_url = config.base_url.rstrip("/")
        self._model = config.model

    def resolve_model(self) -> str:
        if self._model:
            return self._model
        url = self.base_url + "/models"
        try:
            resp = _request_json(
                url,
                None,
                self.cfg.api_key,
                min(self.cfg.timeout, 30.0),
                method="GET",
            )
        except JudgeError as exc:
            raise JudgeError("无法自动发现模型，请用 --llm-model 指定（%s）" % exc)
        data = resp.get("data")
        if isinstance(data, list) and data and isinstance(data[0], dict):
            model_id = data[0].get("id")
            if isinstance(model_id, str) and model_id:
                self._model = model_id
                return model_id
        raise JudgeError("模型列表为空或格式异常，请用 --llm-model 指定")

    def _chat(self, model: str, messages: List[Dict[str, str]]) -> str:
        payload: Dict[str, object] = {
            "model": model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        if self.cfg.enable_thinking is not None:
            payload["enable_thinking"] = bool(self.cfg.enable_thinking)
        resp = _request_json(
            self.base_url + "/chat/completions",
            payload,
            self.cfg.api_key,
            self.cfg.timeout,
            method="POST",
        )
        choices = resp.get("choices")
        if not isinstance(choices, list) or not choices:
            err = resp.get("error")
            raise JudgeError("LLM 接口无 choices 返回: %s" % (str(err)[:200] if err else "空响应"))
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            raise JudgeError("LLM 返回缺少 message")
        content = message.get("content")
        if isinstance(content, list):
            chunks = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
            content = "".join(chunks)
        if not isinstance(content, str) or not content.strip():
            raise JudgeError("LLM 返回内容为空")
        return content

    def judge(self, novel: Novel, report: FeatureReport) -> Dict[str, object]:
        model = self.resolve_model()
        messages = build_messages(novel, report, max_chars=self.cfg.max_chars)
        last_error: Optional[Exception] = None
        attempts = max(1, self.cfg.retries + 1)
        for attempt in range(attempts):
            raw = ""
            try:
                raw = self._chat(model, messages)
                obj = extract_json_object(raw)
                return normalize_llm_payload(obj, model)
            except JudgeError as exc:
                last_error = exc
                if attempt >= attempts - 1:
                    break
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": "上一次输出不符合要求（%s）。请严格只输出一个合法 JSON 对象，不要任何额外文字或代码块。" % str(exc)[:80],
                    },
                ]
                time.sleep(0.2)
        assert last_error is not None
        raise JudgeError(str(last_error))


def hybrid_total(rule_total: float, llm_total: float, llm_weight: float) -> float:
    weight = max(0.0, min(1.0, llm_weight))
    return round(rule_total * (1.0 - weight) + llm_total * weight, 1)


def build_result(
    novel: Novel,
    report: FeatureReport,
    llm_result: Optional[Dict[str, object]] = None,
    llm_weight: float = 0.6,
) -> Dict[str, object]:
    if llm_result is not None:
        final = hybrid_total(float(report.total), float(llm_result["total"]), llm_weight)
        grade, label = tier_for(final)
    else:
        final = float(report.total)
        grade, label = report.tier, report.tier_label
    result: Dict[str, object] = {
        "title": novel.title,
        "path": novel.path,
        "chars": report.chars,
        "chapter_count": report.chapter_count,
        "rule": report.to_dict(),
        "llm": llm_result,
        "llm_weight": llm_weight if llm_result is not None else 0.0,
        "final_score": final,
        "tier": grade,
        "tier_label": label,
    }
    return result
