from __future__ import annotations

import json
import unittest
from pathlib import Path

from novel_manju_scout.features import LLM_WEIGHTS, analyze_novel
from novel_manju_scout.llm_judge import (
    LLMConfig,
    LLMJudge,
    JudgeError,
    build_excerpt,
    build_result,
    extract_json_object,
    hybrid_total,
    normalize_llm_payload,
)
from novel_manju_scout.loader import Novel, load_novel, split_chapters
from tests.mock_server import MockLLMServer

FIXTURES = Path(__file__).parent / "fixtures"


def make_payload(hook=90, conflict=88, cliffhanger=85, dialogue=80, visual=86, character=78, pacing=82, adaptation=84):
    return {
        "scores": {
            "hook": hook,
            "conflict": conflict,
            "cliffhanger": cliffhanger,
            "dialogue": dialogue,
            "visual": visual,
            "character": character,
            "pacing": pacing,
            "adaptation": adaptation,
        },
        "highlights": ["开头裁员冲突直接", "规则倒计时钩子强"],
        "risks": ["怪物设定制作成本高"],
        "suggestions": ["第一集把裁员和倒计时压进前 30 秒"],
    }


def expected_total(scores):
    return round(sum(LLM_WEIGHTS[k] * scores[k] for k in LLM_WEIGHTS), 1)


class JsonExtractionTests(unittest.TestCase):
    def test_plain_json(self) -> None:
        obj = extract_json_object('{"a": 1}')
        self.assertEqual(obj, {"a": 1})

    def test_fenced_json_with_chatter(self) -> None:
        fence = "\x60" * 3
        raw = "好的，结果如下：\n" + fence + "json\n{\"a\": \"x}y\", \"b\": 2}\n" + fence + "\n希望有帮助"
        obj = extract_json_object(raw)
        self.assertEqual(obj, {"a": "x}y", "b": 2})

    def test_chinese_braces_inside_strings_do_not_confuse(self) -> None:
        obj = extract_json_object('前言 {"s":"含}括号{","n":1} 后缀')
        self.assertEqual(obj["n"], 1)

    def test_invalid_raises(self) -> None:
        for raw in ("", "   ", "没有大括号", "{bad json}", '{"unclosed": 1'):
            with self.assertRaises(JudgeError):
                extract_json_object(raw)


class NormalizeTests(unittest.TestCase):
    def test_valid_payload(self) -> None:
        payload = make_payload()
        result = normalize_llm_payload(payload, "mock-model")
        self.assertEqual(result["total"], expected_total(payload["scores"]))
        self.assertEqual(result["tier"], "S")
        self.assertEqual(result["model"], "mock-model")
        self.assertEqual(len(result["highlights"]), 2)
        self.assertEqual(result["risks"], ["怪物设定制作成本高"])

    def test_aliases_strings_and_clamping(self) -> None:
        payload = {
            "opening_hook": "120",
            "payoff": 88.0,
            "suspense": -5,
            "dialogue_driven": 80,
            "visualization": "86",
            "characters": 78,
            "rhythm": 82,
            "adaptation_fit": 84,
        }
        result = normalize_llm_payload(payload, "m")
        self.assertEqual(result["scores"]["hook"], 100.0)
        self.assertEqual(result["scores"]["cliffhanger"], 0.0)
        self.assertEqual(result["scores"]["visual"], 86.0)

    def test_top_level_scores_accepted(self) -> None:
        payload = make_payload()
        flat = dict(payload["scores"])
        flat["highlights"] = payload["highlights"]
        result = normalize_llm_payload(flat, "m")
        self.assertEqual(result["total"], expected_total(payload["scores"]))

    def test_missing_dimension_raises(self) -> None:
        with self.assertRaises(JudgeError):
            normalize_llm_payload({"scores": {"hook": 80, "conflict": 70}}, "m")

    def test_bool_score_rejected(self) -> None:
        payload = make_payload()
        payload["scores"]["hook"] = True
        with self.assertRaises(JudgeError):
            normalize_llm_payload(payload, "m")


class ExcerptTests(unittest.TestCase):
    def test_short_text_is_complete(self) -> None:
        novel = load_novel(FIXTURES / "hit_drama.md")
        self.assertEqual(build_excerpt(novel, 12000), novel.text.strip())

    def test_single_chapter_respects_budget(self) -> None:
        text = "沈刻冲进走廊，手机屏幕亮起，鲜血滴落。" * 1000
        novel = Novel(title="长单章", path="x.txt", text=text, chapters=split_chapters(text))
        excerpt = build_excerpt(novel, 2000)
        self.assertGreater(len(excerpt), 500)
        self.assertLessEqual(len(excerpt), 2200)
        self.assertIn("【开头节选】", excerpt)
        self.assertIn("【结尾节选】", excerpt)

    def test_multi_chapter_respects_budget_and_samples_ends(self) -> None:
        text = "\n".join(
            "第%d章 标题\n" % i + "沈刻冲进走廊。" * 200 + "\n他推开门，却看见了她？"
            for i in range(1, 31)
        )
        novel = Novel(title="多章", path="x.txt", text=text, chapters=split_chapters(text))
        excerpt = build_excerpt(novel, 3000)
        self.assertLessEqual(len(excerpt), 3600)
        self.assertIn("【开头节选】", excerpt)
        self.assertIn("节选", excerpt)


class JudgeWithMockServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.novel = load_novel(FIXTURES / "hit_drama.md")
        cls.report = analyze_novel(cls.novel)

    def test_success_and_request_fields(self) -> None:
        payload = make_payload()
        with MockLLMServer([json.dumps(payload, ensure_ascii=False)]) as srv:
            cfg = LLMConfig(base_url=srv.base_url, api_key="secret-key", enable_thinking=False)
            judge = LLMJudge(cfg)
            result = judge.judge(self.novel, self.report)
            self.assertEqual(result["total"], expected_total(payload["scores"]))
            self.assertEqual(result["model"], "mock-model")
            self.assertEqual(srv.call_count_now, 1)
            req = srv.requests[0]
            self.assertEqual(req["path"], "/v1/chat/completions")
            self.assertEqual(req["auth"], "Bearer secret-key")
            body = req["body"]
            self.assertEqual(body["model"], "mock-model")
            self.assertIs(body["enable_thinking"], False)
            self.assertEqual(body["temperature"], 0.0)
            self.assertEqual(body["messages"][0]["role"], "system")
            self.assertIn("正文节选", body["messages"][1]["content"])

    def test_retries_after_invalid_output(self) -> None:
        good = json.dumps(make_payload(), ensure_ascii=False)
        with MockLLMServer(["不是 JSON", good]) as srv:
            cfg = LLMConfig(base_url=srv.base_url, model="m", retries=1)
            result = LLMJudge(cfg).judge(self.novel, self.report)
            self.assertEqual(result["total"], expected_total(make_payload()["scores"]))
            self.assertEqual(srv.call_count_now, 2)
            second_messages = srv.requests[1]["body"]["messages"]
            self.assertEqual(len(second_messages), 4)
            self.assertEqual(second_messages[2]["role"], "assistant")
            self.assertIn("请严格只输出", second_messages[3]["content"])

    def test_all_invalid_raises_judge_error(self) -> None:
        with MockLLMServer(["bad", "still bad"]) as srv:
            cfg = LLMConfig(base_url=srv.base_url, model="m", retries=1)
            with self.assertRaises(JudgeError):
                LLMJudge(cfg).judge(self.novel, self.report)
            self.assertEqual(srv.call_count_now, 2)

    def test_http_error_raises_judge_error(self) -> None:
        with MockLLMServer(["{}"], http_status=500) as srv:
            cfg = LLMConfig(base_url=srv.base_url, model="m", retries=0)
            with self.assertRaises(JudgeError):
                LLMJudge(cfg).judge(self.novel, self.report)

    def test_auto_model_discovery_and_thinking_default_omitted(self) -> None:
        good = json.dumps(make_payload(), ensure_ascii=False)
        with MockLLMServer([good], model_id="found-model") as srv:
            cfg = LLMConfig(base_url=srv.base_url, enable_thinking=None)
            result = LLMJudge(cfg).judge(self.novel, self.report)
            self.assertEqual(result["model"], "found-model")
            self.assertNotIn("enable_thinking", srv.requests[0]["body"])

    def test_reasoning_content_is_ignored(self) -> None:
        good = json.dumps(make_payload(), ensure_ascii=False)
        with MockLLMServer([good], reasoning="这里是思考内容，不是 JSON") as srv:
            cfg = LLMConfig(base_url=srv.base_url, model="m")
            result = LLMJudge(cfg).judge(self.novel, self.report)
            self.assertEqual(result["tier"], "S")


class HybridTests(unittest.TestCase):
    def test_hybrid_total_and_result(self) -> None:
        self.assertEqual(hybrid_total(90.0, 80.0, 0.6), 84.0)
        self.assertEqual(hybrid_total(90.0, 80.0, 0.0), 90.0)
        self.assertEqual(hybrid_total(90.0, 80.0, 1.5), 80.0)

        novel = load_novel(FIXTURES / "slow_essay.txt")
        report = analyze_novel(novel)
        llm = normalize_llm_payload(make_payload(), "m")
        result = build_result(novel, report, llm, llm_weight=0.6)
        self.assertEqual(result["final_score"], hybrid_total(report.total, llm["total"], 0.6))
        self.assertEqual(result["llm_weight"], 0.6)
        self.assertIsNotNone(result["llm"])
        rule_only = build_result(novel, report)
        self.assertEqual(rule_only["final_score"], report.total)
        self.assertIsNone(rule_only["llm"])


if __name__ == "__main__":
    unittest.main()
