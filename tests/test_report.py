from __future__ import annotations

import unittest

from novel_manju_scout.report import render_leaderboard_html, render_leaderboard_md


def _result() -> dict:
    return {
        "title": "测试书",
        "tier": "A",
        "tier_label": "强改编潜力",
        "final_score": 78.2,
        "chars": 1000,
        "chapter_count": 4,
        "rule": {
            "total": 75.0,
            "scores": {
                "hook": 80.0,
                "conflict": 70.0,
                "cliffhanger": 75.0,
                "dialogue": 90.0,
                "visual": 50.0,
                "character": 80.0,
                "pacing": 90.0,
            },
            "penalty": 0.9,
            "risk": {
                "repetition": 10.0,
                "water": 8.0,
                "long_narration": 0.0,
                "long_paragraph": 0.0,
                "long_sentence": 5.0,
            },
        },
        "llm": None,
        "followup": {
            "scope": "第 5–34 章（30 章）",
            "verdict": "不水，节奏在线",
            "slop": "无重复段落，水词低",
            "cliffhanger": "主线已收，新钩子正常",
            "priority": 1,
            "priority_note": "第 1 顺位",
        },
    }


class FollowupRenderTests(unittest.TestCase):
    def test_markdown_includes_followup_section(self) -> None:
        md = render_leaderboard_md([_result()], title="测试榜")
        self.assertIn("## 后续章节复核", md)
        self.assertIn("立项第 1 顺位 · 测试书", md)
        self.assertIn("- 注水判断：无重复段落，水词低", md)
        self.assertIn("- 悬念回收：主线已收，新钩子正常", md)

    def test_html_includes_followup_section_and_badge(self) -> None:
        html = render_leaderboard_html([_result()], title="测试榜")
        self.assertIn("id='followup'", html)
        self.assertIn("后续章节复核短评", html)
        self.assertIn("#1 · 测试书", html)
        self.assertIn("<h4>注水判断</h4>", html)
        self.assertIn("<h4>悬念回收</h4>", html)
        self.assertIn("第 5–34 章（30 章）", html)
        self.assertIn("后续已复核", html)

    def test_without_followup_no_section(self) -> None:
        result = _result()
        result.pop("followup")
        html = render_leaderboard_html([result], title="测试榜")
        self.assertNotIn("id='followup'", html)
        md = render_leaderboard_md([result], title="测试榜")
        self.assertNotIn("## 后续章节复核", md)


if __name__ == "__main__":
    unittest.main()
