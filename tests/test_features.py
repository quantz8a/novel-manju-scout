from __future__ import annotations

import unittest
from pathlib import Path

from novel_manju_scout.features import (
    LLM_WEIGHTS,
    RULE_WEIGHTS,
    analyze_novel,
    analysis_segments,
    clamp,
    saturate,
    tier_for,
)
from novel_manju_scout.loader import Novel, load_novel, split_chapters

FIXTURES = Path(__file__).parent / "fixtures"


class FixtureScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hit = analyze_novel(load_novel(FIXTURES / "hit_drama.md"))
        cls.slow = analyze_novel(load_novel(FIXTURES / "slow_essay.txt"))

    def test_weights_sum_to_one(self) -> None:
        self.assertAlmostEqual(sum(RULE_WEIGHTS.values()), 1.0, places=6)
        self.assertAlmostEqual(sum(LLM_WEIGHTS.values()), 1.0, places=6)

    def test_hit_drama_scores_much_higher(self) -> None:
        self.assertGreater(self.hit.total, self.slow.total + 40)
        self.assertGreater(self.hit.scores["hook"], self.slow.scores["hook"])
        self.assertGreater(self.hit.scores["conflict"], self.slow.scores["conflict"])
        self.assertGreater(self.hit.scores["visual"], self.slow.scores["visual"])
        self.assertGreater(self.hit.scores["dialogue"], self.slow.scores["dialogue"])

    def test_tiers(self) -> None:
        self.assertEqual(self.hit.tier, "S")
        self.assertEqual(self.slow.tier, "D")

    def test_all_scores_within_range(self) -> None:
        for report in (self.hit, self.slow):
            for key in RULE_WEIGHTS:
                self.assertIn(key, report.scores)
                self.assertGreaterEqual(report.scores[key], 0.0)
                self.assertLessEqual(report.scores[key], 100.0)
            self.assertGreaterEqual(report.total, 0.0)
            self.assertLessEqual(report.total, 100.0)

    def test_deterministic(self) -> None:
        again = analyze_novel(load_novel(FIXTURES / "hit_drama.md"))
        self.assertEqual(again.to_dict()["scores"], self.hit.to_dict()["scores"])
        self.assertEqual(again.total, self.hit.total)

    def test_detects_characters(self) -> None:
        for name in ("沈刻", "陈锋", "林晚"):
            self.assertIn(name, self.hit.names)

    def test_chapter_count_matches_headings(self) -> None:
        self.assertEqual(self.hit.chapter_count, 3)
        self.assertEqual(self.slow.chapter_count, 1)

    def test_to_dict_is_json_friendly(self) -> None:
        import json

        payload = json.dumps(self.hit.to_dict(), ensure_ascii=False)
        self.assertIn("opening_hook", payload)
        self.assertIn("hook", payload)

    def test_evidence_lines(self) -> None:
        lines = self.hit.evidence_lines()
        self.assertTrue(any("开场钩子" in line for line in lines))
        self.assertTrue(any("规则总分" in line for line in lines))


class HelperTests(unittest.TestCase):
    def test_tier_boundaries(self) -> None:
        self.assertEqual(tier_for(82.0)[0], "S")
        self.assertEqual(tier_for(81.9)[0], "A")
        self.assertEqual(tier_for(72.0)[0], "A")
        self.assertEqual(tier_for(60.0)[0], "B")
        self.assertEqual(tier_for(48.0)[0], "C")
        self.assertEqual(tier_for(47.9)[0], "D")

    def test_clamp_and_saturate(self) -> None:
        self.assertEqual(clamp(-5), 0.0)
        self.assertEqual(clamp(150), 100.0)
        self.assertEqual(saturate(0, 5), 0.0)
        self.assertAlmostEqual(saturate(5, 5), 100 * (1 - 2.718281828 ** -1), places=3)
        self.assertLess(saturate(1, 5), saturate(5, 5))
        self.assertLessEqual(saturate(1000, 5), 100.0)

    def test_synthetic_segments_for_long_unchaptered_text(self) -> None:
        text = "\n".join("第%d段，沈刻冲进走廊，手机屏幕亮起，鲜血滴在地板上。" % i for i in range(400))
        novel = Novel(title="长文", path="x.txt", text=text, chapters=split_chapters(text))
        segments, synthetic = analysis_segments(novel, target_chars=3000)
        self.assertTrue(synthetic)
        self.assertGreater(len(segments), 1)

    def test_repetitive_watery_text_gets_penalty(self) -> None:
        sentence = "他缓缓抬起头，仿佛一切似乎都没有改变，一丝淡淡的微笑浮现在嘴角。"
        text = "\n".join([sentence] * 30)
        report = analyze_novel(Novel(title="注水", path="x.txt", text=text, chapters=split_chapters(text)))
        self.assertGreater(report.risk_score, 40)
        self.assertGreater(report.penalty, 4)


if __name__ == "__main__":
    unittest.main()
