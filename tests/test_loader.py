from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from novel_manju_scout.loader import (
    clean_markdown,
    count_chars,
    decode_bytes,
    discover_novels,
    extract_title_and_body,
    load_novel,
    split_chapters,
)


class DecodeTests(unittest.TestCase):
    def test_decodes_gb18030(self) -> None:
        raw = "第一章 清算日\n沈刻说：“开始。”".encode("gb18030")
        self.assertEqual(decode_bytes(raw), "第一章 清算日\n沈刻说：“开始。”")

    def test_decodes_utf8_bom(self) -> None:
        raw = "清算日".encode("utf-8-sig")
        self.assertEqual(decode_bytes(raw), "清算日")

    def test_does_not_raise_on_garbage(self) -> None:
        text = decode_bytes(b"\xff\xfe\xfd\x80")
        self.assertIsInstance(text, str)


class SplitChaptersTests(unittest.TestCase):
    def test_markdown_hand_and_plain_headings(self) -> None:
        text = "# 第1章 开端\n内容一\n\n第2章 危机\n内容二\n\n## Chapter 3 End\n内容三"
        chapters = split_chapters(text)
        self.assertEqual(len(chapters), 3)
        self.assertEqual(chapters[0].text, "内容一")
        self.assertEqual(chapters[1].text, "内容二")
        self.assertEqual(chapters[2].text, "内容三")

    def test_chinese_numeral_chapter(self) -> None:
        text = "第一章 开始\n正文甲\n第十二章 结束\n正文乙"
        chapters = split_chapters(text)
        self.assertEqual(len(chapters), 2)
        self.assertEqual(chapters[1].title, "第十二章 结束")

    def test_no_heading_falls_back_to_single_chapter(self) -> None:
        text = "这里没有章节标题，只有一段正文。"
        chapters = split_chapters(text)
        self.assertEqual(len(chapters), 1)
        self.assertEqual(chapters[0].title, "正文")

    def test_preface_before_first_chapter_is_kept(self) -> None:
        text = "这是一段楔子。\n\n第1章 开始\n正文"
        chapters = split_chapters(text)
        self.assertEqual(len(chapters), 2)
        self.assertIn("楔子", chapters[0].text)


class MarkdownTests(unittest.TestCase):
    def test_cleans_code_fences_and_emphasis(self) -> None:
        f = "\x60" * 3
        raw = "# 标题\n\n**粗体**文字 [链接](https://example.com)\n\n" + f + "python\nprint(1)\n" + f + "\n\n正文保留"
        cleaned = clean_markdown(raw)
        self.assertNotIn("print(1)", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertIn("粗体文字 链接", cleaned)
        self.assertIn("# 标题", cleaned)
        self.assertTrue(cleaned.endswith("正文保留"))

    def test_extract_title_and_body(self) -> None:
        path = Path("测试书.md")
        title, body = extract_title_and_body(path, "# 清算倒计时\n\n# 第1章 开端\n正文")
        self.assertEqual(title, "清算倒计时")
        self.assertEqual(body, "# 第1章 开端\n正文")

    def test_extract_title_fallback_for_plain_text(self) -> None:
        path = Path("我的小说.txt")
        title, body = extract_title_and_body(path, "第一章 开始\n正文")
        self.assertEqual(title, "我的小说")
        self.assertEqual(body, "第一章 开始\n正文")


class DiscoverTests(unittest.TestCase):
    def test_discovers_dedupes_and_skips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            long_a = "第一章 开端\n" + "沈刻冲进会议室，手机突然响了。" * 20
            (root / "a.txt").write_text(long_a, encoding="utf-8")
            (root / "b.md").write_text("# 书乙\n\n" + "林晚站在门口，雨水打湿了裙摆。" * 20, encoding="utf-8")
            (root / "a_copy.txt").write_text(long_a, encoding="utf-8")
            (root / "README.md").write_text("说明文档" * 100, encoding="utf-8")
            (root / "short.txt").write_text("太短了", encoding="utf-8")
            hidden = root / ".hidden"
            hidden.mkdir()
            (hidden / "c.txt").write_text(long_a + "多出的内容", encoding="utf-8")
            modules = root / "node_modules"
            modules.mkdir()
            (modules / "d.txt").write_text(long_a + "更多内容", encoding="utf-8")
            novels = discover_novels([str(root)], min_chars=50)
            titles = sorted(n.title for n in novels)
            self.assertEqual(titles, ["a", "书乙"])
            self.assertEqual(len(novels), 2)

    def test_missing_path_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            discover_novels(["/tmp/__definitely_missing_novel_dir__"])

    def test_count_chars_ignores_whitespace(self) -> None:
        self.assertEqual(count_chars("你 好\n\t吗"), 3)

    def test_load_novel_markdown_title(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hit.md"
            p.write_text("# 清算倒计时\n\n# 第1章 开始\n“跑！”\n", encoding="utf-8")
            novel = load_novel(p)
            self.assertEqual(novel.title, "清算倒计时")
            self.assertEqual(len(novel.chapters), 1)
            self.assertEqual(novel.chapters[0].text.strip(), "“跑！”")


if __name__ == "__main__":
    unittest.main()
