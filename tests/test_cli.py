from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.mock_server import MockLLMServer
from tests.test_llm_judge import make_payload

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"


def run_cli(*args: str, env_extra=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    # 清掉可能影响测试的环境变量
    for key in ("MANJU_LLM_BASE_URL", "MANJU_LLM_MODEL", "MANJU_LLM_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"):
        env.pop(key, None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "novel_manju_scout", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


class CliTests(unittest.TestCase):
    def test_version(self) -> None:
        proc = run_cli("--version")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("novel-manju-scout", proc.stdout)

    def test_rank_json_without_llm(self) -> None:
        proc = run_cli("rank", str(FIXTURES), "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        results = json.loads(proc.stdout)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["title"], "清算倒计时")
        self.assertEqual(results[1]["title"], "slow_essay")
        self.assertGreater(results[0]["final_score"], results[1]["final_score"])
        self.assertIsNone(results[0]["llm"])
        self.assertEqual(results[0]["llm_weight"], 0.0)

    def test_rank_markdown_output(self) -> None:
        proc = run_cli("rank", str(FIXTURES), "--title", "测试榜单")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("# 测试榜单", proc.stdout)
        self.assertIn("| 1 | 清算倒计时 |", proc.stdout)
        self.assertIn("纯规则特征", proc.stdout)

    def test_rank_out_dir_writes_three_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = run_cli("rank", str(FIXTURES), "--out-dir", tmp, "--title", "发布榜")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            md = Path(tmp) / "leaderboard.md"
            html_path = Path(tmp) / "leaderboard.html"
            js = Path(tmp) / "results.json"
            self.assertTrue(md.exists())
            self.assertTrue(html_path.exists())
            self.assertTrue(js.exists())
            self.assertIn("# 发布榜", md.read_text(encoding="utf-8"))
            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("<!doctype html>", html_text)
            self.assertIn("清算倒计时", html_text)
            payload = json.loads(js.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["results"]), 2)
            self.assertIn("leaderboard.md", proc.stderr)

    def test_rank_top_limits_stdout_but_not_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = run_cli("rank", str(FIXTURES), "--json", "--top", "1", "--out-dir", tmp)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            shown = json.loads(proc.stdout)
            self.assertEqual(len(shown), 1)
            payload = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(payload["results"]), 2)

    def test_score_human_and_json(self) -> None:
        path = str(FIXTURES / "hit_drama.md")
        proc = run_cli("score", path)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("《清算倒计时》", proc.stdout)
        self.assertIn("规则潜力", proc.stdout)
        proc_json = run_cli("score", path, "--json")
        self.assertEqual(proc_json.returncode, 0, proc_json.stderr)
        result = json.loads(proc_json.stdout)
        self.assertEqual(result["tier"], "S")
        self.assertEqual(result["rule"]["scores"]["hook"], 100.0)

    def test_score_out_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "one.json"
            proc = run_cli("score", str(FIXTURES / "slow_essay.txt"), "--json", "--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(saved["title"], "slow_essay")

    def test_features_command(self) -> None:
        proc = run_cli("features", str(FIXTURES / "hit_drama.md"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertIn("scores", payload)
        self.assertIn("total", payload)

    def test_errors(self) -> None:
        self.assertEqual(run_cli("score", "/tmp/__missing__.txt").returncode, 1)
        self.assertEqual(run_cli("score", str(FIXTURES)).returncode, 1)
        empty = tempfile.mkdtemp()
        proc = run_cli("rank", empty)
        self.assertEqual(proc.returncode, 2)

    def test_invalid_llm_weight_rejected(self) -> None:
        proc = run_cli("score", str(FIXTURES / "hit_drama.md"), "--llm-weight", "2")
        self.assertNotEqual(proc.returncode, 0)

    def test_llm_hybrid_end_to_end(self) -> None:
        payload = make_payload()
        response = json.dumps(payload, ensure_ascii=False)
        with MockLLMServer([response]) as srv:
            proc = run_cli(
                "score",
                str(FIXTURES / "hit_drama.md"),
                "--llm",
                "--llm-base-url",
                srv.base_url,
                "--llm-model",
                "mock-model",
                "--json",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads(proc.stdout)
            self.assertIsNotNone(result["llm"])
            rule_total = result["rule"]["total"]
            llm_total = result["llm"]["total"]
            self.assertEqual(result["final_score"], round(rule_total * 0.4 + llm_total * 0.6, 1))
            self.assertEqual(srv.call_count_now, 1)

    def test_llm_failure_skip_and_fail(self) -> None:
        with MockLLMServer(["not json"], http_status=500) as srv:
            base = [
                "score",
                str(FIXTURES / "slow_essay.txt"),
                "--llm",
                "--llm-base-url",
                srv.base_url,
                "--llm-model",
                "mock-model",
                "--llm-retries",
                "0",
                "--json",
            ]
            proc_skip = run_cli(*base, "--llm-on-error", "skip")
            self.assertEqual(proc_skip.returncode, 0, proc_skip.stderr)
            result = json.loads(proc_skip.stdout)
            self.assertIsNone(result["llm"])
            self.assertIn("警告", proc_skip.stderr)
            proc_fail = run_cli(*base)
            self.assertEqual(proc_fail.returncode, 1)
            self.assertIn("LLM 评审失败", proc_fail.stderr)


if __name__ == "__main__":
    unittest.main()
