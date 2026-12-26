"""命令行入口：score / rank / features。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import __version__
from .features import analyze_novel
from .llm_judge import (
    LLMConfig,
    LLMJudge,
    JudgeError,
    build_result,
    default_config,
)
from .loader import discover_novels, load_novel
from .report import format_report, render_leaderboard_md, write_outputs


def _add_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--llm", action="store_true", help="启用 LLM 评委，与规则分双评（需 OpenAI 兼容接口）")
    parser.add_argument("--llm-base-url", default=None, help="接口地址，默认取环境变量或 http://127.0.0.1:8000/v1")
    parser.add_argument("--llm-model", default=None, help="模型名，默认自动从 /models 发现")
    parser.add_argument("--llm-timeout", type=float, default=None, help="单次请求超时秒数（默认 300）")
    parser.add_argument("--llm-max-chars", type=int, default=None, help="送给 LLM 的正文节选字数上限（默认 12000）")
    parser.add_argument("--llm-weight", type=float, default=0.6, help="LLM 分在综合分中的权重 0-1（默认 0.6）")
    parser.add_argument(
        "--llm-thinking",
        choices=("off", "on", "default"),
        default="off",
        help="是否发送 enable_thinking 参数：off=关闭（默认，适配本机 Qwen4）、on=开启、default=不发送",
    )
    parser.add_argument("--llm-retries", type=int, default=None, help="LLM 输出不合格时的重试次数（默认 1）")
    parser.add_argument(
        "--llm-on-error",
        choices=("fail", "skip"),
        default="fail",
        help="LLM 评审失败时：fail=终止（默认）、skip=回退纯规则分继续",
    )


def _llm_config_from_args(args: argparse.Namespace) -> LLMConfig:
    cfg = default_config()
    if args.llm_base_url:
        cfg.base_url = args.llm_base_url
    if args.llm_model:
        cfg.model = args.llm_model
    if args.llm_timeout is not None:
        cfg.timeout = args.llm_timeout
    if args.llm_max_chars is not None:
        cfg.max_chars = args.llm_max_chars
    if args.llm_retries is not None:
        cfg.retries = args.llm_retries
    cfg.enable_thinking = {"off": False, "on": True, "default": None}[args.llm_thinking]
    return cfg


def _evaluate(
    novels: Sequence,
    args: argparse.Namespace,
    show_progress: bool = True,
) -> List[Dict[str, object]]:
    judge: Optional[LLMJudge] = None
    if getattr(args, "llm", False):
        judge = LLMJudge(_llm_config_from_args(args))
    results: List[Dict[str, object]] = []
    total = len(novels)
    for idx, novel in enumerate(novels, start=1):
        report = analyze_novel(novel)
        llm_result: Optional[Dict[str, object]] = None
        if judge is not None:
            if show_progress:
                print(
                    "[%d/%d] LLM 评审《%s》……" % (idx, total, novel.title),
                    file=sys.stderr,
                    flush=True,
                )
            try:
                llm_result = judge.judge(novel, report)
            except JudgeError as exc:
                if args.llm_on_error == "skip":
                    print(
                        "警告：《%s》LLM 评审失败，已回退为纯规则分：%s" % (novel.title, exc),
                        file=sys.stderr,
                    )
                    llm_result = None
                else:
                    raise
        results.append(build_result(novel, report, llm_result, args.llm_weight))
    return results


def _validate_common(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if not (0.0 <= args.llm_weight <= 1.0):
        parser.error("--llm-weight 必须在 0 到 1 之间")
    if getattr(args, "llm_max_chars", None) is not None and args.llm_max_chars < 1500:
        parser.error("--llm-max-chars 不能小于 1500")
    if getattr(args, "llm_timeout", None) is not None and args.llm_timeout <= 0:
        parser.error("--llm-timeout 必须大于 0")


def cmd_score(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    _validate_common(args, parser)
    path = Path(args.path).expanduser()
    if not path.exists():
        raise FileNotFoundError("路径不存在: %s" % args.path)
    if path.is_dir():
        raise ValueError("score 只接受单个文件；批量请用 rank 命令")
    if path.suffix.lower() not in (".txt", ".md", ".markdown"):
        raise ValueError("仅支持 .txt / .md / .markdown 文本文件")
    novel = load_novel(path)
    if novel.char_count == 0:
        raise ValueError("文件内容为空: %s" % args.path)
    result = _evaluate([novel], args, show_progress=True)[0]
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print("已写入 %s" % out_path, file=sys.stderr)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_report(result))
    return 0


def cmd_rank(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    _validate_common(args, parser)
    if args.top is not None and args.top <= 0:
        parser.error("--top 必须大于 0")
    novels = discover_novels(
        args.inputs,
        min_chars=args.min_chars,
        skip_names=args.skip,
    )
    if not novels:
        print(
            "没有发现可评价的小说文本（支持 .txt/.md/.markdown，且字数不少于 %d）。"
            % args.min_chars,
            file=sys.stderr,
        )
        return 2
    results = _evaluate(novels, args, show_progress=True)
    results_sorted = sorted(
        results,
        key=lambda r: (-float(r["final_score"]), -float(r["rule"]["total"]), str(r["title"])),
    )
    shown = results_sorted[: args.top] if args.top else results_sorted

    if args.out_dir:
        paths = write_outputs(
            results_sorted,
            args.out_dir,
            title=args.title,
            llm_weight=args.llm_weight,
        )
        print("已写入榜单文件:", file=sys.stderr)
        for p in paths:
            print("  " + p, file=sys.stderr)

    if args.json:
        print(json.dumps(shown, ensure_ascii=False, indent=2))
    else:
        print(
            render_leaderboard_md(
                shown,
                title=args.title,
                llm_weight=args.llm_weight,
            ),
            end="",
        )
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    path = Path(args.path).expanduser()
    if not path.exists():
        raise FileNotFoundError("路径不存在: %s" % args.path)
    if path.is_dir():
        raise ValueError("features 只接受单个文件")
    novel = load_novel(path)
    report = analyze_novel(novel)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manju-scout",
        description="小说漫剧爆款潜力评价器：规则特征打分 + 可选 LLM 评委，支持批量出榜。",
    )
    parser.add_argument("--version", action="version", version="novel-manju-scout " + __version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="评价单部小说")
    p_score.add_argument("path", help="小说文本文件（.txt/.md/.markdown）")
    p_score.add_argument("--json", action="store_true", help="输出 JSON")
    p_score.add_argument("--out", default=None, help="把完整结果 JSON 写入指定文件")
    _add_llm_args(p_score)
    p_score.set_defaults(func=cmd_score, parser=p_score)

    p_rank = sub.add_parser("rank", help="批量评价并生成榜单")
    p_rank.add_argument("inputs", nargs="+", help="小说文件或目录（目录会递归扫描）")
    p_rank.add_argument("--title", default="小说漫剧潜力榜", help="榜单标题")
    p_rank.add_argument("--top", type=int, default=None, help="终端输出只显示前 N 名（榜单文件仍保存全部）")
    p_rank.add_argument("--min-chars", type=int, default=200, help="忽略字数少于该值的小文件（默认 200）")
    p_rank.add_argument("--skip", action="append", default=[], help="额外忽略的文件名（可重复）")
    p_rank.add_argument("--out-dir", default=None, help="输出目录：生成 leaderboard.md / leaderboard.html / results.json")
    p_rank.add_argument("--json", action="store_true", help="输出 JSON 数组")
    _add_llm_args(p_rank)
    p_rank.set_defaults(func=cmd_rank, parser=p_rank)

    p_features = sub.add_parser("features", help="只输出规则特征 JSON（不调用 LLM）")
    p_features.add_argument("path", help="小说文本文件")
    p_features.set_defaults(func=cmd_features, parser=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "features":
            return args.func(args)
        return args.func(args, args.parser)
    except JudgeError as exc:
        print("错误：LLM 评审失败：%s" % exc, file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError, OSError) as exc:
        print("错误：%s" % exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("已中断", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
