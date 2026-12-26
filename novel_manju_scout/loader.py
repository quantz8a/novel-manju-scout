"""小说文本加载、编码探测与分章。"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown"}
SKIP_DIR_NAMES = {"node_modules", ".git", "dist", "build", "target", "__pycache__", ".venv", "venv"}
SKIP_FILE_NAMES = {"readme.md", "readme.txt", "changelog.md", "license", "license.md", "contributing.md"}

CHAPTER_PATTERNS = [
    re.compile(r"^\s{0,3}#{1,6}\s*第\s*[0-9０-９零一二三四五六七八九十百千万两]+\s*[章节回集卷部篇][^\n]{0,40}$"),
    re.compile(r"^\s*第\s*[0-9０-９零一二三四五六七八九十百千万两]+\s*[章节回集卷部篇][^\n]{0,40}$"),
    re.compile(r"^\s{0,3}#{1,6}\s*(?:Chapter|CHAPTER|Ch\.)\s*\d+[^\n]{0,60}$"),
    re.compile(r"^\s*(?:Chapter|CHAPTER)\s+\d+[^\n]{0,60}$"),
]


@dataclass
class Chapter:
    title: str
    text: str
    synthesized: bool = False


@dataclass
class Novel:
    title: str
    path: str
    text: str
    chapters: List[Chapter] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return count_chars(self.text)

    def sha1(self) -> str:
        return hashlib.sha1(self.text.encode("utf-8")).hexdigest()


def count_chars(text: str) -> int:
    """统计非空白字符数（中文小说惯用的字数口径近似）。"""
    return sum(1 for ch in text if not ch.isspace())


def decode_bytes(data: bytes) -> str:
    """按常见中文编码依次尝试解码。"""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "big5"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def clean_markdown(text: str) -> str:
    """轻度清理 Markdown 标记，保留正文与引号。"""
    out_lines = []
    in_code = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("~~~") or stripped.startswith("\x60\x60\x60"):
            in_code = not in_code
            continue
        if in_code:
            continue
        # 去掉图片与链接语法，保留可见文字
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
        # 去掉强调、行内代码符号
        line = re.sub(r"(\*\*|__|\*|\x60|~~)", "", line)
        # 去掉引用符号
        line = re.sub(r"^\s*>\s?", "", line)
        # 去掉列表前缀
        line = re.sub(r"^\s*[-+*]\s+", "", line)
        out_lines.append(line.rstrip())
    text = "\n".join(out_lines)
    # 压缩多余空行
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_chapter_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 60:
        return False
    return any(p.match(s) for p in CHAPTER_PATTERNS)


def split_chapters(text: str) -> List[Chapter]:
    """按“第X章 / Chapter N”等标题切章；找不到标题时退化为单章。"""
    lines = text.splitlines()
    chapters: List[Chapter] = []
    current_title: Optional[str] = None
    current_lines: List[str] = []

    def flush() -> None:
        if current_title is None and not current_lines:
            return
        body = "\n".join(current_lines).strip()
        if body:
            chapters.append(Chapter(title=current_title or "正文", text=body))
        elif current_title:
            chapters.append(Chapter(title=current_title, text=""))

    for line in lines:
        stripped = line.strip()
        candidate = re.sub(r"^\s{0,3}#{1,6}\s*", "", stripped)
        if is_chapter_heading(candidate):
            flush()
            current_title = re.sub(r"\s+", " ", candidate).strip()
            current_lines = []
        else:
            current_lines.append(line)
    flush()

    chapters = [c for c in chapters if count_chars(c.text) > 0]
    if not chapters:
        chapters = [Chapter(title="正文", text=text)]
    return chapters


def load_text_file(path: Path) -> str:
    raw = path.read_bytes()
    text = decode_bytes(raw)
    if path.suffix.lower() in (".md", ".markdown"):
        text = clean_markdown(text)
    else:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def extract_title_and_body(path: Path, text: str) -> Tuple[str, str]:
    lines = text.splitlines()
    first_idx = None
    for i, line in enumerate(lines):
        if line.strip():
            first_idx = i
            break
    title = path.stem
    if first_idx is not None:
        first = lines[first_idx].strip()
        if first.startswith("#") and len(first) <= 60:
            candidate = first.lstrip("#").strip()
            if candidate:
                title = candidate
                rest = lines[:first_idx] + lines[first_idx + 1 :]
                text = "\n".join(rest).strip()
    return title, text


def load_novel(path: Path) -> Novel:
    path = Path(path)
    text = load_text_file(path)
    title, body = extract_title_and_body(path, text)
    if not body.strip():
        body = text
    return Novel(title=title, path=str(path), text=body, chapters=split_chapters(body))


def discover_novels(
    inputs: Iterable[str],
    min_chars: int = 200,
    skip_names: Optional[Iterable[str]] = None,
) -> List[Novel]:
    """从文件或目录发现小说，按内容哈希去重。"""
    skip_lower = {(n or "").lower() for n in (skip_names or [])} | SKIP_FILE_NAMES
    candidates: List[Path] = []
    for item in inputs:
        p = Path(item).expanduser()
        if p.is_file():
            candidates.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if not child.is_file():
                    continue
                rel_parts = child.relative_to(p).parts
                if any(part.startswith(".") for part in rel_parts):
                    continue
                if any(part in SKIP_DIR_NAMES for part in rel_parts[:-1]):
                    continue
                if child.suffix.lower() not in SUPPORTED_SUFFIXES:
                    continue
                candidates.append(child)
        else:
            raise FileNotFoundError("路径不存在: %s" % item)

    novels: List[Novel] = []
    seen_hashes = set()
    for path in candidates:
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.name.lower() in skip_lower:
            continue
        try:
            novel = load_novel(path)
        except (OSError, ValueError):
            continue
        if novel.char_count < min_chars:
            continue
        digest = novel.sha1()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        novels.append(novel)
    return novels
