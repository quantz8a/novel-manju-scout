"""终端报告与榜单（Markdown / HTML / JSON）渲染。"""

from __future__ import annotations

import html
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Sequence

from .features import DIMENSION_LABELS, LLM_WEIGHTS, RULE_WEIGHTS

TIER_COLORS = {
    "S": "#d97706",
    "A": "#059669",
    "B": "#2563eb",
    "C": "#6b7280",
    "D": "#9ca3af",
}


def _fmt_dim_line(label: str, rule_value: Optional[float], llm_value: Optional[float]) -> str:
    rule_text = ("%.1f" % rule_value) if rule_value is not None else "—"
    llm_text = ("%.1f" % llm_value) if llm_value is not None else "—"
    return "%-12s %8s %8s" % (label, rule_text, llm_text)


def format_report(result: Dict[str, object]) -> str:
    rule = result["rule"]
    llm = result.get("llm")
    lines: List[str] = []
    lines.append("《%s》" % result["title"])
    lines.append("文件: %s" % result["path"])
    lines.append(
        "字数: %s ｜ 分章: %s ｜ 平均句长: %.1f ｜ 对白占比: %.1f%%"
        % (
            result["chars"],
            result["chapter_count"],
            rule["avg_sentence_len"],
            rule["dialogue_ratio"] * 100.0,
        )
    )
    lines.append("")
    if llm:
        lines.append(
            "综合潜力 %.1f / 100   档位 %s · %s"
            % (result["final_score"], result["tier"], result["tier_label"])
        )
        weight_pct = int(round(result["llm_weight"] * 100))
        lines.append(
            "  = 规则分 %.1f × %d%% + LLM 分 %.1f × %d%%  (模型: %s)"
            % (
                rule["total"],
                100 - weight_pct,
                llm["total"],
                weight_pct,
                llm.get("model", "未知"),
            )
        )
    else:
        lines.append(
            "规则潜力 %.1f / 100   档位 %s · %s（未启用 LLM 双评）"
            % (result["final_score"], result["tier"], result["tier_label"])
        )
    lines.append("")
    lines.append("%-12s %8s %8s" % ("维度", "规则分", "LLM分"))
    lines.append("-" * 30)
    for key in RULE_WEIGHTS:
        llm_score = llm["scores"].get(key) if llm else None
        if key == "cliffhanger":
            label = DIMENSION_LABELS[key]
        else:
            label = DIMENSION_LABELS[key]
        lines.append(_fmt_dim_line(label, rule["scores"].get(key), llm_score))
    if llm:
        extra = [k for k in LLM_WEIGHTS if k not in RULE_WEIGHTS]
        for key in extra:
            lines.append(_fmt_dim_line(DIMENSION_LABELS[key], None, llm["scores"].get(key)))
    lines.append("-" * 30)
    lines.append("注水/风险扣分: -%.1f（风险指数 %.1f）" % (rule["penalty"], rule["risk_score"]))
    if rule.get("names"):
        lines.append("检出角色名: %s" % "、".join(rule["names"]))
    if llm:
        if llm.get("highlights"):
            lines.append("")
            lines.append("LLM 看点:")
            for item in llm["highlights"]:
                lines.append("  + " + item)
        if llm.get("risks"):
            lines.append("改编风险:")
            for item in llm["risks"]:
                lines.append("  ! " + item)
        if llm.get("suggestions"):
            lines.append("改编建议:")
            for item in llm["suggestions"]:
                lines.append("  > " + item)
    return "\n".join(lines)


def sort_results(results: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    return sorted(
        results,
        key=lambda r: (
            -float(r["final_score"]),
            -float(r["rule"]["total"]),
            str(r["title"]),
        ),
    )


def render_leaderboard_md(
    results: Sequence[Dict[str, object]],
    title: str = "小说漫剧潜力榜",
    generated_at: Optional[str] = None,
    llm_weight: float = 0.6,
) -> str:
    ordered = sort_results(results)
    generated_at = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M")
    any_llm = any(r.get("llm") for r in ordered)
    if any_llm:
        method = "规则特征 + LLM 双评（LLM 权重 %d%%）" % int(round(llm_weight * 100))
    else:
        method = "纯规则特征（未启用 LLM）"
    lines: List[str] = []
    lines.append("# " + title)
    lines.append("")
    lines.append("> 生成时间：%s ｜ 评价方式：%s" % (generated_at, method))
    lines.append(">")
    lines.append("> 说明：分数来自可解释的文本启发式与 LLM 评委，只衡量「改编成竖屏漫剧的爆款潜力」，不代表对作品文学价值的判断，也不保证实际播出效果。")
    lines.append("")
    header = "| 排名 | 作品 | 综合 | 档位 | 规则分 | LLM分 | 开场钩子 | 冲突爽点 | 章末悬念 | 对白驱动 | 视觉化 | 角色张力 | 节奏 | 字数 |"
    lines.append(header)
    lines.append("| ---: | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for idx, r in enumerate(ordered, start=1):
        rule = r["rule"]
        scores = rule["scores"]
        llm = r.get("llm")
        llm_total = "%.1f" % llm["total"] if llm else "—"
        safe_title = str(r["title"]).replace("|", "\\|")
        lines.append(
            "| %d | %s | **%.1f** | %s | %.1f | %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %d |"
            % (
                idx,
                safe_title,
                float(r["final_score"]),
                r["tier"],
                float(rule["total"]),
                llm_total,
                scores.get("hook", 0.0),
                scores.get("conflict", 0.0),
                scores.get("cliffhanger", 0.0),
                scores.get("dialogue", 0.0),
                scores.get("visual", 0.0),
                scores.get("character", 0.0),
                scores.get("pacing", 0.0),
                int(r["chars"]),
            )
        )
    lines.append("")
    lines.append("档位：S（≥82 爆款相突出）· A（≥72 强改编潜力）· B（≥60 可做需改）· C（≥48 改编难度大）· D（<48 不建议优先）")
    followups = [r for r in ordered if isinstance(r.get("followup"), dict)]
    if followups:
        followups.sort(key=lambda r: (int(r["followup"].get("priority", 99)), -float(r["final_score"])))
        lines.append("")
        lines.append("## 后续章节复核")
        for r in followups:
            fu = r["followup"]
            lines.append("")
            lines.append("### 立项第 %s 顺位 · %s（%s）" % (fu.get("priority", "—"), r["title"], r.get("platform", "")))
            if fu.get("scope"):
                lines.append("- 复核范围：" + str(fu["scope"]))
            if fu.get("verdict"):
                lines.append("- 结论：" + str(fu["verdict"]))
            if fu.get("slop"):
                lines.append("- 注水判断：" + str(fu["slop"]))
            if fu.get("cliffhanger"):
                lines.append("- 悬念回收：" + str(fu["cliffhanger"]))
            if fu.get("priority_note"):
                lines.append("- 立项排序：" + str(fu["priority_note"]))
    notes = [r for r in ordered if r.get("llm") and (r["llm"].get("highlights") or r["llm"].get("risks"))]
    if notes:
        lines.append("")
        lines.append("## 评语摘录")
        for r in notes:
            llm = r["llm"]
            lines.append("")
            lines.append("### %s（%s · %s）" % (r["title"], r["tier"], r["tier_label"]))
            if llm.get("highlights"):
                lines.append("- 看点：" + "；".join(llm["highlights"]))
            if llm.get("risks"):
                lines.append("- 风险：" + "；".join(llm["risks"]))
            if llm.get("suggestions"):
                lines.append("- 建议：" + "；".join(llm["suggestions"]))
    penalty_notes = [r for r in ordered if r["rule"].get("penalty", 0) > 0.5]
    if penalty_notes:
        lines.append("")
        lines.append("## 注水/风险扣分")
        for r in penalty_notes:
            lines.append("- %s：-%.1f（重复 %.0f / 水词 %.0f / 长叙述 %.0f / 长段 %.0f / 长句 %.0f）" % (
                r["title"],
                r["rule"]["penalty"],
                r["rule"]["risk"].get("repetition", 0),
                r["rule"]["risk"].get("water", 0),
                r["rule"]["risk"].get("long_narration", 0),
                r["rule"]["risk"].get("long_paragraph", 0),
                r["rule"]["risk"].get("long_sentence", 0),
            ))
    return "\n".join(lines) + "\n"


def render_leaderboard_html(
    results: Sequence[Dict[str, object]],
    title: str = "小说漫剧潜力榜",
    generated_at: Optional[str] = None,
    llm_weight: float = 0.6,
) -> str:
    ordered = sort_results(results)
    generated_at = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M")
    any_llm = any(r.get("llm") for r in ordered)
    method = (
        "规则特征 + LLM 双评（LLM 权重 %d%%）" % int(round(llm_weight * 100))
        if any_llm
        else "纯规则特征（未启用 LLM）"
    )
    esc = html.escape

    rows: List[str] = []
    for idx, r in enumerate(ordered, start=1):
        rule = r["rule"]
        scores = rule["scores"]
        llm = r.get("llm")
        llm_total = ("%.1f" % llm["total"]) if llm else "—"
        color = TIER_COLORS.get(str(r["tier"]), "#6b7280")
        rows.append(
            "<tr>"
            "<td class='rank'>%d</td>"
            "<td class='title-cell'><div class='work-title'>%s</div><div class='work-meta'>%d 字 · %d 章%s</div></td>"
            "<td class='score-cell'><strong>%.1f</strong></td>"
            "<td><span class='badge' style='background:%s'>%s</span></td>"
            "<td>%.1f</td><td>%s</td>"
            "<td class='dims'>%s</td>"
            "</tr>"
            % (
                idx,
                esc(str(r["title"])),
                int(r["chars"]),
                int(r["chapter_count"]),
                " · 后续已复核" if isinstance(r.get("followup"), dict) else "",
                float(r["final_score"]),
                color,
                esc(str(r["tier"])),
                float(rule["total"]),
                llm_total,
                " ".join(
                    "<span title='%s'>%.0f</span>" % (esc(DIMENSION_LABELS[k]), scores.get(k, 0.0))
                    for k in RULE_WEIGHTS
                ),
            )
        )

    cards: List[str] = []
    for r in ordered:
        llm = r.get("llm")
        if not llm:
            continue
        color = TIER_COLORS.get(str(r["tier"]), "#6b7280")
        items: List[str] = []
        if llm.get("highlights"):
            items.append(
                "<div class='card-block'><h4>看点</h4><ul>%s</ul></div>"
                % "".join("<li>%s</li>" % esc(x) for x in llm["highlights"])
            )
        if llm.get("risks"):
            items.append(
                "<div class='card-block'><h4>改编风险</h4><ul>%s</ul></div>"
                % "".join("<li>%s</li>" % esc(x) for x in llm["risks"])
            )
        if llm.get("suggestions"):
            items.append(
                "<div class='card-block'><h4>改编建议</h4><ul>%s</ul></div>"
                % "".join("<li>%s</li>" % esc(x) for x in llm["suggestions"])
            )
        if not items:
            continue
        cards.append(
            "<article class='card'>"
            "<div class='card-head'><h3>%s</h3>"
            "<span class='badge' style='background:%s'>%s · %s</span></div>"
            "<div class='card-score'>综合 %.1f / 100</div>"
            "%s</article>"
            % (
                esc(str(r["title"])),
                color,
                esc(str(r["tier"])),
                esc(str(r["tier_label"])),
                float(r["final_score"]),
                "".join(items),
            )
        )

    dims_header = "".join(
        "<th title='%s'>%s</th>" % (esc(DIMENSION_LABELS[k]), esc(DIMENSION_LABELS[k][:4]))
        for k in RULE_WEIGHTS
    )
    cards_html = (
        "<section><h2>评语摘录</h2><div class='cards'>%s</div></section>"
        % "".join(cards)
        if cards
        else ""
    )
    followups = [r for r in ordered if isinstance(r.get("followup"), dict)]
    followup_html = ""
    if followups:
        followups.sort(key=lambda r: (int(r["followup"].get("priority", 99)), -float(r["final_score"])))
        fcards: List[str] = []
        for r in followups:
            fu = r["followup"]
            color = TIER_COLORS.get(str(r["tier"]), "#6b7280")
            blocks: List[str] = []
            if fu.get("verdict"):
                blocks.append("<div class='card-block'><h4>结论</h4><p><strong>%s</strong></p></div>" % esc(str(fu["verdict"])))
            if fu.get("slop"):
                blocks.append("<div class='card-block'><h4>注水判断</h4><p>%s</p></div>" % esc(str(fu["slop"])))
            if fu.get("cliffhanger"):
                blocks.append("<div class='card-block'><h4>悬念回收</h4><p>%s</p></div>" % esc(str(fu["cliffhanger"])))
            if fu.get("priority_note"):
                blocks.append("<div class='card-block'><h4>立项排序</h4><p>%s</p></div>" % esc(str(fu["priority_note"])))
            fcards.append(
                "<article class='card'>"
                "<div class='card-head'><h3>#%s · %s</h3>"
                "<span class='badge' style='background:%s'>%s · %s</span></div>"
                "<div class='card-score'>%s%s</div>%s</article>"
                % (
                    esc(str(fu.get("priority", "—"))),
                    esc(str(r["title"])),
                    color,
                    esc(str(r["tier"])),
                    esc(str(r["tier_label"])),
                    esc(str(r.get("platform", ""))),
                    (" · " + esc(str(fu["scope"]))) if fu.get("scope") else "",
                    "".join(blocks),
                )
            )
        followup_html = (
            "<section id='followup'><h2>后续章节复核短评（第 5 章起）</h2>"
            "<p style='color:#64748b;font-size:13px;margin:0 0 14px'>"
            "对三本买入候选续抓公开后续章节，复核注水程度与悬念回收，按立项优先级从高到低排列。"
            "书旗《全球死考》第 12 章起为 VIP 付费章节，仅复核免费的第 5–11 章。"
            "</p><div class='cards'>%s</div></section>" % "".join(fcards)
        )
    template = (
        "<!doctype html>\n<html lang='zh-CN'>\n<head>\n<meta charset='utf-8'>\n"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
        "<title>@@TITLE@@</title>\n<style>\n"
        ":root{--bg:#f6f7fb;--panel:#ffffff;--ink:#172033;--muted:#64748b;--line:#e5e7eb;}\n"
        "*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif;line-height:1.6}\n"
        ".hero{background:linear-gradient(135deg,#111827,#1e3a8a 55%,#0f766e);color:#fff;padding:44px 24px 36px}\n"
        ".hero-inner{max-width:1180px;margin:0 auto}.hero h1{margin:0 0 8px;font-size:30px;letter-spacing:.5px}\n"
        ".hero p{margin:4px 0;opacity:.86;font-size:14px}\n"
        "main{max-width:1180px;margin:0 auto;padding:24px 16px 56px}\n"
        ".table-wrap{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:14px;box-shadow:0 6px 24px rgba(15,23,42,.05)}\n"
        "table{width:100%;border-collapse:collapse;font-size:14px;min-width:920px}\n"
        "th,td{padding:12px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}\n"
        "th{background:#f8fafc;color:var(--muted);font-weight:600;position:sticky;top:0}\n"
        "th:nth-child(2),td.title-cell{text-align:left}\n"
        "tr:last-child td{border-bottom:none}\n"
        "td.rank{font-weight:700;color:var(--muted)}td.score-cell strong{font-size:17px}\n"
        ".work-title{font-weight:650}.work-meta{font-size:12px;color:var(--muted)}\n"
        ".dims span{display:inline-block;min-width:30px;margin-right:4px;padding:1px 4px;border-radius:5px;background:#f1f5f9;color:#334155;font-size:12px;text-align:center}\n"
        ".badge{display:inline-block;color:#fff;border-radius:999px;padding:2px 10px;font-size:12px;font-weight:700}\n"
        "h2{margin:34px 0 14px;font-size:20px}\n"
        ".cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}\n"
        ".card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px 18px 12px;box-shadow:0 6px 24px rgba(15,23,42,.04)}\n"
        ".card-head{display:flex;justify-content:space-between;align-items:center;gap:10px}.card-head h3{margin:0;font-size:17px}\n"
        ".card-score{color:var(--muted);font-size:13px;margin:2px 0 8px}\n"
        ".card-block h4{margin:10px 0 4px;font-size:13px;color:var(--muted)}.card-block ul{margin:0;padding-left:18px;font-size:14px}.card-block p{margin:0;font-size:14px}\n"
        "footer{max-width:1180px;margin:0 auto;padding:0 16px 40px;color:var(--muted);font-size:12px}\n"
        "</style>\n</head>\n<body>\n"
        "<header class='hero'><div class='hero-inner'>"
        "<h1>@@TITLE@@</h1>"
        "<p>生成时间：@@GEN@@ ｜ 评价方式：@@METHOD@@</p>"
        "<p>分数只衡量「改编成竖屏漫剧的爆款潜力」，来自可解释文本特征与 LLM 评委，不代表文学价值，也不保证实际播出效果。</p>"
        "</div></header>\n"
        "<main>\n"
        "<div class='table-wrap'><table><thead><tr><th>排名</th><th>作品</th><th>综合</th><th>档位</th><th>规则分</th><th>LLM分</th>@@DIMS_HEAD@@</tr></thead><tbody>@@ROWS@@</tbody></table></div>\n"
        "<p style='color:#64748b;font-size:12px;margin-top:10px'>规则维度（依次）：@@DIMS@@。悬停可看全称。</p>\n"
        "@@FOLLOWUP@@\n"
        "@@CARDS@@\n"
        "</main>\n"
        "<footer>档位：S ≥82 爆款相突出 ｜ A ≥72 强改编潜力 ｜ B ≥60 可做需改 ｜ C ≥48 改编难度大 ｜ D &lt;48 不建议优先。生成工具：novel-manju-scout。</footer>\n"
        "</body>\n</html>\n"
    )
    replacements = {
        "@@TITLE@@": esc(title),
        "@@GEN@@": esc(generated_at),
        "@@METHOD@@": esc(method),
        "@@DIMS_HEAD@@": dims_header,
        "@@ROWS@@": "".join(rows),
        "@@DIMS@@": esc("、".join(DIMENSION_LABELS[k] for k in RULE_WEIGHTS)),
        "@@FOLLOWUP@@": followup_html,
        "@@CARDS@@": cards_html,
    }
    for token, value in replacements.items():
        template = template.replace(token, value)
    return template


def write_outputs(
    results: Sequence[Dict[str, object]],
    out_dir: str,
    title: str = "小说漫剧潜力榜",
    llm_weight: float = 0.6,
) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    ordered = sort_results(results)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    md_path = os.path.join(out_dir, "leaderboard.md")
    html_path = os.path.join(out_dir, "leaderboard.html")
    json_path = os.path.join(out_dir, "results.json")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_leaderboard_md(ordered, title=title, generated_at=generated_at, llm_weight=llm_weight))
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(render_leaderboard_html(ordered, title=title, generated_at=generated_at, llm_weight=llm_weight))
    payload = {
        "title": title,
        "generated_at": generated_at,
        "llm_weight": llm_weight,
        "results": ordered,
    }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return [md_path, html_path, json_path]
