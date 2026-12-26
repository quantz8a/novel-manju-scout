# novel-manju-scout

中文小说 **漫剧爆款潜力评价器**：判断哪部小说改编成竖屏 AI 漫剧 / 动态漫短剧后更有机会火。

- **可解释规则分**：7 个维度从正文直接计算（开场钩子、冲突爽点、章末悬念、对白驱动、视觉化、角色关系、短剧节奏），并对注水 / AI 味扣分。
- **可选 LLM 双评**：任意 OpenAI 兼容接口（默认本机 Qwen4 / pagoda 的 `http://127.0.0.1:8000/v1`），按 8 个漫剧维度独立打分。
- **一键发榜**：批量扫描目录，输出 Markdown、HTML、JSON 三份榜单。
- **零运行时依赖**：纯 Python 标准库，Python 3.9+ 可用。

> 分数只衡量「适不适合改竖屏漫剧、改了能不能抓人」，不代表文学价值，也不保证实际播出效果。它是筛选与决策辅助工具，不是预言机。

**示例榜单（2026-12-26）**：六大文学社区榜单前 10（60 本）规则 + Qwen4 双评 → 在线查看 <https://quantz8a.github.io/novel-manju-scout/> ｜ [leaderboard/2026-12-26/README.md](leaderboard/2026-12-26/README.md)

## 安装

```bash
# 方式一：直接运行（无需安装）
git clone https://github.com/quantz8a/novel-manju-scout.git
cd novel-manju-scout
python3 -m novel_manju_scout --help

# 方式二：安装为命令 manju-scout
pip install .
manju-scout --help
```

## 快速开始

```bash
# 1) 纯规则评价单本（无需模型，结果可复现）
python3 -m novel_manju_scout score ./我的小说.txt

# 2) 规则 + 本机 Qwen4 双评
python3 -m novel_manju_scout score ./我的小说.txt --llm

# 3) 批量评价一个目录并生成榜单（Markdown + HTML + JSON）
python3 -m novel_manju_scout rank ./novels --llm --out-dir ./leaderboard-out --title "本月漫剧潜力榜"
```

支持的输入：`.txt` / `.md` / `.markdown`（UTF-8、UTF-8 BOM、GB18030、Big5 自动识别）。
目录会递归扫描，自动跳过隐藏目录、`node_modules`、`README` / `LICENSE` 等文件，并按内容哈希去重；章标题支持 `第X章/节/回/集/卷` 与 `Chapter N`。

## 命令

### score — 评价单本

```bash
manju-scout score novel.md                 # 终端友好报告
manju-scout score novel.md --json          # JSON
manju-scout score novel.md --llm --json --out result.json
```

### rank — 批量评价与发榜

```bash
manju-scout rank ./novels --out-dir ./out
manju-scout rank a.md ./dir --llm --title "AI 漫剧潜力榜" --top 20 --out-dir ./out
manju-scout rank ./novels --json           # JSON 数组输出到 stdout
```

`--out-dir` 会生成：

| 文件 | 内容 |
| --- | --- |
| `leaderboard.md` | Markdown 榜单 + 评语摘录 + 风险扣分 |
| `leaderboard.html` | 可直接发布 / 打开的单文件 HTML 榜单 |
| `results.json` | 完整结构化结果（可二次开发） |

`--top N` 只限制终端显示的前 N 名，榜单文件仍保存全部作品。

### features — 只看规则特征

```bash
manju-scout features novel.md
```

## LLM 评委配置

默认走本机 OpenAI 兼容接口，无需任何参数：

```bash
manju-scout score novel.md --llm
```

默认值：

- 地址：`http://127.0.0.1:8000/v1`（本机 Qwen4 / pagoda 等）
- 模型：自动从 `GET /models` 取第一个（也可用 `--llm-model` 指定）
- 默认发送顶层字段 `enable_thinking: false`，避免思考模式把 token 耗在推理上；其他服务若不认识该字段可用 `--llm-thinking default` 不发送
- 超时 300 秒；失败自动要求模型“只输出 JSON”重试 1 次

常用环境变量：`MANJU_LLM_BASE_URL`、`MANJU_LLM_MODEL`、`MANJU_LLM_API_KEY`（也兼容 `OPENAI_BASE_URL` 等）。

```bash
# 接任意 OpenAI 兼容云端接口
MANJU_LLM_BASE_URL=https://api.example.com/v1 \
MANJU_LLM_MODEL=your-model \
MANJU_LLM_API_KEY=sk-xxx \
manju-scout rank ./novels --llm --llm-timeout 120
```

关键参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--llm-weight` | `0.6` | 综合分 = 规则分 × (1-w) + LLM 分 × w |
| `--llm-max-chars` | `12000` | 送给 LLM 的节选字数上限（开头 + 均匀抽取的章节首尾） |
| `--llm-thinking` | `off` | `off` 发送 `enable_thinking:false`；`on` 开启；`default` 不发送 |
| `--llm-timeout` | `300` | 单次请求超时秒数（本机长上下文排队时适当调大） |
| `--llm-retries` | `1` | 输出不合格时重试次数 |
| `--llm-on-error` | `fail` | `skip` 时某本评审失败会回退纯规则分继续 |

## 评分维度

规则分权重（合计 100%）：

| 维度 | 权重 | 看什么 |
| --- | ---: | --- |
| 开场钩子 | 20% | 前 300 字/前 1500 字的冲突词、对白、短句、高概念钩子 |
| 冲突/爽点 | 18% | 每千字对抗词与打脸/反转/兑现词密度 |
| 章末悬念 | 15% | 每章结尾的问号/省略号/悬念句式比例 |
| 对白驱动 | 12% | 引号对白占比（18%–60% 满分）或剧本式对话行占比 |
| 视觉化/可拍性 | 15% | 具象场景道具、动作动词密度、短句，扣抽象心理描写 |
| 角色关系张力 | 10% | 对话归因检出的人名数、关系词、对白归属清晰度 |
| 短剧节奏 | 10% | 段落/句子长度、短段占比、章节长度 |

另有 **注水/风险扣分（最多 -10 分）**：4-gram 重复、AI 味水词、超长无对白叙述段、长段、长句。

档位：`S ≥ 82 爆款相突出` / `A ≥ 72 强改编潜力` / `B ≥ 60 可做需改` / `C ≥ 48 改编难度大` / `D < 48 不建议优先`。

LLM 评委在此之外增加「漫剧改编适配」维度，并给出看点 / 风险 / 改法各 2–3 条。公式细节见 [docs/SCORING.md](./docs/SCORING.md)。

## 输出示例（节选）

```text
《清算倒计时》
综合潜力 84.2 / 100   档位 S · 爆款相突出
  = 规则分 92.9 × 40% + LLM 分 78.4 × 60%  (模型: Qwen4-...)

维度              规则分    LLM分
开场钩子           100.0     90.0
冲突/爽点           97.1     88.0
章末悬念            81.7     85.0
对白驱动           100.0     80.0
视觉化/可拍性       98.0     86.0
角色关系张力        70.5     78.0
短剧节奏            94.5     82.0
```

## 已知限制

- 这是**启发式筛选工具**：规则分依赖词典，题材差异会造成偏差；LLM 分依赖所接模型与采样参数（默认 temperature=0，尽量稳定但非严格确定）。
- 长篇只把节选（默认 12000 字）发给 LLM，超长作品可能漏掉后续爆点或崩坏。
- 不包含任何平台私有数据，不能预测真实播放量；用榜单做初审，最终请结合人工通读与试改剧本。
- 词典对人名、对话的识别是规则推测，对无引号/剧本体、第一人称、多主角视角可能低估。

## 开发与测试

```bash
python3 -m unittest discover -s tests -t . -v
```

测试完全离线：LLM 调用通过本地 mock OpenAI 服务覆盖成功、重试、HTTP 错误、自动发现模型等路径。欢迎提交新的词典词条与改进建议，见 [CONTRIBUTING.md](./CONTRIBUTING.md)。

## 许可

[MIT](./LICENSE)
