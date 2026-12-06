# 嵌入的音频清单

`.iamp` 按节点 id 保存负载，所以同一个波表用在两个节点上会被存两份
（这也是几个 preset 体积偏大的原因）。下表是从 30 个 preset 里读出来的全部音频名。

| preset | 负载大小 | 嵌入的音频 |
| --- | ---: | --- |
| BA Disorder | 1,065,302 | `idea - 2026-Nov-27_6.wav` |
| BA Drill | 3,892,268 | `idea - 2026-Nov-27_3.wav`（两份，两个节点） |
| BA Dry | 2,622,158 | `idea - 2026-Nov-25.wav` |
| BA Phase Growl | 225,399 | `raw E.wav` |
| BA Pure Noise | 4,364,005 | `Krach.wav`（两份，两个节点） |
| BA Sustain | 112,751 | `idea - 2026-Nov-27.wav` |
| BA Wow | 481,483 | `idea - 2026-Nov-27_4.wav` |
| LD Electric guitar | 1,975,956 | `idea - 2026-Nov-27_3.wav`、`Untitled project - 2026-Nov-28.wav` |
| PD Key | 316,774 | `Untitled project - 2026-Nov-29.wav` |
| PL From bass | 35,108 | `FK bass.wav`、`Untitled project - 2026-Nov-28.wav` |

其余 20 个 preset 只有 40 字节的空负载。

## 来源

- `raw E.wav`、`Krach.wav`：作者自己捏的音色；`Krach.wav` 是 `FX Krach` 的重采样。
- `idea - …`、`Untitled project - …`：作者自己录制或重采样的素材。
- `FK bass.wav`（只在 `PL From bass` 里）：来自允许二次分发的无版权采样包。

以上素材都允许随本包按 CC BY-SA 4.0 发布。
