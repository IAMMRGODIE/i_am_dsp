# I Am Patch 预设包

随 `I Am Patch 0.1.0-alpha.1` 一起发布的 preset 与 demo 曲。每个 `.iamp` 是一个完整的
patch：图、参数和用到的波表 / 采样 / IR 都在里面，所以单个文件可以直接给对方。

## 里面有什么

- **30 个 preset**：`BA`（贝斯）、`LD`（Lead）、`PD`（Pad）、`PL`（Pluck）、`FX`（效果）。
  其中 10 个带嵌入音频，逐个清单见 [PAYLOADS.md](PAYLOADS.md)。
- **`i_am_dsp_demo.wav`**：约两分半的 demo 曲，FL Studio 制作，全程使用 CLAP 版插件。
  工程文件没有随包附带。
- 插件本体不在这个包里：代码是 MPL-2.0，在仓库根目录。

## 怎么用

- 在 `I Am Patch` 的窗口里打开：**…** 抽屉 → 文件 → 载入，选择 `.iamp`。
- 这些 preset 是用 `0.1.0-alpha.1` 做的。alpha 之间 node 参数还会变，**旧 preset 可能读不进新版本**，
  载入前先备份原文件。
- demo 曲只是音频，没有工程文件；想复现可以用这些 preset 从头搭。

## 授权

两部分协议不同：

| 文件 | 协议 | 条款 |
| --- | --- | --- |
| `.iamp`（含里面嵌的波表 / 采样 / IR） | **CC BY-SA 4.0** | [LICENSE](LICENSE) |
| `i_am_dsp_demo.wav` | **CC BY 4.0** | [LICENSE-demo](LICENSE-demo) |

### preset（CC BY-SA 4.0）

- **在你的曲子里使用这些 preset，或者使用在它们基础上调出来的音色：不需要署名。**
- **把 `.iamp`（或里面的 `.txt` patch 文本）原样或改过之后再分发：需要署名**，
  并注明改了什么，且你分发的东西也按 CC BY-SA 4.0 许可。

署名可以照抄这一行：

```
"<preset 名>" by IAMMRGODIE, CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/), made with I Am Patch 0.1.0-alpha.1,
changes: <你改了什么>.
```

### demo 曲（CC BY 4.0）

可以用来听、转发、remix、取样，也可以商用；**需要署名**，但**没有 share-alike**——
你做的 remix 想用什么许可就用什么许可。

```
"i_am_dsp_demo" by IAMMRGODIE, CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).
```
