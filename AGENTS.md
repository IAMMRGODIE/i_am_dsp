# AGENTS.md — 给编码 agent 的工作说明

这是 `i_am_dsp` workspace：Rust DSP 库 + CLAP/VST3 包装 + 网页面板 + 49 个产品。
第一次改代码前读 [ARCHITECTURE.md](ARCHITECTURE.md)。本文件只写**怎么做**，
「为什么这样设计」在那边，不在两处各写一遍。

## 先读什么

- [README.MD](README.MD) — 面向用户，含构建与协议。
- [ARCHITECTURE.md](ARCHITECTURE.md) — 分层、线程模型、参数链路、不变量。
- 仓库根目录之上的设计稿（`../patcher-design.md`、`../multipass-rack-design.md`、
  `../patch-bridge-design.md`、`../bundle-ui-ux-design.md`、`../bpm-sync-research.md`）：
  写的是方案，读之前先确认是否已落地（`patch-bridge-design.md` 的 M0–M4 已落地）。
- [`skills/patch-bridge/SKILL.md`](skills/patch-bridge/SKILL.md) — 用 HTTP API 驱动 patcher 的用法；
  路由与语法以实例的 `GET /api` 为准。

## 命令

```bash
cargo build                    # 默认 features：string + layout
cargo test                     # 全 workspace，约 700 个测试
cargo test -p i_am_dsp parameters_derive          # 单 crate / 单个测试
cargo clippy --all-targets     # 仓库要求零警告，交付前必须清
cargo fmt                      # rustfmt.toml 配置了 hard_tabs
cargo bundle -p i_am_effects_bundle --features vst3   # 打包，细节见 ARCHITECTURE §6.6
cargo build --release -p i_am_bridge --bin i_am_broker   # broker：不是插件，bundler 不碰它
cargo run -p i_am_dsp --features standalone           # egui + cpal 实时 demo
node tools/preview/preview.mjs cards          # 前端预览，见「验证前端」
npm run lint                   # 页面脚本按各 crate 的 concat! 拼好再检查，见「验证前端」
```

- 没有 CI：「跑过测试 + clippy 干净」就是本仓库的验证标准。
- feature 组合也要过：`cargo check --workspace --all-features --all-targets` 与
  `cargo clippy --workspace --all-features` 必须干净。但 `cargo test --workspace --all-features`
  链接不过（`vst3` 把 clap-wrapper 的静态库带进测试这类非 cdylib 二进制，缺 `clap_entry` 数据符号）；
  测默认 features，打包测 `cargo bundle`。
- `Cargo.lock` 被 gitignore（例外：`i_am_plugin/tests/set_library/Cargo.lock`）；`tools/` 下的 Python 是校准脚本，不参与构建。
- `npm run lint` 只查页面脚本，不是构建的一部分：它要一份 `node_modules/`（`npm install` 一次），这是仓库唯一的 JS 依赖。

## 代码地图

| 目录 | 改什么来这里 |
| --- | --- |
| `i_am_dsp/src/lib.rs` | `Effect` / `Generator` / `ProcessContext` / `NoteEvent` |
| `i_am_dsp/src/processor.rs` | `Processor` / `Message` / `GeneratorEffect` 适配器 |
| `i_am_dsp/src/parameters/` | 参数值、`ParamMap`、稳定 id、布局元数据 |
| `i_am_dsp/src/effects/`、`generators/`、`tools/` | DSP 本体与可复用工具 |
| `i_am_plugin/src/` | 宿主包装、线程、params/state/latency/gui 扩展、`Editor` 接缝 |
| `i_am_web_gui/src/` | `Faceplate`、路由、IPC、`Scope`、`web_plugin!` |
| `i_am_effects/`、`i_am_synths/` | 产品注册与面板选项 |
| `i_am_patch/`、`i_am_patch_product/` | 图模型、编译、块引擎、patcher 页面 |
| `i_am_rack/` | Multipass：分频、模块、调制矩阵、页面 |
| `i_am_string/` | 物理建模弦（只依赖 `wide`，不依赖 `i_am_dsp`） |
| `i_am_bridge/` | broker、出站桥、agent 协议 |
| `*_bundle/` | 只放 `export_plugin!`，不放实现 |
| `i_am_bundler/` | `.clap` / `.vst3` 打包 |

## 约定

### 语言与注释

- 代码、注释、doc comment、提交信息：**英文**；README / 设计稿 / ARCHITECTURE：**中文**。
- 注释解释**为什么**，不复述代码；保持「解释一个决定为什么是对的」这个声音。
- 公共项必须有 doc comment（`i_am_dsp`、`i_am_string` 开了 `#![warn(missing_docs)]`）；
  `unsafe` 块前写 `// SAFETY:`，照 `i_am_plugin` 的写法。

### 格式与提交

- 缩进用 **tab**（`rustfmt.toml`），edition 2024。
- 提交信息：`<area>: <一句小写的陈述句>`，如 `patch: a port takes one wire`。它描述「改完之后什么是真的」，
  不是「我做了什么」，句尾不加句号。
- 不顺手格式化无关文件；不新增依赖，除非现有依赖真的做不到。

### 测试

- 单元测试与实现同文件；拆成目录的模块放同目录的 `tests.rs`（`effects/delay/tests.rs`）；
  跨模块测试放 `src/tests.rs` 或 `src/tests/`；集成测试放各 crate 的 `tests/`。
- 页面路由测试在 `i_am_rack/src/tests/` 与 `i_am_web_gui`：新增路由照抄它们的请求/响应辅助函数。
- 音频断言用确定性输入，有阈值的测试写明为什么是这个阈值。

## 硬性约束（违反会静默坏掉宿主里的工程）

完整推理见 ARCHITECTURE §9，这里是清单：

1. **`ParamMap` 与插件同寿**：采样率变化只重建 DSP，绝不重建参数表。
2. **稳定 host id 永不改变**：新参数追加或 `#[id(stable = N)]` 钉死；31 位以内、不等于 `u32::MAX`。
3. **音频线程**：不分配、不加锁、不做 I/O、不写日志；跨线程只用原子、环形缓冲、预分配通道。
4. **跨线程共享状态必须内部可变**：音频线程持 `&mut P` 时主线程仍能拿 `&P`。
5. **界面改参数直接写 `ParamMap` 原子**，不走消息通道；消息只承载动作。
6. **一个可加载库一个 `clap_entry`**：实现放普通 crate，入口放 `*_bundle`。
7. **构造时不知道采样率**（占位 44.1 kHz）；依赖采样率的系数在 `on_activate` 重建。
8. **`Value::Serialized` 是存档通道**（`rack_state`、`patch`），不是可编辑参数。

## 验证前端

只有一个入口，资源每次启动都从源码重建：

```bash
node tools/preview/preview.mjs cards          # 卡片/英雄区画廊（默认）
node tools/preview/preview.mjs product gain   # 单个产品的真实面板
node tools/preview/preview.mjs rack           # I Am Multipass 页面
node tools/preview/preview.mjs patch          # patcher 的实时编辑器
```

`--port` 换端口（默认 8950），`--dir`、`--no-build` 见脚本。静态模式下 scope/meter 会 404，页面自行降级，
不妨碍看布局。`.ui-preview/serve.js` 是旧入口，仍可用。

### 页面脚本的检查

页面脚本按段拆开，只有拼起来才是一个程序：任何单个文件都 `node --check` 不过（括号由下一段闭合）。

```bash
npm install                    # 一次，装 eslint
npm run lint                   # 全部 bundle
node tools/lint/pages.mjs rack # 只查 crate 或名字匹配的那些
```

`tools/lint/pages.mjs` 从各 crate 的 `concat!(include_str!(…))` 读出顺序（`i_am_web_gui` 的 `SCRIPT`/`CARD_SCRIPT`、
`i_am_patch::PAGE_JS`、`i_am_rack::PAGE_JS`），按那个顺序拼成 bundle 交给 eslint，再把位置折回**原来的文件和行号**。
规则只查正确性：未定义的名字、被后来的同名函数顶掉的函数（`page/no-duplicate-function`）、没人读的变量；
决定吞掉的异常必须叫 `ignore`——名字就是那句注释，`catch (error) {}` 会被告知改名。
格式化不查——JavaScript 和 Rust 一样由人排。有 error 时退出码 1，只有 warning 时算过。加页面文件之后跑一次。

## 常见改动怎么下手

### 加一个效果器

1. DSP：`i_am_dsp/src/effects/<name>.rs` 实现 `Effect<2>` + `#[derive(Parameters)]`。
2. 包装：`i_am_effects/src/lib.rs` 加一行 `web_plugin!(…)`。
3. 参数上写 `#[layout(group, order, widget, size)]`、`#[unit]`、`#[default]`；面板由元数据生成，
   **不要**在页面里硬编码位置。
4. 导出：加进 `i_am_effects` 的 `export_all!` 列表（`src/lib.rs` 末尾）；bundle crate 只调它。

### 加一个合成器

同上，但实现 `Generator<2>`，产品体走 `i_am_synths` 的 `play_synth`（旁通=静音、scope 记录输出），
注册到 `i_am_synths_bundle`。转发用 `synth_product!`；`set_parameter` 有自定义逻辑时（鼓机写 kit 旋钮）用
`synth_processor!`。预设类参数在编辑器的 command 钩子里处理，不要混进通用 `id=value` 解析。

### 加一个 rack 模块

`i_am_rack/src/module.rs` 的 `ModuleKind` 加变体 + 实现；卡片在 `i_am_rack/src/page/`；
在 `i_am_rack/src/tests/modules.rs` 补一条「加到信号链后输出符合预期」。

### 加一个 patcher 节点

`i_am_patch/src/nodes/`（按族分模块，`mod.rs` 的 `make_with` 是唯一分发点）用稳定字符串 id 注册
（不要用枚举序号），在 `graph/mod.rs` 的目录里声明端口；要画卡片的再动 `i_am_patch/src/page/`。

### 动页面

页面 JS 是**按固定顺序拼接**的一个 IIFE：新增文件必须同时改 `i_am_web_gui/src/lib.rs` 的 `SCRIPT`
（或产品的 `PAGE_JS`：`i_am_rack::PAGE_JS`、`i_am_patch::PAGE_JS`）里的 `concat!` 顺序。
`card.css` / `card.js` 是共享资产，改之前确认所有产品都还能看。

## 容易踩的坑

- **序列化参数不能从页面写**：`Value::Serialized` 在 `ParamMap` 里是 `AtomicValue::Nothing`，
  `set(…, SetValue::Serialized(…))` 返回 false 且什么都不发生。素材走 `Arc<Mutex<…>>` 槽交给音频线程，
  存档时再拷进参数（见 `I Am Modal` 的 `TableSlot`）。
- **hero 里不要画文字和圆点**：`heroSvg` 用 `preserveAspectRatio="none"`，`<text>` 会被非等比拉伸、`<circle>` 变椭圆。
  带文字用 `heroSvgMeet`/`heroSvgMeter`，标签用 `heroLabel`，点用 `.hero-pip`/`.hero-dot`，坐标按百分比。
  手势只有一份：`registerHeroBehaviour`，别在产品页另写（EQ 曾经因此让同一次拖动落到不同频率）。
  可编辑 hero 要按 `data-hero` 打开 `pointer-events:auto`（`kit.css` 默认关着），改完产品页和卡片都要真拖一次。
- **页面自己画 hero 走 `card.repaintHero`**：卡片控件一动会重画 hero，必须走它会保留页面画的曲线；
  页面也别把手画曲线写回节点（`node.points = preset(...)`），否则每次轮询都对不上。
- **hero 上能改 hero 自身的按钮必须强制重绘**：`updateHeroes()` 会跳过「指针停在 `.hero-actions` 上」的 hero，
  而 kick/snare 那类按钮改的是本地状态、轮询看不出来——重绘要带 `markDirty(true)`，指针离开时再补一次。
- **live edit 要改到「下一个 voice 的模板」**：`Poly` 每弹一个音从 `voice_graph` 新建引擎，只改 `outer` 和活着的
  voices 会让下一个音带旧参数（听起来像参数跳回去），而重建又会"修好"它。照 `Poly::set_param` 三处一起改。
- **参数平滑只在包装层**（`i_am_plugin/src/smoothing.rs`）：哪些参数要摊由参数自己说（`#[smooth(ms = ..)]`，
  或者 `widget = knob|slider` 的默认），DSP 里别再补一套；开关/波形选择不要写进去。
- **别的平台**：Windows/Linux 跑过（Linux 是 WSL2 + WSLg 的 Kali，要 `GDK_BACKEND=x11`），macOS 只是代码齐全。
  Linux 的页面事件循环靠宿主的 `clap_plugin_timer`，没有 timer 的宿主只画一帧。WebView2 需要可写 profile
  （默认 `%LOCALAPPDATA%\i_am_plugin_wry\WebView2-v2`，打不开看 `%TEMP%\i_am_plugin_wry\last-error.log`）。
- **`I Am Multipass` 直接 `export_plugin!(Rack)`** 且是 cdylib；改 `i_am_effects` 时它会一起链接，别把 `clap_entry` 带进来。
  别同步上游覆盖 `vendor/wry`（那是绕窗口类全局注册的补丁）。

## 交付前检查

- [ ] `cargo clippy --all-targets` 对改动过的 crate 零警告
- [ ] `cargo test -p <改动的 crate>` 通过（动了共享层就跑全量）
- [ ] 新增公共项有 doc comment；没有重排/改变已有参数 id
- [ ] 音频路径没有新增分配、锁、I/O、日志
- [ ] 页面脚本改了：`npm run lint` 零 error
- [ ] 产品有增减时产品 crate 的 `export_all!` 已同步，`cargo bundle` 仍能打包
- [ ] 结构变了就同步 [ARCHITECTURE.md](ARCHITECTURE.md)
