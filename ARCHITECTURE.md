# i_am_dsp — 架构文档

> 状态：14 个 crate；CLAP 与 VST3（经 `clap-wrapper`）；界面是网页面板（Windows 走 WebView2、Linux 走
> WebKitGTK、macOS 走 WKWebView）。可加载产品：`I Am Effects Web`、`I Am Synths`、`I Am Patch`。
>
> 本文描述代码**现在是什么样**（不写行数/测试数——它们每次提交都在变）。要做什么见根目录的
> `patcher-design.md`、`multipass-rack-design.md`、`bundle-ui-ux-design.md`、`bpm-sync-research.md`、
> `drummer-roadmap.md`、`patch-bridge-design.md`。

## 目录

| 节 | 内容 |
| --- | --- |
| 0 | 一句话：它是什么 |
| 1 | 目标与非目标 |
| 2 | workspace 全景：crate 表、依赖方向、为什么有 bundle |
| 3 | 核心模型：处理形态、参数五层、稳定 id、时间、平滑 |
| 4 | 宿主层 `i_am_plugin`：`Plugin` trait、线程、Editor 接缝、导出 |
| 5 | 界面层 `i_am_web_gui`：元数据即布局、路由与 IPC、`web_plugin!` |
| 6 | 产品层：effects、synths、patch、string、打包 |
| 7 | DSP 清单 |
| 8 | 构建、测试与调试（命令见 `AGENTS.md`） |
| 9 | 不变量（改代码前先读） |
| 10 | 已知边界与待办 |

## 0. 一句话

一套自研的 Rust 音频 DSP 库 + CLAP/VST3 插件包装 + 「参数元数据即界面」的网页面板；
同一套积木拼出 49 个产品：38 个效果器、9 个合成器、2 个 patcher。

分层只有一条主线：

```
DSP 对象（Effect / Generator）
      ↑ 参数（Parameters / ParamMap）
音频逻辑（Processor：无界面、无宿主）
      ↑ 宿主协议（CLAP/VST3）
插件包装（i_am_plugin：线程、状态、参数扩展、Editor 接缝）
      ↑ 窗口与页面
界面（i_am_web_gui：元数据→JSON→网页）
      ↑ 产品配方（web_plugin! / 自定义 page）
产品（i_am_effects / i_am_synths / i_am_patch）
```

## 1. 目标与非目标

**目标**

- 在 Rust 里写插件像写普通库：实现 `Effect`/`Generator` + `#[derive(Parameters)]`，其余（CLAP、状态、
  参数表、界面布局、打包）由框架承担。
- 同一个 DSP 对象既能被插件包装，也能被 standalone demo、被测试、被别的产品（patcher）复用。
- 参数元数据是界面的唯一来源：改一个参数的 `#[layout]`，网页上的位置、控件、单位随之改变，不写第二份布局。

**非目标（当前）**

- 不做 DAW，不做插件管理器；standalone 只是开发用的 egui demo（`real_time_demo`）。
- 不做 SIMD（`wide` 已引入但只在局部用）、不做动态音频端口、不做 AU 的打包验证。
- 不追求 API 稳定：README 明确写了随时可能有破坏性改动。

## 2. workspace 全景

### 2.1 crate 表

| crate | 职责 | 关键入口 |
| --- | --- | --- |
| `i_am_dsp_derive` | `#[derive(Parameters)]` 过程宏 | `i_am_dsp_derive/src/lib.rs` |
| `i_am_string` | 物理建模弦（拨/击/弓），波导与模态两种弦核 | `i_am_string/src/lib.rs` |
| `i_am_dsp` | DSP 核心：`Effect`/`Generator`/`Processor`、参数、时间线、效果与音源库、工具 | `i_am_dsp/src/lib.rs` |
| `i_am_plugin` | CLAP/VST3 包装、线程模型、宿主扩展、Editor 接缝、WebView 后端 | `i_am_plugin/src/lib.rs` |
| `i_am_web_gui` | 网页面板：faceplate、JSON 路由、IPC、Scope 遥测 | `i_am_web_gui/src/lib.rs` |
| `i_am_effects` / `i_am_synths` | 38 个效果器、9 个合成器 | 各自的 `src/lib.rs` |
| `i_am_patch` | DAG 图模型、编译、块引擎、复音、调制源、行文本格式 | `i_am_patch/src/lib.rs` |
| `i_am_patch_product` | patcher 的两个产品（effect + generator）与页面路由 | `i_am_patch_product/src/patcher.rs` |
| `i_am_bridge` | broker、出站桥、agent 协议 | `i_am_bridge/src/lib.rs` |
| `*_bundle` | 3 个 `clap_entry` 入口，只做导出 | 同名 `lib.rs` |
| `i_am_bundler` | `cargo bundle`：把 dylib 变成 `.clap` / `.vst3` | `i_am_bundler/src/main.rs` |

### 2.2 依赖方向

```
            i_am_dsp_derive          i_am_string
                   │                     │ (feature "string")
                   └──────────┬──────────┘
                              ▼
                        ┌───────────┐
                        │ i_am_dsp  │  DSP 核心
                        └─────┬─────┘
                              ▼
                       ┌──────────────┐
                       │ i_am_plugin  │  CLAP/VST3 + 线程 + Editor 接缝
                       └───┬──────┬───┘
                           │      │
                     ┌─────▼──┐   │
                     │i_am_   │   │
                     │web_gui │◄──┼──────────────┐
                     └───┬────┘   │              │
                  ┌──────┴───────┐ │              │
                  ▼              ▼ │              ▼
            i_am_effects    i_am_synths      i_am_patch
                  │              │                │  (节点里嵌入 effects + synths)
                  └──────┬───────┘                │
                         ▼                        ▼
                   i_am_patch_product
                         │  (也直接复用 effects)
                         ▼
              *_bundle（只有 export_plugin! 与 clap_entry）
```

### 2.3 为什么有 `*_bundle`

`clap_entry` 是**全局符号**，一个库里只能有一个，否则两个插件链接到一起就冲突。所以产品本体放在
`i_am_effects` / `i_am_synths` / `i_am_patch_product`（patcher 之类的插件能复用同一份实现），可加载入口单独放
一个 `crate-type = ["cdylib"]` 的 bundle crate：它只有一行 `i_am_effects::export_all!()`，插件清单住在产品
crate 里（加一个产品只改一处），由 `i_am_bundler` 按 `[package.metadata.i_am_dsp]`（name / vendor / id）打包。

  为什么清单不能直接放进产品 crate 再靠 `--features export` 打开：`vst3` 是**依赖特性**，`cargo build -p
  某个产品 --features vst3` 会让整张图里的 `i_am_plugin` 都带 `vst3`，而 clap-wrapper 的 `fsutil.o` 无条件
  引用 `clap_entry`——产品 crate 一旦有 cdylib 目标，它也必须导出，否则链接就断；而真导出又会和 bundle 里的 `clap_entry` 撞车。crate-type 不能按 feature 切换，所以那道边界只能是一个单独的 crate。

## 3. 核心模型（`i_am_dsp`）

### 3.1 三种处理形态

| trait | 方向 | 用在 |
| --- | --- | --- |
| `Effect<CHANNELS>` | 原地改写输入缓冲（`other` 是侧链） | 效果器、patcher 节点 |
| `Generator<CHANNELS>` | 每样本产出一个 frame | 合成器、采样器、鼓机 |
| `Processor` | **固定立体声** `[f32; 2]` 的宿主边界 | 插件产品 |

- `Effect` 的附件钩子：`delay()`、`allowed_notes()`（autotune 音名遮罩）、`gain_reduction()`、`band_meters()`、
  `clear_tail()`（PANIC 清尾巴）。`GeneratorEffect<G>` 是唯一的适配器——参数、音符、tempo 原样转发，只换缓冲方向。
- `Processor` 故意只有双声道 + 一个 `Message` 类型：界面不碰 DSP，只通过 `ParamMap` 原子和 `on_message` 交流。
- `Vec<T>` / `Vec<Box<dyn Effect>>` 实现链式 `Effect`，标识符自动加 `"{i}."` 前缀。

### 3.2 参数系统：五层结构

```
#[derive(Parameters)]  struct Foo { #[range(..)] cutoff: f32 }   ← 宏生成 get/set
        │ get_parameters()
        ▼
Value::Float { value, range, logarithmic }          ← 一次性的「带范围快照」
        │ to_atomic_value()
        ▼
AtomicValue::Float { AtomicF32, range, …, changed }  ← 跨线程共享值
        │ ParamMap::build()
        ▼
ParamMap { Arc<Vec<Arc<AtomicValue>>>, BiMap<String,usize>, stable_ids, metas }
        │
        ▼
Paramed { value: T, params: ParamMap }              ← 「DSP 对象 + 它的参数表」
```

- `Paramed<T>` 在每次 `process`/`generate` 开头把表里变了的参数同步进 `T`：**块首**（`sample_offset() == 0`）
  全量扫一次，**块内每采样**只读 `ParamMap::writes()` 写计数，没人写过就什么都不做（O(1)）。
  不能用 `changed` 标志当判据——那是「界面向宿主上报」的标志，宿主写值时会把它清掉；也不能在这里清它，
  块尾的 `events::sync_params` 要靠它上报。也不能拿「上次写进 T 的值」比：包装层是按单样本调 `process` 的，
  那就是每采样 O(参数数) 的原子读（实测空闲合成器 1.1%、空闲 patcher 3.2% 的核）。
  绕过表直接写原子不会通告，最迟在下一个块首被读到——界面上的开关晚一个块（10 ms）看不见，这是有意的。
- 标识符是唯一真相：字段名（或元组位置）→ 可选 `#[id(prefix/name)]` → 嵌套用点号（`sub.a`）。
- `Value` 五种：`Float` / `Int` / `Bool` / `Serialized` / `Nothing`。**`Serialized` 是保留通道**（宿主当不可编辑 blob
  存档，patcher 的 `patch` 靠它）。字节在存档里是**一个 CBOR 字节串**，不是「一字节一整数」
  （派生 serde 的 `Vec<u8>` 是序列：28 MB 的音频会长成 55 MB）；字节是**共享**的 `Arc`，保存只拷指针
  （30 秒音频 11.4 ms → 5.6 ms）。旧工程那种逐字节形状仍读得进，写出去只有字节串。
- 元数据 `ParameterMeta`：默认值、`Unit`（ms/Hz/beats/s/dB/% …，`format` 会把 0.5 渲染成 `1/8` 也能反解）、
  `ParamLayout`（group/order/widget/size/bipolar/step/hero）。

### 3.3 稳定参数 id

```
identifier --FNV-1a(salt)--> 32bit --avalanche--> & 0x7FFF_FFFF --> host id
```

- id 由 **identifier 派生**，不由位置：插入/删除/重排字段不会改别的参数的 id（CLAP 要求 id 永不改变）。
- 31 位是为了 VST3：Steinberg 占最高位，`clap-wrapper` 会剥掉它，超出的 id 在 VST3 里会指向别的参数。
- 冲突用 salt 重算，不做别名；已发布、曾经用位置 id 的插件用 `StableIdScheme::Position` 复现旧 id。

### 3.4 时间与传输

- `ProcessInfos` 每块由包装层填：速率、`playing`、tempo、`position_beats`、拍号、时间。`position_beats` 是
  **样本精确**的（每样本推进，宿主报传输变化时重新锚定），seek/回绕不累积漂移。
- **宿主可以完全不给传输事件**，这时仍要报告真实采样率（`ClapContext` 用 `activate` 的速率兜底）：包络、鼓机、
  弦的引擎每样本拿它当除数，读到 0 就是 NaN——听起来像静音，很容易被当成「没触发」。
- `BeatClock` 存锚点 `(absolute_sample, beats, tempo, tempo_inc)`，`advance_to` 用绝对样本插值，能处理 tempo 渐变。
- 每个效果自己决定是否跟 BPM（`synced_time.rs` 把「拍」与「毫秒」互转）。

### 3.5 参数表的所有权

```
PluginMain::new()  ── param_map = processor.param_map() ──► 宿主参数扩展 / 网页 / save
        │  同一组 Arc<AtomicValue>
        ▼
音频线程 process(): Paramed::sync_params()  ──读──> DSP 对象
```

**不变量**：这张表从创建到销毁必须是同一张。采样率变化时重建的是 `Paramed` 里的 DSP（`EffectProcessor::activate`），
表本身不动——否则宿主的自动化会写进一张没人读的新表。

### 3.6 块间参数平滑（feature `smoothing`）

VST3 经 `clap-wrapper` 送进来的自动化**每块只有最后一个点**，台阶落在 gain 或截止频率上就是咔哒声。规避放在包装层
（`i_am_plugin/src/smoothing.rs`），DSP 不知情：

- **参数自己说要不要摊**：`#[smooth(ms = 20.0)]` 写在参数上，或者声明 `#[layout(widget = knob|slider)]`——
  derive 生成的 `Parameters::smoothed()` 就是那张表（`Smoothed { identifier, time_ms }`，默认 `DEFAULT_SMOOTH_MS = 5`）。
  `widget = choice`、整数和 bool 默认不进表；显式 `#[smooth]` 写在非 float 字段上是编译错误，`#[smooth(off)]` 明确关掉。
  `web_plugin!` / `synth_product!` 把产品里那张表转给包装层，产品不重复写标识符；`#[sub_param]` 的内层参数由内层
  自己声明（dotted id 只有内层知道），父层不合并。只在开了 feature 时生效。
- 每样本、在本块的参数事件**之后**、DSP 读参数**之前**读一次原子值：与上次写下的不同就说明有人写了新目标，于是在
  N 个样本里线性走过去（N 只由时长和采样率算：20 ms @ 48k = 960）。放在这个位置，是因为 VST3 的目标正是在块首
  写进来的：早一步看不到，晚一步 DSP 已读到跳变。
- 它写回 `AtomicF32`、**不碰 changed 标志**（否则宿主自动化会被回灌成每样本一个事件），并且因为绕过 `ParamMap::set`，
  每走一步都要 `touch()` 一下写计数——块内同步只认那个计数，不通告斜坡上的值就到不了 DSP。
- 代价是那个参数最多滞后一个 ramp 时长，所以只点名连续参数（开关写进去会像卡顿）；`reset()` 直接对齐目标。

## 4. 宿主层：`i_am_plugin`

### 4.1 `Plugin` trait

`Processor` + 宿主要知道的一切：`DESCRIPTOR`（id/name/vendor/version/tags）、静态音频与 MIDI 端口、`HAS_GUI`、
`new()`、`param_map()`、`sync_params()`、`editor()`、`on_activate(rate)`、`on_reset`/`on_start_processing`/
`on_stop_processing`、`reports_latency_changes()`。两个要点：`new()` **不带采样率**（宿主先要插件、后说速率，
所以 DSP 用占位 44.1 kHz 构造、`on_activate` 重建）；`HAS_GUI` 是常量（宿主在创建编辑器之前就要知道）。

### 4.2 线程模型

```
宿主主线程                           音频线程
│ PluginMain<P>                     │ AudioProcessor<'a, P>
│  Pin<Box<P>>  ────────────────────┼─► processor: usize（裸地址）
│  param_map: ParamMap              │   clock / samples_processed
│  editor: Option<Editor>           │   event 通道 / latency 发布器
│  message_receivers / LatencyWatch │
└── on_main_thread(): 收 GUI 消息 → P::on_message(&self)
    Editor<P>（WebView）：宿主给的 HWND / X11 / NSView
```

- 音频线程用 `&mut P` 时主线程仍可拿 `&P`（`on_message`、`delay`、载入状态）。两者重叠，所以**跨线程共享的状态
  只能是原子或内部可变**——写产品时最容易踩的一条。
- GUI 消息不直接进 DSP：页面 → channel → `on_main_thread` → `P::on_message`。参数**不走**这条路：页面直接写
  `ParamMap` 原子，音频线程下个块自己读。
- WebView2 创建时会泵宿主的消息循环，可能重入 `show`/`hide`/`destroy`（`opening` 等标志把它们排成待办，防止开出
  第二个编辑器）；GTK 反过来，要别人泵它的（`Editor::pump`，从宿主 GUI timer 调）。

### 4.3 空闲块

宿主每块都调 `process`，哪怕已经没声音。包装层在块入口问三件事：有没有能叫醒 DSP 的事件（音符/参数/调制/MIDI；
传输事件不算，它只动时钟）、输入与侧链是否全零、`Processor::is_idle()` 是否说没有声部。三条都成立就**不进采样循环**，
输出清零、时钟照常推进、块尾上报与延迟发布照旧（48k/512 帧下空闲 `I Am Additive` 从 29 µs/块降到 0.85 µs）。

- **这是承诺不是提示**：默认 `false`，因为错的 yes 是尾巴被剪掉、错的 no 只是多花时间。现在报 idle 的有 `Adsr`、
  鼓机、弦（输出连续 100 ms 低于 `1e-5`——共鸣比声部长寿）、无状态线性的 gain/stereo 控制；**带尾巴的效果器、
  patcher、Fitted 都还不报**。
- 跳过的块返回 `ContinueIfNotQuiet`（懂这个标志的宿主可以不调我们）。**不用 `Sleep`**：那等于把一次触发寄托在
  宿主愿意唤醒一个停放的插件上。
- **页面开着就不跳过**（`ui_open`）：页面是唯一需要喂图像的消费者。也正因为跳过，空闲时 scope 与表头不刷新——
  那是预期行为。

### 4.4 Editor 接缝

GUI 工具包整个在 `Editor` trait 后面（`open` / `show` / `hide` / `close` / `set_parent` / `set_scale_factor` /
`set_size` / `pump`）。`EditorContext` 里只有跨工具包的东西：`ParentWindow`（`raw-window-handle` 裸句柄）、逻辑尺寸、
缩放、标题、可缩放、`Sender<P::Message>`。`i_am_plugin::wry` 是唯一实现，按平台分三个后端：

| 平台 | 引擎 | 窗口 | 谁泵事件循环 |
| --- | --- | --- | --- |
| Windows | WebView2 | 自建子 HWND，宿主窗口是父窗口 | 宿主的消息循环（我们挂 Win32 timer 跟尺寸） |
| Linux | WebKitGTK | 嵌进宿主 X11 窗口（Wayland 不支持嵌入） | 我们，从宿主 GUI timer 调 `Editor::pump` |
| macOS | WKWebView | 宿主 `NSView` 的 subview | 宿主的 NSApplication |

Windows 与 Linux 都在真机上跑过（Linux 是 WSL2 + WSLg 的 Kali）；macOS 代码齐全但**没有真机验证**；其余平台是报错 stub。

### 4.5 宿主扩展

| 扩展 | 要点 |
| --- | --- |
| params | 稳定 id；CLAP 没有 log 标志，所以对数参数对宿主呈现为 0..1，跨境范围用 symlog |
| state | `to_binary(Vec<Parameter>)`（ciborium）；`Serialized` 的字节写成一个字节串，载入时交回 `set_parameter` |
| latency | 音频线程发布 → 主线程 `host_latency.changed()`（clack 未覆盖，经 `clap-sys` 取函数指针） |
| gui / timer | 全部转发给 `Editor`；有 timer 时跟窗口尺寸，Linux 上还负责推进 GTK 循环 |

### 4.6 导出与 `EffectProcessor`

- `export_plugin!(MyPlugin)` → `clap_entry`；开 `vst3` 时再导出 `GetPluginFactory`/`InitDll`/`ExitDll`。多插件用
  `PluginSetSource` + `SetEntry` + `SetFactory`。AU 只导符号，打包未验证。
- 绝大多数效果产品用 `EffectProcessor::new(|rate| MyEffect::new(rate))`：构造按占位速率建 DSP，`activate` 时换掉
  `Paramed.value` 并 `sync_params`，参数表保持同一张；`with_build` 允许捕获要重建后重新接上的状态（如已加载的 IR）。

## 5. 界面层：`i_am_web_gui`

### 5.1 元数据即布局

`Faceplate` 描述产品身份与页面组织：`title`/`accent`/`size`、`mode`（页眉上的模式开关）、`visible`（每个模式显示
哪些参数）、`header`、`switches`（成对互斥，如「毫秒/拍」）、`pages`（标签页 → section 列表）、`hidden`（宿主可见、
页面不画）、`no_hero`、`script`/`clear`。section 名、控件类型、大小全部来自参数的 `#[layout(...)]`——页面从不猜位置。

### 5.2 路由与 IPC

自定义协议：`GET /face`（控件/布局/模式/身份）、`/state`（值 + bypass）、`/scope` `/stereo`（无锁环形缓冲的 f32 二进制）、
`/note` `/allowed` `/meter`、以及页面资产 `/kit.css` `/kit.js` `/card.css` `/card.js`；产品另有 `/clear` `/script`
`/patch` `/catalog` 之类。写回走 `window.ipc.postMessage`：`"cutoff=800"` 按 Value 类型解析后写进同一个
`ParamMap` 原子；`"__bypass=1"` 写插件状态；其余给产品的 command 钩子，再不行变成 `Message`。

### 5.3 Scope（遥测）

音频线程写、页面读，全程无锁：8192 帧容量、页面读 4096；写索引 Release 发布、Acquire 读，所以看到新索引就一定能看到
之前的样本。`Channels::None/Mono/Stereo` 决定分配哪些环——几十个节点的 patch 里，没人看的不分配。

### 5.4 `web_plugin!`：产品配方

```rust
web_plugin!(GainWeb, GainDsp, |_| GainDsp::new(1.0),
            "iamdsp.effects.gain.web", "I Am Gain", (360.0, 230.0), "#35c77a");
```

宏生成 `EffectProcessor` + bypass 原子 + `Scope` + `clear` 标志、`Parameters` 转发、`Processor`（旁通=干声、scope 记录
输入/输出/侧链、处理音符）与 `Plugin`（`DESCRIPTOR`、`window_options`、`param_map`、`on_activate`、`editor`）。可选参数
`mode`/`visible`/`header`/`switches`/`pages`/`hidden`/`ports`/`midi`/`tags`/`telemetry`/`clear`。`window_options(size, title)`
给出 0.85 缩放、两轴可缩放的窗口（15 个产品共用；patcher 版面不同，自己给尺寸）。

### 5.5 一份描述，两个页面壳

产品页（`page/kit/*`）与卡片页（`page/card/*`）不是两套 UI，共享三层：**描述**（`Faceplate` + `#[layout]` → `face_json`，
patch 的节点目录读的是同一份 sections/pages/heroes）、**控件**（`IAmCard.controlHandle/switchHandle/choiceHandle/
`sliderHandle`，没有第二套旋钮；`#[layout(hint = "…")]` 变成控件的 tooltip）、**hero**（`IAmCard.hero(kind, values,
context)`；产品页只负责把 live 数据放进 context）。卡片布局也共享：`IAmCard.faceCard(...)` 把 face 画成一张卡，
patch 的产品卡就是它加节点 chrome。

- **曲线的点按曲率分配**（`sources.js` 的 `curvePath` / `adaptiveLine`）：固定每段 N 步在两个方向都错——长段大 bend 露折角，
  直段浪费点。现在逐段二分到弦与曲线的偏差小于 0.4 px 为止，上限 320 点、最小间距 1.5 px。一段直的是 2 个点
  （以前 15 个），bend 6 的 284 px 段是 12 个点、最大偏差 0.36 px（以前 15 个点、0.72 px）。控制点处的折角保留：
  引擎的曲线就是分段指数，在那里本来就不光滑。
- **hero 上的手势只有一份**：`hero-behaviour.js` 的 `registerHeroBehaviour`，页面只回答「这个控制现在是多少、改它发到
  哪」（`value`/`set`）。EQ 曾经在产品页另写一份拖动、把整幅 hero 归一到 0..1（卡片按绘图区内边距归一），同一次指针
  落到不同的频率——那份实现已删。新加手势先看这里有没有。
- **频谱画的是斜的**：`bandsPath` 给每段加 `3 dB × log2(f / 1 kHz)`（20 Hz −17 dB、1 kHz 0、20 kHz +13 dB）。数值仍是
  原始 dBFS，只有画法倾斜——音乐本身约 1/f，不倾斜则一屏高度大半花在低频上；+3 dB/oct 让粉噪显示成平线。
- **边界**：产品页的 `.face` 壳与页面级交互（sampler 拖放/切片、IR 淡入淡出、wavetable、kick/snare 编辑器、脚本面板）
  留在 kit 里——patch 没有这些节点。要共享的是「描述 + 控件 + hero + 卡片布局语义」，不是「所有 DOM」。

## 6. 产品层

### 6.1 `i_am_effects`（38 个）

每个产品 = DSP 类型 + `web_plugin!`。DSP 本体在 `i_am_dsp::effects`（或本 crate 里的产品级实现），
`i_am_effects` 负责注册、faceplate 选项、以及需要页面配合的额外路由（IR 上传、Rhai 脚本）。

### 6.2 `i_am_synths`（9 个）

String / Fitted / Shapes / Additive / Spectrum / Script / Canvas / Drummer / Sampler。
与效果的差别：

- 没有音频输入，有音符输入；bypass 是静音而不是直通；scope 的输入永远是静音，画面画的是「做出来的声音」。
- 预设不是单个参数能表达的（选一个音色要同时改很多参数），所以编辑器在通用命令解析器之前先处理预设选择
  （`i_am_synths/src/lib.rs` 的 `play_synth`）。
- 参数表与音符播放的转发由 `synth_product!` 生成；只有鼓机的 `set_parameter` 要顺手写 kit 的旋钮，
  所以它用 `synth_processor!` 并保留自己的参数实现。

**Fitted（I Am Modal）** 是唯一表驱动的音源：`i_am_string::fitted` 的 `MODE` 表按音存一组衰减正弦
（每个分音带 prompt/tail 两段衰减、振幅和初相），播放就是把表查出来求和，不做弦模型。表有两个来源：
仓库自带的五张（由 `gentleman-modal/` 的 numpy 脚本拟合），或插件自己拟合（`i_am_string::fit` 是同一套流程
的 Rust 版：补零 FFT 找分音、解调测两段衰减、一次最小二乘定振幅相位；Gram 矩阵是阻尼正弦的几何级数，
有闭式解，所以是几百毫秒而不是几十秒），`/sample` 收下 WAV 就换成 Custom。

一个采样只提供自己那个音，其余键在播放时按对数音高派生（`derive`，导入时自动打开），所以单采样也能弹音阶；
`transpose`（-24..+24 半音）整体移调，用来修拟合时差一个八度的采样。

`legato` 打开时，按在另一个音上的音**接管**正在振动的那个声部：弦不停，只是被重新调音
（`Voice::retarget`），所以那才是真正的 portamento 而不是两个音叠在一起。分音之间的比例保持在建库那个音上——
真弦变长变短也只改变长度，不会变成另一根弦——口径上 Couple 模式连两段衰减和电平一起走过去。

滑音（`glide_time` + `glide_mode`）把「同一个音的部分挂在另一个音高上」这件事分成两种说法：
**Stretch** 只让分音频率跟着走，那正是手指沿弦滑动做的事——弦长变了、阻尼没变；**Couple** 让两段衰减和
电平也一起从起始音走到目标音，表里存着目标音附近的音时，音色才会随音高一起到达（单采样的表只有一种音色，
两种模式在那里等价）。音高是乘性的，所以每个振荡器的相位增量按 `RETUNE_INTERVAL`（16 样本）重算、状态不动，
滑音因此没有相位断点；被推过 Nyquist 的分音钉在 Nyquist 上而不是折回，一个停在顶上的分音听不见，别名听得见。

表**不走参数表**：`Value::Serialized` 在 `ParamMap` 里是 `AtomicValue::Nothing`，界面线程写不进去。
路由把表放进 `TableSlot`（与音频线程共享），乐器每弹一个音从槽里取；存档前 `sync_params` 再把槽
拷进 `imported` 参数，所以工程里仍然带着这张表。

### 6.3 `i_am_patch` + `i_am_patch_product`（2 个产品）

```
   Graph { nodes, edges }  →  Compile: 校验端口/拓扑排序/算延迟  →  Engine: 每次 BLOCK=64
   节点 kind 是稳定字符串 id                                    节点/缓冲/scope/相位
        ▲ context.events / transport                                   │
        └── Poly: 把 voice group 切成每个音符一份图，voice:out 汇总 ◄──┘
```

- 节点目录在 `nodes/`（按族分 `routing` `source` `product` `table` `oscillator` `adsr` `synth`）。两个产品的
  **默认图不一样**（`shared::demo()` / `demo_effect()`）：generator 走 `input:midi → voice:in → synth:additive →
  mod:filter → voice:out → out:audio`，effect 走 `input:audio → mod:filter → out:audio`。插在轨道上的效果器必须过
  音频——用乐器的默认图会忽略输入、只等一个宿主不会发的音符，用户看到的就是个不响的插件。卡片按**基宽**
  （260–820）留 80 间距（固定步长会把宽卡叠起来），页面打开时 `fitView(1)` 框住全图。
- **无头服务器就是产品的服务器**：`i_am_patch_serve [port] [--patch file] [--tempo BPM] [--connect host:port --token T --name N]`
  （从 checkout 跑：`cargo run -p i_am_patch_product --`）
  起 `web::route` 那一套（页面资源、`/catalog` `/patch` `/text` `/op`、全部素材槽），后台用 `Body` 按实时速率跑图，
  所以 `/scope` `/amp` `/pitch` 有数据；`tools/preview` 的 patch 模式也走它。
  - `GET /api` 是**给 agent 的索引**（路由表、op、文本语法），表在 `API_ROUTES`；
    `the_api_lists_what_the_page_uses` 保证「页面用到的每条路由都在表里」且「表里每条 GET 都有人答」。
  - **无头实例没有宿主传输**：`--tempo BPM` 给它一个起始速度，`GET|POST /transport`（`?tempo=120` 或 JSON
    `{"tempo":120}`）读/改它，后台 `Body` 每块用 `shared.tempo()` 调 `set_transport`；`/render` 也把它传给
    `Engine/Poly::render_graph_with`，否则同步包络离线渲染会退回自由毫秒。宿主里这条永远让位给 `infos.tempo`。
  - **页面的设置属于这台机器，不属于 patch**：`GET|POST /prefs`（`{"canvas_drag":"box|pan"}`、`{"snap":false}`）读写
    `~/.i_am_patch/prefs.json`（跟 broker 卡片同一目录）。`Prefs::read` 缺文件、坏文件、手改错一个键一律回默认——
    打不开的页面没法修自己；写用临时文件加改名，Windows 拒绝替换时就原地写。**这两项绝不能进 `Value::Serialized`**：
    那条通道跟着工程走，A 把左键改成平移会让 B 打开时画布变样。左键框选与左键平移两种约定本来就都成立
    （另一手势由一个修饰键给：平移档里 Ctrl/Shift 框选），所以它是一个开关而不是一次取舍，中键/空格在两档里都平移。
    `GET` 多带一个 `stored`：文件还没写过时，页面拿它把窗口里已有的 snap 写下去，否则默认值会悄悄盖掉用户关掉的吸附。
    卡片大小仍留在 `localStorage`（按图签名存，跨工程没有意义，见 `graphSignature`）。
  - **桥**（`i_am_bridge`）：实例**出站**连到用户起的 broker，broker 分配短 id 并转发 `web::route`——桥不是第二个 API，
    只是另一种传输。三道闸门：`online`（窗口开着）、`locked`（页面里点，**实例侧执行**，broker 挂了也不失效）、
    broker 的 `--mode`。凭证是**一组带名字的 grant**（`i_am_bridge/src/grants.rs`）：启动时给的 token 是 `admin`
    （full、不可撤销），`broker token add/list/revoke` 增删只读或可写的新 grant；broker 启动时还打印一个**一次性配对码**
    （十分钟、用掉即废），`broker pair <code> --name N [--scope read]` 拿它换一个 grant，避免把 64 位 token 粘进对话。
    只读 grant 在 broker 转发时按方法拦（GET 放行），这是便利而不是安全边界——真正的写闸门仍是 `--mode` 与 `locked`。
    agent 靠三道自述找到它：卡片 `~/.i_am_patch/bridge.json`、`list` 回复里的 `api`/`bridge` hint、
    每条 patch 的 `GET /api`。页面也能自己连：`{"connect": …}`/`{"disconnect": true}` 由 `route_linked` 处理
    （唯一带 `Arc<PatcherShared>` 的入口，所以 `route` 只借 `&PatcherShared`）；`route_as(…, Origin)` 是页面 `Page` /
    桥 `Agent` 的唯一分叉点，`/state` 因此报 `author` 与 `changes`——**revision 只在重建时动**，agent 拧参数是 live edit。
  - `GET /render?seconds=2&note=57` 把当前图**离线渲成 wav**，是 agent 唯一的耳朵：generator 图要给音符才响，
    effect 图没输入就是静音；有声部组的图必须走 `Poly::render_graph_with`（用单 `Engine` 会是静音）。
- **页面脚本是一个 IIFE，按段拆在 `i_am_patch/src/page/patch/`**，由 `PAGE_JS` 的 `concat!` 按固定顺序拼起来
  （state → sources → heroes → cards → editors → products → canvas → menus → live → drag → view → save）。顺序是语义：
  函数声明提升、`const` 不提升，最后一份（save.js）才启动；加文件必须同时改那个列表。拼起来才是一个程序，
  所以单独 check 一个文件没有意义：`npm run lint` 按同一个列表拼接后交给 eslint，再把位置折回原文件的行号。
- **摆放是页面的事**：吸附 20px 网格（默认开，Alt 临时自由；网格点跟着视图平移缩放，所以「吸附」和眼睛看到的线
  是同一条）。为什么是 20：每张卡宽都是 20 的倍数（260/280/300/340、600/640、520/620/760/820），落格线的卡也结束在
  格线上；24 除不尽其中任何一个，默认图（列距 340）拖一下就会离开自己的列。**尺寸也吸附**（Shift 两轴各自落格，
  Alt 放开）：宽是 tidy 分列的依据，半格宽会让旁边那列永远对不上；手柄的分支排在「Shift 点卡片＝取消选中」之前。
  尺寸按图的签名存 `i_am_patch.sizes`、吸附开关存 `i_am_patch.snap`——都不进 patch 文本。**Tidy** 整理选区（无选区
  才整理全图），按信号流最长路径分层：列=层、行=原顺序、列宽取该层最宽卡，列距行距**向上取整到一格**（缩放过的
  624 宽卡才不会把旁边推出格线），原点也吸附；选区以自己的左上角为原点，整批 `move` 只记一步。缩放 **0.2–2**
  （0.2 时 520 宽的卡是 104 px），`GRID * zoom < 6` 时隐掉网格点。右下角**小地图**画整张图和视野框，视野已装下
  全图时不画（框=整块面板，什么也没说），按一下移过去、按住可拖。
- **页面能做的，API 必须都能做**：`the_api_answers_everything_the_page_asks_for` 读 `PAGE_JS`，抽出 `fetch("/…")`
  与 `op: "…"` 逐条问路由表和 op 分发器；页面多一个操作而 API 没跟上，这条就红。
- **分界：API 拥有 patch，页面拥有视图。** 页面本地只有卡片尺寸与吸附、选区、剪贴板、视野、Tidy 算法，以及
  「一次拖拽算一步」；每一样都不进 patch。`the_page_keeps_only_the_view` 钉住这张清单，并断言页面不持有
  `undoStack`：**撤销是 API 的**（`POST /steps` 立一步、`GET /steps` 问状态、`POST /undo`、`POST /redo`；不能叫
  `/history`，那是 history 节点的分页接口），因为它改的是 patch，而改 patch 的能力必须对 agent 和人同时存在。
  栈在 `PatcherShared`（上限 100 步，同一份文本重复 mark 不算一步）。
- **调制深度是「整段范围的百分比」**，归一化必须和**旋钮画的是同一条曲线**：log 参数用对数；**log 但 min ≤ 0** 的
  （gain 0..4、pan −1..1）用对称对数，比例尺是较大端点的 1%（`ParamDesc::symlog_scale`、JS `symlogScale`）。引擎把
  基值归一化、加 `depth × unit(源)` 再反归一化，所以 cutoff 的 11 个八度上 `depth=0.33` 约 3.6 个八度；环画在同一条
  轴上，「环走多少」和「声音走多少」是一回事。patch 的映射（`graph/mod.rs`）必须与页面的 `IAmCard.norm/at` 一致，所以页面也要拿到 `unipolar` 标记。极性：envelope/env:note/pitch/midi 本就在 0..1，`centered` 与 `frombase` 结果相同；LFO/random/table 双极。
  默认 `FromBase`；控制率每 64 样本取一次。**深度面板（alt + 右键）的每一行都是一条链接**：`patch.mods` 的下标删除后
  会前移，编辑时按「源节点 + 目标参数」找回当前下标（`liveModSlot`）；没开面板时 alt + 拖旋钮改的是最后碰到的那一行。
- `map` 是唯一**吃 control 吐 control** 的节点（一个控制入口、一个出口、没有参数，曲线就是全部内容）：调制是把控制
  加到参数的现有值上，map 是把一个控制按曲线变成另一个控制。拆分与合并成对、端口同名对得上：`split:ms`/`mix:ms`、
  `split:lr`/`mix:lr`、`split:bands`/`mix:bands`（复用 `crossover.rs` 的 LR4 分频）。
- **`env:note` 是音符触发的 ADSR，作为一个控制源**（`nodes/note_env.rs`）：音频 `adsr` 是声部、`envelope` 是跟随器，
  两者都给不了参数一条每音符的轮廓。它没有输入、输出一根 control，靠 `BlockContext::events` 走 D/A/H/D/S/R；放进 VOICE 组
  就是每音符一份（组会因为这个调制链接把它吸进去），组外退化成「最后一个音」。控制率、块级，够给 cutoff/FM 深度用。
  它**不自己实现包络**：曲线与阶段在 `i_am_dsp/src/generators/adsr/shape.rs`（`EnvelopeTimes` + `level_at`/`release_share`
  + 带时钟的 `Dahdsr`），音频 `Adsr::sample_time`/`sample_release_time` 也改成调用同一份——两处不会再各自漂移。
  参数名与**卡片也复用音频包络的 Envelope 页**：`delay_time`/`attack_time`/`hold_time`/`decay_time`/`sustain_level`/
  `release_time` 加三个 bend，`catalog.rs` 用 `adsr_parameters()` 的同一组 sections 造这一页（多一个 `velocity` 旋钮），
  hero 用页面自己的 `patch-envelope`（它画 delay/hold/bend）。**`sync` 开关与音频包络同义**：打开后每一段读 `*.beats`
  和宿主 tempo（`SyncedTime::synced_seconds`），宿主没有 tempo 就退回自由毫秒，绝不假设 120 BPM；卡片没有 tempo，图画按
  120 BPM 折算并在角上写明。
- LFO 可以 one-shot（跑完一个周期停在末尾，voice 组里就是每个音符扫一次；`SourceSettings::lfo_one_shot`，节点上是
  `one_shot` 开关）；没有被调制的参数原样下发，不会因为归一化被夹进范围。`voice:in` 的 `voices`（1–8，默认 8）是图
  参数，改一下 generation 就变。**一个音符只起一个 voice**：`PatchContext` 用 `set_sample_offset` 把 `events()` 收窄到
  块的第一帧，否则音源会在一块的每一帧都看见同一个 note-on，一个音符叠 64 层。`Poly` 每个音符一份完整引擎（demo 上
  每 voice ≈ 276 KB、1.9% 单核），上限 `POLYPHONY`（8）；页面看的是最新那个 voice 的控制值，音频仍然相加。
- **调制线可以改道经过 map**：右键调制线有 `Insert map…`，它把 `source → 参数` 换成 `source → map` 的边 + `map → 参数` 的同深度调制
  （`menus.js::insertMapIntoModulation`）。新 map 的曲线是空的，而空曲线就是恒等，所以插进去**声音不变**，直到画了曲线。
  一个前提：map 的输入会被折进 0..1，所以 from-base（默认）下插前插后完全等价；而 centered 下原本的 ±1 会变成 0..1，
  等于变成单极——要保留双向摆动就别改道。
- **曲线编辑器按各自的网格吸附**（`attachCurveEditor` 的 `options.grid`）：LFO 与 map 用页面的 **Grid** 设置（工具栏，4/8/16/32/64/off，
  两条轴同一分度，存在 `prefs.json` 的 `curve_grid`，默认 16）；MIDI 映射固定 1/127×1/127（一步一个音号）；按住 **Alt** 自由放置，
  和画布拖动卡片时同一个键。网格属于曲线本身，所以由调用方给。
  网格会画在曲线下面（`<g class="curve-grid">`，白色 7% 的线，作为 svg 的第一个子节点），但**太密的轴不画**：
  一列小于 8 px 就省掉——LFO 有 17 条竖线、map 11 条，MIDI 一步一个音号的 128 列在这个尺寸下只会糊成一片，所以它没有线。
- **卡片可以折成标题条**：头部那个 ▾ 来自卡片库（`card.js` 的 `mcard-collapse`，`faceCard` 里也有），页面接的是
  `onCollapse` → `setFolded(id, on)`。折叠后节点高 = `FOLDED_HEAD(28) × (w / baseWidth)`，`--k` 只按宽度算——
  高度比例会把字缩成一条线；端口钉在条子中线并按数量均分；连线、调制线、Tidy 都读 `size(node)`，所以自动跟着走。
  折叠是页面习惯（和卡片尺寸一起存 `localStorage` 的 `i_am_patch.sizes`，带同样的节点签名守卫），不进 patch；
  工具栏的 **Fold/Unfold** 一次折/开全部。点标题条本身也能展开。
- **右键卡片可以「Divide into 4/8/16 steps」**：`IAmCard.sources.divideCurve` 按时间等分重采样原曲线，一次得到阶梯形状。
  注意它是重采样：落在两个等分点之间的折角会被采样点抹平，所以它适合「把形状切成 N 段」，不适合保留任意折角。
- **map 卡片画出「输入落在曲线哪里」**：`/scopes` 的 `input` 对 map 节点发的是它这一块读到的控制值（`BlockNode::map_input`，
  从 `Poly::map_input` 取），输出取该节点 blocks 的最后一个值，所以卡片右上角是一个实时点 + `输入 · 输出` 的读数。
  曲线定义域是 0..1，而 LFO/随机/表摆幅在 ±1：**编译时**看这条控制线的上游 kind 决定要不要先折进 0..1
  （`!matches!(源kind, "envelope"|"env:note"|"pitch"|"midi"|"map"|"macro")`，和 from-base 调制同一条名单），
  结果作为 `MapNode::set_bipolar_input` 装进节点，所以负半周不再被夹掉、卡片上的点也落在引擎真正读的位置。
  顺带把 `map` 和 `macro` 补进 from-base 的单极名单：它们输出 0..1，之前被当成双极折了一次，等于只用了一半范围。
- **谁算在 voice 组里**（`compile::voice_group`）：`voice:in` 到 `voice:out` 之间的音频路径，加上**调制源**（谁调制组内的参数）
  和**构造器**（表/振荡器，因为每个 voice 要自己那份），再加上**控制线的上游**——一个 map（或任何带 control 输入的节点）
  放进 voice 里时，喂它的那个源必须一起进来，否则 voice 的那份拷贝输入悬空、悄悄读 0，表现就是「map 在 voice 里不起作用」。
  这条也跟着修了页面：从外面拉一根控制线到组内的输入是允许的（下一次编译会把源收进来），只有「组内 → 组外」的调制仍会被
  `CrossScope` 拒绝并提示原因。
- **每个音符一份引擎的后果**：voice 组里的源，相位、包络、随机走步都跟着新引擎重来——拨弦要的就是这个。要一条
  「跨音符继续走」的慢随机，把 random 的 **Free** 打开：它不再读自己的相位，而是按 `ProcessInfos::position_beats`
  哈希出这一刻该在的值（`modulation::placed_random`），所以任何 voice 在同一个拍子上读到同一个数，新音符是**加入**
  这条走步而不是重开一条；新音符接管同一个引擎时也不会重建它（`BlockNode::keeps_its_state_through_a_note`）。
  卡片标题栏只问一次 **Pace**（`Note`/`Host`/`Song`/`Clock`），底下是节点上的两个参数：`free`（音符要不要重来）和
  `timebase`（0=Host / 1=Song / 2=Clock）——分开存是因为文本格式和 agent 一次只说一件事，而人选的是「这条走步怎么走」。
  `Host`（默认）有 song position 就跟小节、没有就用
  **系统时钟**（进程启动记一个 `Instant`，所有 voice 共用这个零点）；`Song` 只跟小节，宿主不报位置时退回
  「每个音符重来」；`Clock` 只用系统时钟，无视位置。走步的编号是「秒数 / 一个 hold」，所以非 sync 的 Hz 速率在
  有 tempo 时按 `秒 × tempo / 60` 换成拍，没有 tempo 时一拍当一秒。代价是 clock 这一档由真实时间推进，离线渲染时
  走步几乎不动——要它跟着渲染出来的音频时间走，就得给渲染一个不断前进的 `position`（`Host`/`Song` 会用它）。
  两种模式共用**同一个生成器**：`placed_random(seed, index)`（splitmix64 的 finalizer）。放在时间轴上时 `index` 是拍/秒的编号，
  音符模式时它是这条走步自己数的 hold 序号（counter mode）——所以「第一拍的值」和「第一下 hold 的值」出自同一个函数，
  而且任何一拍都能直接算出来，不必从 0 重放。（此前音符模式用的是 32 位 LCG，低位差且只能顺序走。）
  一个 random **从一个值开始，而不是从 0**：voice 出生时就把当前 hold 的值填进去（放在 song 上的话直接取那个拍子的值），
  否则每条新走步都会从 0 淡上去，在卡片上看起来就是一次跳变。
  节点上的 `seed` 是这条走步的编号：**0 表示沿用节点 id 派生**（所以加了参数的老 patch 声音不变），写进 1..4095 就是
  换一条；卡片标题栏的 `↻` 直接写一个随机数，参数随 patch 存档，所以换完的走步可复现、agent 也能用 `param` 换。
  `seed` 不进 body（页面 `CONTROL_HIDDEN`），因为它不是一个该被扫的参数。
- **改一个值不重建图**：只有结构操作才 `bump()`；`param`/`mod_depth`/`mod_mode` 走 `i_am_patch::edit::Edit`——页面推进
  `PatcherShared.edits`，音频线程在块边界 `try_lock` 取走、直接改引擎的 `base`/调制表，所以拖旋钮时正在响的音不会被
  重建掉。**`Poly::set_param` 必须同时改三处**（外层、活着的 voices、`voice_graph` 模板），只改前两处时下一个音会从
  旧模板出生，听起来就是「参数自己跳回去了」；调制深度还要按 `Poly::voice_links` 换算索引。
- **宿主侧只有 64 个 macro 参数**（`macro1..macro64`，0..1）——宿主不能事后加参数，表在构造时定死。图里的 `macro` 节点
  只带一个 `index`，输出一根 control 线。宏值**不进图**：产品每块把 ParamMap 原子拷进 `Slots::macros()`（`pull_macros`，
  只写动过的），节点直接读那块 pad——voice 的拷贝读同一份。卡片上的 **Value** 旋钮走 `POST /macro`，和宿主写的是同一个
  原子，所以页面拧一下等于拉了一段自动化。
- 宿主存档是**两个** `Serialized` 参数：`"patch"` 是**行文本**（可读、可被 agent 编辑；JSON 是真相、文本是投影）；
  `"patch_slots"` 是**二进制 blob**（`state::SlotState` 的 ciborium 编码），装不是数字的东西：波表、拟合表、采样+切片、
  冲激响应+fades、鼓机的 click 与一击，按节点 id 索引，加载时先灌回 `Slots` 再重建图。为什么分两条：一张表是四十 KB
  的数字、一段采样是几 MB，塞进文本只会把 patch 变成读不了的墙；小而**该被编辑**的页面状态（脚本、画布、频谱页、
  滤波器页、历史页）仍留在文本里。
- 页面状态走 `Slots`（按节点 id），图参数只有 f32，所以素材走 `POST /sample` `/sampler` `/waves` `/ir` `/canvas`
  `/spectrum` `/click` `/samples` `/pitch` `/amp` `/script`（都带 `?node=N`）；节点在**建的时候**就拿到那个槽/句柄，
  所以下一块就生效、不需要重建，页面用同一路径 GET 回状态。
- **换图就换素材**：槽按节点 id 存，所以 `POST /text`（页面 Open、agent 整图替换）会先清空它们，否则新图里
  恰好同号、同类的节点会继承上一张图的波表/采样/IR；解析失败则什么都不动（先按不带槽的方式解析一遍）。
  同一个道理管着两条更小的路径：**删卡片**要 `forget_node`（id 按 `max+1` 发，删掉最大的那张再加一张就拿回同一个号，
  而 taps/相位/电平/待发编辑也都按 id 存）；**复制卡片**要 `Slots::copy`（否则复制出来的表节点弹的是内置默认表）。
  宿主恢复工程走另一条路：`patch` 与 `patch_slots` 是**两个**参数，到达顺序不确定，所以 `patch` 保留素材、
  `patch_slots` 只替换**它自己装的那些**（解码成功才清，`Slots::clear_payloads`），两边都不依赖顺序——
  画布/频谱/历史/脚本这些跟着文本走的页面状态，绝不能因为 blob 后到而被清掉（`Slots::clear` 只在换图时用）。
- 选中卡片的**波形条**（512×88 canvas）只是没有 hero 的卡片的兜底：卡片自带 hero 时直接返回，且只给**有音频输出**的
  节点（音符、宿主 MIDI 口、控制源没有可画的信号）。动态类 card 的 hero 画「定律 + 包络窗」：产品页从 `/meter` 与
  `/scope` 喂，patch 从同一条 `/scopes` 轮询取 `meters=<ids>`（每节点一个 dB，整块采样帧只给正在看的那张卡）。
- **被调制参数的画面跟着走**：`/scopes` 带 `values`——每个被调制目标节点的「参数名 → 本块结束值」（基值加调制之后
  真正在跑的数），`Body` 从 `Engine`/`Poly` 的 `applied` 发布，页面约 17 Hz 交给 `card.liveValues()` 重画 hero：滤波
  曲线画的是此刻的截止频率，旋钮仍停在手上设的值（旋钮是「点一下会改什么」，图是「现在在响什么」）；编辑类 hero
  不跟，指针按住时也停。
- 三个 Script 产品的脚本由**同一个 worker** 供页面和音频（`Slots::script_slot(id, kind)`），节点每次重建都从槽里取
  同一个 worker（以前每次新建，改完的脚本会在下一次结构变化时丢掉）；`GET|POST /script?node=N` 按 kind 回它自己的
  source/error/曲线。`text` 节点是便签：没有端口、没有参数，引擎编成静默的一步，存在 `NodeInstance::text`（文本里是
  `text <id> "<json>"`），打字只发 `op: "text"`、**不 bump**（重建会弄丢光标）。
- 节点目录只有一份（`i_am_patch/src/catalog.rs` 的 `kinds_json()`）：编辑器 example 与产品的 `/catalog` 读同一份，
  产品节点的 sections/pages/heroes 从产品元数据派生，所以产品页有的字段 patch 一定有。产品卡由 `IAmCard.faceCard` 画，
  patch 只加节点 chrome（调制环、拖放目标、端口、缩放）；内置控制源走 `genericCard`。
- 宿主侧链：CLAP 的第二个输入由 `i_am_plugin` 放进 `other`，图里用 `input:sidechain` 取；VST3 由 clap-wrapper 映射成
  sidechain bus。产品节点的端口来自产品自己的声明（`i_am_effects::catalog::module_io`），所以 compressor/gate/vocoder
  有 `sidechain`（第 1 号输入，从 `other[1]` 读），autotune/spectral retune/resonator 有 `notes`——后者的**线上不跑数据**
  （音符和宿主喂插件一样走 `BlockContext`/`PatchContext`），端口是声明与接线意图。
- **一个 audio 输入可以被多根线喂**：引擎按端口把 `Buffer` 相加（`block.rs` 的 `Buffer::add`），所以往同一个 audio 输入
  再接一根就是再叠一个声源；重复的同一根线由 `/op` 挡掉（否则只是变响）。**波表/振荡器输入也一样能接多根**，但它不是缓冲区，
  没有现成的东西可加：构造函数在装配时把每条边的表/振荡器建出来，包进 `SumTable`/`SumOsc`，**按条数归一化**（两张满幅表
  1:1 相加只会更响，那是音量变化而不是音色变化）。`midi`/`control` 输入仍只接一根。
- 源图形（LFO/包络/随机/表）与产品页共用 `i_am_web_gui/page/card/sources.js`，点编辑也在同一份实现里。
#### Voice 状态：参数、槽、feed

一个音符会新建一份完整 `Engine`，所以“页面改了，voice 跟不跟”要分三类看：

1. **参数**：走 `Poly::set_param` 的三处（外层、活 voices、`voice_graph` 模板）。这一类已经由
   测试和 `patch: a fresh modulation starts at a musical depth` 一类工作覆盖。
2. **槽**：页面和 voice 持有**同一个** `Arc<Mutex<...>>`/`TableSlot`。新 voice 建的时候拿到句柄；
   已经响的 voice 分两种语义：
   - **连续读取**（Sampler、Shapes、Convolver）：播放时读当前槽，held 也跟着变；
   - **按音符快照**（Fitted、Drummer 的 click/samples）：一个音符用出生时的材料，held 保留它，改动只影响
     下一个音符。这是采样类乐器的正常语义，不是不同步；新 voice 必须取当前快照。
3. **feed**：页面写整份图形/页/脚本，voice 自己缓存一份。它必须遵守 `i_am_synths/src/feed.rs` 的
   `VoiceFeed` 契约：
   - 新 voice 用 `current()`/`snapshot()` 出生，不能用工厂默认值；
   - 活着的 voice 用 `generation()`/`changed()` 轮询，变了就重新加载；
   - **不许用一次性 `pending`**：队列只能被一个 voice 取走，其余 voice 会停在旧状态。
   Canvas、Spectrum、Script 目前都按 generation 广播；Canvas/Script 的一次性 `pending` 已删除。

所以“序列化对象不能进 `ParamMap`”本身不是同步问题的根因；即使塞进去，每个 voice 仍是独立实例。
真正要保证的是上面两条 voice 契约。每个 slot/feed 产品都应有两条测试：**改完，held voice 跟不跟**，
以及**改完，新 voice 从新状态出生吗**。

### 6.4 `i_am_string`（物理建模）

拨、击、弓的差别只在激励点的接触律（单边位移约束 / 非线性毡力 / 速度摩擦），其余（色散损耗弦、
端点、琴体）共享。弦本身有两种模型，`core::Core` 在两者间切换：

| 模型 | 原理 | 代价 | 音准 |
| --- | --- | --- | --- |
| 波导 | 两条延迟线 + 色散全通 + 损耗滤波 | 低 | 低音分准确，高音分最多偏 45 cent |
| 模态组 | 每个分音一个阻尼振子 | 约 8× 波导 | 任意劲度下 0.2 cent 以内 |

`StringEngine` 作为 generator 接入 `i_am_dsp`（`string_engine.rs`），String 产品就是它的面板。

滑音与 legato（`glide_time` + `legato`）是「同一个声部被重新调音」：按在正在响的音上时 `take_over` 接管那根弦、
改 `note`，能量不动，只改有效长度。每个 `Voice` 记住出生时的调音 `tuned`，滑完停在相对它的 `base_ratio` 而不是 1.0，
所以连续滑几个音不漂。能滑多远按模型分：波导 240 cent（延迟线只有这么多余量、色散又按出生那个音拟合），
模态组 1200 cent（重调就是给每个分音重算频率，滑过 Nyquist 的分音直接丢弃而不是折回成别名）；超出当新音。
滑音等 cent 速率，音程越大滑得越急。

### 6.5 打包：`i_am_bundler`

`cargo bundle -p <bundle-crate> [--features vst3] [--no-vst3]`（`.cargo/config.toml` 里的 alias）：

1. 读 `[package.metadata.i_am_dsp]`（name / vendor / id，可被命令行覆盖）；
2. 检查库是否真的导出了 VST3 入口（有 `vst3` feature 才有），没有就拒绝写 `.vst3`；
3. 写 `<name>.clap`（Windows/Linux 单文件）与 `<name>.vst3`（目录，或 `--single-file`）。

发一个版本要打的东西是**三个插件库 + 一个可选的 broker**：

- 三个库出 **7 个插件文件**：effects 2（`.clap` + `.vst3`）、synths 2、patch 3（`.clap` 带两个产品，
  `I Am Patch.vst3` 只有 generator，`I Am Patch Fx.vst3` 只有 effect）；
- **`i_am_broker.exe`** 是 agent 桥接用的普通可执行文件，不是插件，`cargo bundle` 不碰它；用户不用 agent
  就可以不装。

一个可加载库只有一个 `clap_entry`，所以产品再多也是每个库一个包。

patcher 是唯一需要分开打的一类：CLAP 支持一个库同时声明 effect 和 generator（宿主按 id 列出来），但
clap-wrapper 的 VST3 会把库里**每一个** CLAP 插件都注册成 `kVstAudioEffectClass`（`wrapasvst3_entry.cpp` 写死的），
两个类塞进一个 `.vst3` 时宿主很难按类别分开。所以 `.clap` 用默认 feature 打（两个产品），`.vst3` 用
`effect-only` / `generator-only` 各打一个（一个文件一个类），`--no-clap` / `--no-vst3` 决定写哪一半——
三个格式的东西都从同一个 bundle crate 出来，feature 只决定这个库导出哪个产品。

名字也跟着这个分工走：**generator 叫 `I Am Patch`，effect 叫 `I Am Patch Fx`**。名字来自宿主看到的 descriptor
（`product!` 宏现在多一个 title 参数，`Descriptor::new($id, $title)`），所以两种格式里都是这样；VST3 的**文件名**
由打包时的 `--name` 决定，和 descriptor 的名字保持一致。

| 命令 | 产物 |
| --- | --- |
| `cargo bundle -p i_am_effects_bundle --features vst3` | `I Am Effects Web.clap` + `.vst3/`（43 个效果器） |
| `cargo bundle -p i_am_synths_bundle --features vst3` | `I Am Synths.clap` + `.vst3/`（9 个合成器） |
| `cargo bundle -p i_am_patch_bundle --features vst3 --no-vst3` | `I Am Patch.clap`（effect + generator，一个文件） |
| `cargo bundle -p i_am_patch_bundle --features vst3,effect-only --no-clap --name "I Am Patch Fx"` | `I Am Patch Fx.vst3`（只有 effect） |
| `cargo bundle -p i_am_patch_bundle --features vst3,generator-only --no-clap` | `I Am Patch.vst3`（只有 generator） |
| `cargo build --release -p i_am_bridge --bin i_am_broker` | `i_am_broker.exe`（约 1.1 MB，只有 `serde_json`/`clap`/`getrandom`/`subtle`） |

`cargo bundle` 自己会 `cargo build --release`，产物落在 `target/release/`；`--features vst3` 才写 `.vst3`（要 C++ 工具链），
不加就只出 `.clap`。broker 走普通的 `cargo build --release`，不在 bundler 的流水线里：agent 靠它和它的卡片
（`~/.i_am_patch/bridge.json`）找到实例，插件则主动连它，所以不用对 DAW 打洞。
无头调试与 agent 用 `cargo build --release -p i_am_patch_product --bin i_am_patch_serve` 打同一个服务器。

**`smoothing` 是按产品点名的开关**（`Plugin::SMOOTHED_PARAMETERS`，`SmoothedParameter::new("gain", 5.0)`）：
三个 bundle 现在都转发它（`--features vst3,smoothing`），但**今天没有任何产品点名**，所以开了也不改变什么——
它解决的是「VST3 自动化被 clap-wrapper 压成每块一台阶」这件事，要用就先在产品里点名那几条连续的参数。

## 7. DSP 清单（`i_am_dsp`）

- **effects**：filter（SVF/comb）、multimode、eq、compressor/dynamics、distortion、crusher、phaser、delay（含 chorus/flanger）、
  tape_stop、reverb（含 schroeder/hybrid/ir_gen）、convolver、vocoder（三种 STFT 变体）、pitch_shifter/psola/
  spectral_retune/autotune、freq_shifter、hilbert、disperser、resonator、formant、ott、particle_wider、router、visual。
- **generators**：wavetable（分帧/振荡器/表/平滑）、additive（含 bended/drawn/spectral）、
  drum（曲线/音频源）、sampler、adsr、stereo_generator、string_generator、string_engine、fitted_engine。
- **滤波器设计**：所有二阶滤波器的 RBJ 设计集中在 `i_am_dsp/src/effects/biquad_design.rs`；
  `filter`、`eq`、`ott` 共用同一组公式，只有 α 的参数化（Q/带宽/斜率）与钳制各自不同。
- **tools**：`ring_buffer`（含 WaveTable 插值）、`wsola`、`pitch`、`beat_clock`、`synced_time`、`smoother`、`matrix`、
  `pcm_data`（读走 symphonia：wav/flac/mp3/ogg/mkv，写只有 WAV）、`audio_io_chooser`、`rhat_related`。

## 8. 构建、测试与调试

命令与验证标准见 [AGENTS.md](AGENTS.md)。这里只记文档相关的两件事：

- features（`i_am_dsp/Cargo.toml`）：`layout`（布局元数据）、`string`（物理建模）、`rhai`（脚本音源）、
  `real_time_demo` / `standalone`（egui + cpal）、`room_gen`（parry3d）。`i_am_plugin` 的 `vst3` 会传递到 bundle。
- `cargo run -p i_am_effects --example dump_face -- target/web-preview gain` 把一份面板导出成静态页，
  `node tools/preview/preview.mjs product gain` 起预览服务器。

调试钩子：`I_AM_PLUGIN_TRACE_PARAMS=1` 打开参数事件日志（音频线程，每块一次文件写）；GUI 打不开时看
`%TEMP%\i_am_plugin_wry\last-error.log` 与 `open.log`，WebView2 需要可写 profile（`%LOCALAPPDATA%\i_am_plugin_wry\WebView2-v2`）。

## 9. 不变量（改代码前先读）

1. **参数表与插件同寿**。换 DSP 对象可以，换 `ParamMap` 不行——宿主的自动化跟着旧表走。
2. **稳定 id 永不变**。只追加、不重排；已发布的 id 用 `#[id(stable = N)]` 钉死。
   新 id 必须在 31 位内且不等于 `u32::MAX`。
3. **音频线程不做**：分配、加锁、I/O、日志（除显式 trace）、panic 展开。跨线程只走原子/环形缓冲/预分配通道。
4. **跨线程共享状态必须内部可变**。音频线程持 `&mut P` 的同时主线程能拿 `&P`（`on_message`）。
5. **界面写参数走 `ParamMap` 原子**，不走消息通道；消息只用于「动作」（预设、清尾巴、上传）。
   界面写完后宿主可能立刻存档，所以 `sync_params()` 在 `save` 前会被调一次。
6. **一个可加载库一个 `clap_entry`**。要复用实现就把产品放普通 crate，别把入口塞进去。
7. **构造时不知道采样率**。系数依赖采样率的效果必须在 `on_activate` 重建，且保住参数表。
8. **denormal 要关**。包装层在每次 `process` 入口都会调 `enable_flush_to_zero()`（x86 的 MXCSR /
   aarch64 的 FPCR，`i_am_plugin/src/context.rs`）；自己接宿主或自建音频线程时记得自己调一次，
   否则混响/卷积尾巴会慢一个数量级。
9. **`Value::Serialized` 是存档通道**，不是普通参数：界面不编辑它，宿主只负责搬运。
10. **identifier 是唯一真相**。位置只用于 `set_parameter_by_index`，宏内部不按位置派发。

## 10. 已知边界与待办

- **macOS 后端没有真机验证**（Windows 与 Linux 跑过）；再往外的平台是能编译、打开就报错的 stub。Linux 上页面靠
  宿主的 `clap_plugin_timer` 才有事件循环，宿主不提供 timer 时只画一帧。
- **SIMD 只到 `wide` 那几处**（filter、convolver、additive、模态与共鸣）；逐样本 biquad 仍是标量。
- **无动态端口、无侧链自动声明**（侧链靠 `INPUT_PORTS` 手工列，音频走 `other`）；**AU 只导出符号**，未打包验证。
- **参数同步是 O(n)/块**，没有变化队列；参数特别多的产品（rack、patcher）靠「少量宿主参数 + 序列化状态」把 n 压住。
- **延迟补偿**只做到「变化时告诉宿主」，依赖宿主实现 PDC。
- **UI 共享到「卡片布局」为止**（见 5.5）：产品页的页面级编辑器不抽进共享层。
- **standalone 只是 demo**；**无 CI**，验证 = `cargo test` + clippy。库级缺口的清单在 [README.MD](README.MD)。

---

*本文由代码阅读整理；改了结构记得回来改这里。*
