# Vulkan LES 实测结论台账（`RESULTS.zh.md`）

> **定位**：`experiment/les-ssd-streaming` 的唯一实测结论与基线台账（**只增不改**；新实验完成后在文末追加小节，不再新建零散报告或按日总览）。
>
> **资产与证据归档说明（2026-11-30）**：原 `build-vulkan/` 下的历史实测证据目录已统一归档至 `build-les-evidence/`（已清理对象/动态库中间产物，保留全部日志、JSON 与脚本）；三份可复用派生权重已迁入 `/home/sakura/workspace/llm/models/`。历史小节正文保留原样以维持可追溯性。
>
> **关联入口**：[交接卡与现行方向](HANDOFF.md#les-next)

**固定基准机**：Linux `7.3.5` / Ryzen 9 9900X / RTX 5060 `8151 MiB` / NVIDIA `615.78.08` / `MemTotal=64946404 KiB`（`61.94 GiB`）/ Btrfs NVMe。

---

## 1. 前序验证与已止损基线（MiniCPM-V 4.7 35B `Q4_K_M`，基于 `tc-mb/master@49dc920`）

| 阶段 / 机制 | 核心实测结果 | 数值 / 故障边界 |
|---|---|---|
| **Gate C｜数值排雷** | 定位两处偏差均属 Vulkan 数值路径切换，非 LES 逻辑错误：P0 始于第 3 层 `TOPK_MOE_EARLY_SOFTMAX_NORM`；S3 两行始于第 0 层 `MUL_MAT_ID` `Q8_1` 激活量化。 | 单变量屏蔽对应融合或统一激活路径后，`6/6` logits 逐字节一致。 |
| **Gate B｜自然 D3 底线**<br/>单槽 + 同层双缓冲 | `2 GiB`/禁 swap 私有 reflink，`16+40` 第 2 请求 `40/40` 步真实读盘：同层双缓冲整请求 `11.97–12.01 s`（P95 `258–259 ms`），优于同步单槽 `13.16–13.56 s`（`-9–11%`）与 CPU `14.79–14.91 s`（`-19–20%`）。 | 三路两轮 `41/41` logits 与各自同后端 oracle 逐值一致（`NMSE=0`）；故障注入与受限冒烟通过。 |
| **A0｜三方 Vulkan 基线** | 原版 `49dc920` 加载剥离专家 LES bank 报错 `backend has no alloc-only buft`；fork 纯暖页 `P50/P95 = 80.55/83.73 ms`（仍上传 `581.31 MiB/tok`）；近等显存跨版本参照 `ggml-org/llama.cpp@61dbf49` `348.75 MiB` 缓存 `59.32` vs fork 原生 `76.32 ms`（不作 fork 开关净收益）。 | 原版与 fork 原生文本 57 份、图文 17 份逐值一致；上游 2 GiB 缓存 3 轮复测通过。 |
| **图文 Pinned Staging**<br/>独立 PR 候选（3 文件） | 默认关闭 `LLAMA_MOE_VK_PINNED_STAGING=1`。不改 `2048/512` 批形与 `32.99 GiB` 上传字节，仅将 `642 MiB` staging 改为 `Vulkan_Host`：报纸图 TTFT `6.50–6.58 → 4.44 s`，滑雪图 `6.56 → 4.35 s`，上传段 `3.60 → 1.41 s`。 | 两图各 `49/49` 逐字节一致；两类分配失败回退正常（`354 MiB pinned + 288 MiB CPU`）；同步验证通过；**与 2 GiB 单槽互斥**。 |
| **A1｜两层续步缓存**<br/>有界批量上传（**Gate 1 = STOP**） | 默认关闭 `LLAMA_MOE_VK_L1_SLOTS=32`。L0/L1 共 `124.5 MiB` VRAM + `15.56 MiB` pinned scratch；同容量零读对照写提交及等待 `1.076 → 1.331 ms/tok`（录制 `0.022 ms` + 批末等待 `1.308 ms`）；文本 P50/P95 `72.05–72.44/74.35–74.98 → 72.62–72.75/75.22–75.24 ms`，图文 `76.25/84.53 → 78.11/88.62 ms`。 | `test-les` `22/22`、`run.sh` `5/5`、全命中 `0` 读写/`0` 同步、8 槽同步验证 `0 hazard`、批中 EIO 保留旧槽映射并持续返回 `-3`；**未达延迟门槛，不扩层、不送审**。 |

---

## 2. 超内存主线 D3-1 → D3-3 实测（2026-11-28）

受限臂统一采用独立 Btrfs reflink（初始 `fincore=0 B`）、独立 cgroup v2 `MemoryMax=2 GiB` / `MemorySwapMax=0`、普通 buffered I/O，保留完整 top-8 与实际 `ubatch=1`。

| 阶段 / 模型 | 负载与关键配置 | Setup | TTFT（不含 setup） | 续步 P50 / P95 | 续步吞吐 | 物理读（prefill / decode / 总） | 整卡 VRAM 起始 → 峰值 | 数值与关键发现 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **D3-1｜MiniCPM-V 4.7 35B** | 长文本 `645 + 40`，`n_ctx=2048`，单槽双缓冲 | `0.75 s` | `168.46 s` | `297.18 / 388.36 ms` | `3.29 tok/s` | `193.81 / 14.67 / 209.78 GiB` | `2011 → 3515 MiB` | `41/41` 逐字节一致；`219,200` 安装；prefill 占请求读盘 `93%` |
| **D3-1｜MiniCPM-V 4.7 35B** | 真实图文 `43 text + 732 image + 40`（`test-1.jpeg` + `mmproj-model-f16-4x.gguf`） | `1.26 s` | `193.00 s` | `242.77 / 293.13 ms` | `4.08 tok/s` | `211.17 / 10.71 / 223.86 GiB` | `2022 → 4371 MiB` | `41/41` 逐字节一致；`260,800` 安装；视觉编码仅 `~209 ms`，prefill 占请求读盘 `95%` |
| **D3-2｜Qwen3.5-122B-A10B `Q4_K_M`** | 短文本 `28 + 40`，`n_ctx=512`、`n_batch=32`，CPU 输出头（`op_offload=false`），48 层 Vulkan 单槽双缓冲 | `2.15 s` | `45.43 s` | `1.630 / 1.656 s` | `0.616 tok/s` | `123.54 / 175.64 / 303.93 GiB` | `2215 → 7213 MiB` | 仅 routed experts `65.25 GiB > 61.94 GiB` RAM；`26,112` 安装；与 8 GiB staged 参考（`26.19 s`, `1.000/1.089 s`, `1.006 tok/s`）`41/41` 逐字节一致 |
| **D3-3｜Qwen3.5-122B-A10B**（`FADV_RANDOM=0` `A1/A2`） | 同 D3-2 条件，无插桩交错 `A1 → B1 → B2 → A2` | `~2.15 s` | `46.224 / 46.429 s` | `1.641–1.642 / 1.669–1.680 s` | `0.612 tok/s` | `123.55–123.57 GiB` / `4.387–4.388 GiB/tok` | `2449–2540 → 7574–7659 MiB` | 独立归因确认默认续步 `99.95%` 物理读（`175.43/175.52 GiB`）在专家 `preadv` 窗口内；CPU 输出头 40 步仅读 `2.46 MiB` |
| **D3-3｜Qwen3.5-122B-A10B**（`FADV_RANDOM=1` `B1/B2`） | 同上，仅对专家 fd 施加 `POSIX_FADV_RANDOM`（保留 LES 双缓冲） | `~2.14 s` | **`36.925 / 37.112 s`**（`-20%`） | **`1.319–1.322 / 1.356 s`**（`-19%`） | **`0.758–0.759 tok/s`** | **`55.17–55.21 GiB`** / **`1.869 GiB/tok`**（`-57%`） | `2539–2548 → 7584–7668 MiB` | `41/41` logits 与 D3-2 oracle 逐字节一致；staged 隔离、`test-les` `22/22` 及 MiniCPM `faults`/`bounded` 通过 |

- **Qwen3.5-122B-A10B `Q4_K_M` 结构与预算事实**：Unsloth `51eab4d59d53f573fb9206cb3ce613f1d0aa392b` 三片语言权重 `71.28 GiB`（`76,536,964,608 B`），合并 879 张量打包为 `76,537,466,880 B` LES（`735 常驻张量 + 48 专家区 = 783/783` 逐字节校验通过）。48 层×256 专家×top-8（独立 `gate/up/down`），routed experts `65.25 GiB`，非 routed `6.02 GiB`，单专家最大 `5,701,632 B`（`5.44 MiB`），全 miss 逻辑载荷 `2.039 GiB/tok`。单槽实际分配：设备槽 `5.44 MiB`、Host 双缓冲及归并区 `10.90 MiB`、子图工作区 `49,184 B`；常驻 Vulkan 另有模型缓冲 `4795.10 MiB`、循环状态 `149.06 MiB`、KV `12.00 MiB`、主图缓冲 `8.26 MiB`。

---

## 3. 核心机理、口径与 LES / Strata 边界

1. **多档 RAM 口径**：`2 GiB`/禁 swap 仅为可重复冷盘压力回归档（验证无页缓存护航时的保底能力），不代表 `61.94 GiB` 主机日常速度；实用评测另增 `8/16 GiB` 与不设额外上限的本机实用档，分别记录首跑与重复请求。
2. **Qwen 输出头放置边界**：仅把 `^output\.weight$` 移至 Host 而不关闭 `op_offload`，调度器仍会在 Vulkan 上为 `596.78 MiB` 输出头预留约 `598 MiB` 图缓冲并触发 OOM；关闭 `op_offload` 后主图计算缓冲降至 `8.26 MiB`。`result_output` 结果缓冲名显示 `Vulkan_Host` 不等于在 GPU 执行，须以 `ggml_backend_sched_get_tensor_backend` 实测为准。
3. **相比原版 `49dc920` 与 `Strata@58ee322`**：对原版增量 = 非 UMA Vulkan 兼容 + 单槽复用/同层双缓冲 + `FADV_RANDOM` + 独立 Pinned Staging；对 Strata 只借鉴执行原则（按专家读、需求读优先、有界缓冲、GPU 消费完再覆写槽），未移植自定义前向调度器、持久 VRAM 热池、Host 补集缓存、预测预取或 CPU routed experts 分流（Qwen CPU 输出头只为常驻显存准入）。
4. **当前主瓶颈**：消除内核预读放大后，冷态延迟仍由 `ubatch=1` prefill 逐 token 重复读取与上传主导（MiniCPM `168–193 s`，Qwen 28-token `~37 s`），下一结构性突破口是**有界 prefill 同专家复用**（需同时验证 Gate C 定位的多行 `Q8_1` 数值路径差异）。

---

## 4. 已知未定位异常与未覆盖范围

- **2 处历史偶发异常未定位、不得视为已修**：① A0 上游 2 GiB 缓存反序轮 1 次退出 `double free or corruption (out)`；② TTFT 诊断 `2048/512` 基线 2 次 16 步后 `SIGSEGV`（多轮复测与 gdb 正常，根因未明）。
- **尚未覆盖范围**：Qwen `8/16 GiB` 与不限额本机实用档、长文本及已下载 `mmproj-F16.gguf` 图文；Windows / Android Vulkan；Apple M5 Metal；`#165` 前置 dense 层单测；Omni 全双工 profiler。

---

## 5. 后续实验记录追加约定

后续新实验直接在下文按 `## YYYY-MM-DD｜主题` 追加条件（基线 SHA、预算、模型、批形）、关键数字、数值 oracle 结果与裁决，并同步更新 [HANDOFF.md](HANDOFF.md#les-next)。

<a id="metal-p0-bc791ce"></a>

## 2026-11-28｜M5 Metal P0：分配恢复、ID-map 与 LES shared-direct

`experiment/les-ssd-streaming@bc791ce1c87a61728f40df78cd0ed3c8acca17af`，`sakura-mac`（Apple M5 / `MTL0` / 32 GiB UMA，macOS `27.3 (26C5047e)`，Xcode `27.2`）。从已提交源码解包到独立目录；Release 静态构建，`GGML_METAL_TESTING=ON`、`GGML_BACKEND_DL=OFF`。全部使用小型夹具、开启 `MTL_DEBUG_LAYER=1` 并核对 API Validation 已生效；未加载 35B、未做性能测试。

| 检查 | 结果 |
|---|---|
| `test-metal-alloc` | CTest `1/1`，19 个故障/恢复场景及可用内存查询边界通过，residency sets 已启用，无跳过。 |
| `test-backend-ops` | `MTL0` 双专家 F32 `MUL_MAT_ID` 对齐用例 `1/1`，与 CPU 对照。 |
| `test-les device-packed / scheduler` | 各 6 组：拆分/融合 × F32/F16/Q4_K+Q6_K。专家乘法实际在 `MTL0`，LES 上传均 `0 B`；对未打包 CPU 夹具的最大 `NMSE=3.9832786e-4`，在该跨后端算子用例的 `5e-4` 阈值内，不是实模同后端门槛。 |
| `test-les packed-inplace` | `mmap` 开/关各测 prefill 与 decode，4 项对照均 `NMSE=0 / max_abs=0`。 |
| `test-les shared-a2-abort` | A 已提交、B 尚未读取时中断，返回 `2` 前同步；以 1/2 token 重试及后续输出，与新建 Metal context 完全一致。 |

六项进程均退出 `0`，测试前后同一 boot、swap 为零。日志已复制到忽略目录 `build-vulkan/metal-p0-bc791ce/`。**裁决**：当前提交的 Metal P0 通过，不能替代完整原始 GGUF 与 LES 的同 Metal 对照、固定混合精度 + DSpark 的 V0、长上下文或移动端验收。

<a id="metal-p1-v0-bc791ce"></a>

## 2026-11-28｜Metal 追加 P0、混合精度 P1 与 DSpark 短请求

相同 `bc791ce` / `sakura-mac` / Metal API Validation。追加 `test-llama-archs -a qwen35moe -s 1234`（Apple M5 两项 MoE 前向 OK，梯度列跳过）、`test-les --case tiny-no-alloc --backend MTL0` 和无需 GPU 前向的 `source` 格式夹具，三项退出 `0`。官方 `adc779c0f3c4936016d7124395ccf260ec696567` 主权重、4× 投影器、F16 DSpark 的 LFS SHA‑256 一致；混合精度 LES 只重排，`653/653` 项逐字节相同（613 常驻张量 + 40 专家区，专家净重约 12.89 GiB）。

- **P1 默认原始 GGUF 对照未完成**：估算采用与生产 fit 一致的 `no_alloc + use_mmap=false`，原始/LES 各自通过；实跑改回 `mmap=true`，每进程仅一份模型/一个 context、无 `mlock`。原始模型加载时系统压力 `1→2`、可用百分比降至 `18%`，watchdog 在推理前终止（`SIGKILL`）；随后系统 swap `0.19→13.69 MB`、`Swapouts 12→876`，未重启。不能从这次止损推断所有 32 GiB 机器都无法运行，也没有得到原始对照 logits；不重试该机相同路径。
- **Metal V0 smoke 通过，低内存图文仍有约束**：使用本分支实际存在的 `llama-cli`（同 `server-context`），主/草稿 `MTL0`，`n_ctx=2048`，`bank=256`、`n_batch=n_ubatch=512`、草稿宽度 `4`，分别以 37-token 文本和 767-token 单图请求提交 `48` 个输出 token，DSpark `52/32` 与 `146/8`（起草/接受），均出现拒绝后继续生成，LES 权重上传 `0 B`。对照小配置 `bank=128`、`128/64` 的目标实际 `ubatch=16`，真实图像非因果批触发 `n_ubatch >= n_tokens` 断言；宽批结果不外推至 8 GiB 设备。成功的产品路径未再增加 swapout。诊断有插桩，不报告为性能基线。
- **数值待定位**：同一混合精度 LES、同 Metal、`temp=0`、相同请求，DSpark 开/关各生成 48 token。单图的 CLI 渲染文本完全一致；文本在末尾 `feature` / `include` 分歧，宽度 `4` 重跑复现，宽度 `1`（仍有 `26/20` 起草/接受）在该文本上与关一致。切换宽度也改变了主模型循环回滚槽 `n_rs_seq`，因此尚不能归因为批量数值或回滚错误；这不是 logits 等价验收。

证据：`build-vulkan/metal-p1-bc791ce/remote/`（追加 P0、pack/verify、监控轨迹、请求 `argv.json` 及输出开/关/宽度对照）。**裁决**：P0 关闭；可继续 V0 归因和 Linux staged 对照，不能开始依赖宽度 4 正确性的正式性能验收。原始 GGUF 的同 Metal P1 与低内存非因果图文的准入仍开放。

<a id="vulkan-v0-bc791ce"></a>

## 2026-11-28｜Linux Vulkan V0：固定混合精度 + 官方 DSpark

`bc791ce1c87a61728f40df78cd0ed3c8acca17af`，Linux 7.3.5，RTX 5060 8151 MiB / NVIDIA 615.78.08，Btrfs NVMe，未施加额外 RAM 限额。三份官方资产在 Linux 核对锁定版本 LFS SHA‑256，`pack --thinking keep` / `verify` 再过 `653/653` 字节核验。`llama-cli`，主/草稿 `Vulkan0`，LES `host-staged-sync`，`n_ctx=2048`、`bank=256`、实际 `n_batch=n_ubatch=512`、top‑8、草稿宽度 4，未开 pinned staging 或单槽实验。

| DSpark 开关对照 | 实际 prompt + 输出 | 起草 / 接受 / 拒绝轮 | 同 Vulkan 贪心 CLI 渲染文本 |
|---|---:|---:|---|
| Metal 同款短文本 | `37 + 48` | `52 / 32 / 7` | 一致；未复现 Metal 文本分歧 |
| Metal 同款单图 | `767 + 48` | `146 / 8 / 38` | 一致 |
| D3-1 文本输入 | `648 + 40` | `42 / 28 / 5` | 一致 |
| D3-1 单图输入 | `779 + 40` | `126 / 5 / 33` | 一致 |

四组正向对照均观测到接受和拒绝后继续生成；图像切片 `252/240/240` 各自完整进一个批。D3-1 复用同一请求内容和图像，CLI 模板所得 token 数与旧底层探针不同。对照的是渲染输出，未宣称 logits 同一。

**生命周期异常未关闭**：首轮 Vulkan 文本完整生成 48 token 后，在退出时报 `corrupted double-linked list` / `SIGABRT`，资源监控未触限。随后短请求矩阵、D3-1 对照及一次独立空 NVIDIA shader cache 的 GDB 文本复测均正常退出，未得到异常栈，不能归因于驱动、shader cache 或 LES。若重现，优先捕获退出栈与首次非法访问；不以复跑成功覆盖首轮记录。

**D3-1 同机热页缓存基线**：投机探针关闭，文本和单图各按 `关 → 开 → 开 → 关` 串行运行，两次中位数。每次独立进程、输出与正确性对照一致、退出 `0`；全部前后 `fincore` 显示 LES 文件已完整驻页，不能和旧 D3-1 的冷盘限额数字直接比较。Setup 为进程启动到 CLI 输出请求提示符，TTFT 为提示符到首个非空响应文字；续步 P95 测的是 stdout **可见分片间隔**，批量提交可合并为一片，不是逐 token P95。VRAM 为整卡采样峰值（取同臂两次的较大值，背景约 2.5 GiB），上传为该请求 LES 累计逻辑载荷。

| 输入 | DSpark | Setup / TTFT | 可见分片 P95 | 有效 tok/s | LES 上传 | VRAM 峰值 |
|---|---|---:|---:|---:|---:|---:|
| 文本 | 关（诊断） | `0.66 / 2.62 s` | `136 ms` | `15.24` | `31.49 GiB` | `5112 MiB` |
| 文本 | 开（宽度 4） | `0.95 / 2.77 s` | `207 ms` | `18.84` | `28.97 GiB` | `6515 MiB` |
| 单图 | 关（诊断） | `0.81 / 5.31 s` | `135 ms` | `15.09` | `47.15 GiB` | `5907 MiB` |
| 单图 | 开（宽度 4） | `1.11 / 5.71 s` | `219 ms` | `6.21` | `70.60 GiB` | `7325 MiB` |

**裁决**：Vulkan V0 功能对照与热页缓存基线完成。宽度 4 文本吞吐约 `+24%`，但首字与可见分片 P95 未改善；单图接受率 `5/126`，续写速度约 `−59%`、总上传 `+50%`。先在 Vulkan 上比较宽度 1/2/4、分离图像 prefill 与候选验证上传，再决定验证批宽；固定官方草稿与 top-8，关闭 DSpark 仅是诊断对照。此轮不覆盖冷盘、8K+ 真实填充、Windows 或 Metal P1。

证据：`build-vulkan/v0-linux-bc791ce/`（`assets.upstream.sha256`、`verify.log`、`short-all/`、`d3-correctness/`、`d3-warm/measurements.json`、冷 shader 复测及资源日志）。

<a id="vulkan-dspark-width-bc791ce"></a>

## 2026-11-28｜Vulkan DSpark 宽度对照与图文成本归因

同 V0 的混合精度/官方草稿/完整 top-8，D3-1 仍为 `648+40` 文本、`779+40` 单图，`512/512`，热页缓存。每请求按 `关 → 1 → 2 → 4 → 4 → 2 → 1 → 关` 串行计时（不启用诊断探针）；干净退出的 15/16 个样本均与关闭 DSpark 的贪心 CLI 渲染输出一致。两次通过时列中位数；文本宽度 4 仅一次通过。

| DSpark 宽度 | 文本接受/起草 | 文本续写 tok/s | 单图接受/起草 | 单图续写 tok/s | 单图首字 | 单图续写专家流量近似 |
|---|---:|---:|---:|---:|---:|---:|
| 关（对照） | — | 15.18 | — | 15.44 | 5.29 s | 15.69 GiB |
| 1 | 18/21 | 17.82 | 4/34 | 10.26 | 5.64 s | 23.21 GiB |
| 2 | 24/29 | **20.19** | 3/69 | 8.09 | 5.69 s | 30.83 GiB |
| 4 | 28/42 | 18.83（n=1） | 5/126 | 4.76 | 5.73 s | 39.16 GiB |

- **分段归因**：另跑四个单图 trace，用请求开始和首次 `generate_draft` / 普通 `slot decode token` 分段；对 `[les]` 逐步日志去重并要求 `span=1`，不按 runtime 的 `prefill` 名称推断阶段。四臂真实 prompt（`779` 行）的逻辑专家载荷均为 `31441 MiB`，其三块图像 prefill 均为 `23868 MiB`。续写期主模型输入行数由 `39` 增至 `69/105/160`；上表续写量基于逐步四舍五入的逻辑读取载荷，与该臂全生命周期 staging 上传计数的对账差仅 `5–23 MiB`（含上传 padding 及读日志取整），不是独立的 PCIe 总线测量。
- **选择**：文本宽度 `2` 用于 V1，是短文本吞吐表现最好的候选，不代表首字或尾延迟全面下降。单图宽度 `1` 能减少验证浪费，但比关闭对照仍慢约 `34%`；不宣称已解决图文。源码 [`process_chunk` 路径](../../tools/server/server-context.cpp) 对图像直接喂草稿，和 [`draft_dflash::process()`](../../common/speculative.cpp) 的文本目标层特征注入不等价；这是后续待隔离验证的接受率假设，不是已确认的根因。
- **退出故障**：首次单图宽度 `1` 生成完整后卡在进程退出，最终 watchdog 回收；同参数在 GDB 下和矩阵两次复跑均正常。矩阵中文本宽度 `4` 一次完整生成后 `double free or corruption (out)` / `SIGABRT`，不计入吞吐。两类表现均留档，但未得到故障调用栈，未宣布修复。

证据：`build-vulkan/v0-linux-bc791ce/{width-timed,width-timed-v2,width-trace-v2,exit-triage}/`，逐阶段对账在 `width-trace-v2/phases.log`。

<a id="vulkan-v1-history-bc791ce"></a>

## 2026-11-28｜Vulkan V1 文本：8K / 32K 两轮检索准入

同一主模型、官方 F16 DSpark、top‑8、`bank=256`、宽度 `2`、无额外 RAM 限额，主模型 `41/41` 层卸载到 Vulkan。用模型自身分词构造独立 dispatch 记录，中间埋三组前/中/后记录；初问查三个主码，保留会话后以反序追问三个未出现在首答中的备用码。两档均六项顺序正确、无截断、两轮实际接受草稿、CLI 进程正常退出。仅验证受控文本检索，不等于通用长上下文质量或交互性能达标。

| 文本档（各 1 次） | 主/草稿 GPU 层，批形 | 实际首轮 → 追问 prompt | 追问恢复 / 重算 | 首轮 / 追问首字 | 续写 tok/s（首轮 / 追问） | 整卡峰值 |
|---|---|---:|---:|---:|---:|---:|
| 8K，`n_ctx=10240` | `41/41`、`6/6`，`256/256` | `8322 → 8399` | `8066 / 333` | `45.20 / 2.81 s`（server prompt eval） | `21.90 / 19.48` | `7163 MiB` |
| 32K，`n_ctx=34816` | `41/41`、`3/6`，`256/256` | `32846 → 32923` | `32590 / 333` | `178.62 / 3.03 s`（CLI 首段文字） | `5.88 / 5.79` | `6049 MiB` |

- 8K 首次用 `512/512`，处理至 `5632` token 后整卡剩 `294 MiB`，主动止损。`256/256` 两轮模型正常退出，旧 harness 因误把“追问重算 < 一批”当门槛而报错；日志确认恢复 checkpoint 后是 `256` 个旧 token 加 `77` 个新增 token，已独立核验原始输出和状态。32K 改 `-ngld 3` 为混合 CPU/Vulkan 草稿，F16 KV 与主模型权重未变。两档不能当作单因素尺度/性能对照。
- 32K 主 / 草稿 KV `680 / 340 MiB`（后者 `136 MiB Vulkan + 204 MiB CPU`）。长文本首轮仍慢，两轮累计专家上传 `8K 307.10 GiB / 32K 约 1.10 TiB`，并非物理 NVMe 读量；单次测试不足以把 decode 降速归因给上下文、部分 CPU offload 或接受率其中之一。32K 两轮接受 `8/32`、`6/32`（相较 8K `15/16`、`14/18`）；真实文本位置检索和追问复用已建立，但尚无长图文验收。

证据：`build-vulkan/v0-linux-bc791ce/{history-fixtures,history-width2,history-width2-b256,history-width2-b256-ngld3}/` 及 `history-width2-b256-8k-verified.json`。

<a id="vulkan-pinned-8k-bc791ce"></a>

## 2026-11-28｜Vulkan V2 首个正收益：8K pinned staging A/B

保持 8K V1 同一请求、全 Vulkan 主/草稿、`256/256`、DSpark 宽度 `2` 与 F16 KV，只切换 `LLAMA_MOE_VK_PINNED_STAGING=1`，按 `pageable → pinned → pinned → pageable` 串行复测。pinned 两次均实际分配 `330.00 MiB`、CPU fallback `0`；两臂均热页缓存（`fincore` 前后 `99.89%`，未主动清缓存）。

| 两次中位数 | pageable | pinned | 变化 |
|---|---:|---:|---:|
| 首轮 CLI 首字 | 45.01 s | **31.11 s** | **−31%** |
| 追问 CLI 首字 | 2.84 s | **1.95 s** | **−31%** |
| 追问可见分片 P95（非逐 token） | 147 ms | **109 ms** | −26% |

四次退出 `0`、两轮六个码全对、追问都重算 `333` token；DSpark 两轮接受/起草同为 `15/16`、`14/18`。整卡峰值 pageable `5873–7081 MiB`、pinned 两次 `6022 MiB`；波动较大，不能据此宣称显存下降。**裁决**：pinned 在此热缓存工作负载下的传输路径值得作为有余量的 Vulkan 参考；不默认打开、不外推到冷盘、图文或 Metal。

证据：`build-vulkan/v0-linux-bc791ce/history-stage-ab.log` 和四个 `history-stage-{pageable,pinned}-{1,2}/`。

**32K 全 GPU 复核（一次）**：沿用上面 pinned 及 `256/256`、宽度 `2`，在 `n_ctx=34816` 上让主/草稿 `41/41`、`6/6` 全置 Vulkan。`32846 → 32923` 两轮六个码全部正确，仍只重算 `333`，退出 `0`。首轮/追问 CLI 首字 `123.39 / 2.13 s`，续写 `13.64 / 13.15 tok/s`，追问可见分片 P95 `114 ms`、整卡峰值 `6716 MiB`，总上传仍 `1151829.61 MiB`。相较此前 pageable+部分 CPU 草稿，这是**同时换传输路径和草稿放置**的配置复核，不能拆成两项性能归因；证明该机 32K 文本不必把草稿层留在 CPU，未证明冷盘或长图文交互达标。证据：`build-vulkan/v0-linux-bc791ce/history-stage-pinned-32k-full/`。

## 2026-11-28｜Vulkan 单图置信度探测与退出复查

D3-1 单图宽度 `2`、单次/阈值，`--spec-draft-p-min=0.25/0.50/0.75` 分别得到 `3/69`、`3/47`、`2/31` 接受/起草，`8.26/8.77/10.77 tok/s`；两次 DSpark 关的中位数 `15.56 tok/s`。输出均一致，置信度门槛减少验证但未消除图文降速。后续不能用“更高阈值、几乎不投机”的结果代替 DSpark 的产品收益。

同 argv 文本宽度 4 在 GDB 下追加四次均生成完整且正常退出；先前退出错误未定位，`Vulkan_Host` 缓冲预估差异警告在正常与错误进程都有，不据此归责。证据：`build-vulkan/v0-linux-bc791ce/{image-confidence-v2,text-exit-triage}/`。

<a id="vulkan-dspark-position-bc791ce"></a>

## 2026-11-28｜Vulkan 单图 DSpark 位置契约 A/B（隔离探针）

服务器给 [`draft_params.n_past`](../../tools/server/server-context.cpp) 的是 prompt 行数；草稿将它用作 RoPE 位置起点（[`draft_dflash::draft()`](../../common/speculative.cpp)），同一轮主模型则以 [`server_tokens::pos_next()`](../../tools/server/server-common.cpp) 验证。单图 `732` 个图像行只占 `3` 个 Canvas 位置，首轮 D3-1 实测 **`779` 对 `50`**，短单图 **`767` 对 `38`**。文本两者相同。`minicpmv4_7` 投影器不触发 Gemma 专用因果开关，trace 只有 draft 初始化时 `set_causal_attn(false)`；先前小 `ubatch` 的断言发生在非因果 **草稿** 图像解码，不是主模型突然变为非因果。

复用正式 CLI 及其 Vulkan 后端，通过隔离 `libllama-cli-impl.so` 只切换起草位置为逻辑 `pos_next()`，不改投影器、图像输入特征、验证批或回滚策略；从 `process_token` 记录实际提交 ID。每个样例的 `off / 行数 / 逻辑位置` 三臂分别提交 `40/48` token，和该样例 DSpark-off **逐 token ID 完全一致**。

| 输入 | 旧位置 → 逻辑位置 | 接受 / 起草 | LES 累计上传 | 诊断续写时间 |
|---|---:|---:|---:|---:|
| D3-1 单图 | `779 → 50` | `5/126 → 26/51` | `70.60 → 46.29 GiB` | `8.42 → 3.54 s` |
| 短单图 | `767 → 38` | `8/146 → 29/72` | `75.27 → 51.12 GiB` | `9.02 → 4.95 s` |

**裁决**：位置不一致是这两组低接受率的一个已实测因素；不能把诊断用时当正式性能或声称超过纯目标（off 对照 `2.63/3.06 s`）。D3-1 修正臂生成完整后退出 `SIGSEGV`，短单图修正臂干净退出；D3-1 同位置在 GDB 下追加两次，均为 `26/51` 且退出 `0`，未获得故障栈，不据此关闭生命周期门槛。不把此次崩溃归因为位置修正，也不把它与之前 allocator 报错强行合并。改动仅在忽略目录，未改正式代码。

**独立差异**：[官方模型卡](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-DSpark) 指明图文混合训练及五个目标层；文本用 target hidden → `fc`/RMSNorm → 逐行注入，而图像现状是直接把二维位置下的 `2048` 维 projector rows 喂草稿，文本 `process()` 明确跳过 embedding batch。位置门槛稳定后，才单独比较原始投影注入与保留四个 M‑RoPE 位置平面的目标层融合注入；不能把两个变量一起改。

证据：`build-vulkan/v0-linux-bc791ce/{position-lib,position-ab-v2,position-exit-triage}/` 及 `position-ab-v2.log`。

<a id="vulkan-dspark-position-fix"></a>

## 2026-11-28｜DSpark 逻辑位置正式路径回归

在 `192654b` 上，server 起草参数 `n_past` 改用与目标验证相同的 `server_tokens::pos_next()`；`n_past` 契约注释明确为 `id_last` 的位置。没有保留实验环境开关，未改图片坐标、回滚、模型或 LES。文本 `pos_next()` 等于原行数。

- **正式 CLI**：短文本、D3-1 文本、短单图、D3-1 单图分别 DSpark 开/关，`8/8` 进程退出 `0`，每组贪心渲染输出一致。宽度 `4` 文本仍为 `32/52`、`28/42`；单图变为 `29/72`、`26/51`（接受/起草）；均观测到拒绝后继续生成。
- **逐 token 观察**：另用当前源码构建只记录位置与提交 ID 的影子库，无位置 A/B 开关。四组 `48/40/48/40` token 均与本组关闭 DSpark 的 ID 完全一致；草稿首轮 `past/logical/count` 文本为 `37/37/37`、`648/648/648`，图文为 `38/38/767`、`50/50/779`。有一个 D3-1 图文观察进程完整输出后卡在退出，被 watchdog 回收。正式 CLI 关闭探针的 D3-1 文本/单图各重复 3 次，`6/6` 正常退出。故正式功能回归通过，已知间歇退出问题不随本修正关闭，也不计影子构建时间为性能。

证据：`build-vulkan/dspark-position-192654b/{production,oracle,repeat}/summary.json` 和 `build.log`。使用既有实模 CLI 夹具：现存 HTTP `test_speculative.py` 没有本分支可构建的 `llama-server` 入口，其纯文本小夹具也不会暴露图像行数与逻辑位置的差异；不为此引入新 CI 框架。

**退出停滞取栈**：GDB 作父进程但启动时不跟踪 child，同一 D3‑1 观察构建，第 1 次正常退出，第 2 次在 LES 结束后仍存活，附加取栈成功。主线程在 `libGLX_nvidia.so.0` / `libnvidia-glcore.so.615.78.08` 清理路径等待 `pthread_rwlock_wrlock`；另一线程在 `libnvidia-gpucomp.so.615.78.08`，调用链经 `_nv002nvvm` / `libnvidia-glvkspirv`。不是 inference thread 尚未 join 的栈。取证后回收进程。它定位了**本次**等待所在模块，不能判定具体 pipeline、等待是否永久、其他 `SIGABRT` / `SIGSEGV` 是否同因，亦不能据此排除应用错误。未改系统、驱动或默认策略。证据：`build-vulkan/dspark-position-192654b/parent-exit-watch.log`。

<a id="vulkan-pinned-batch-192654b"></a>

## 2026-11-28｜Vulkan V2：全 GPU pinned 下扩大长文本批形

同一 `192654b` 加 DSpark 位置工作区修正的构建，固定模型、F16 KV、完整 top‑8、宽度 `2`、`bank=256`、主/草稿全 Vulkan、`330 MiB` pinned（无 CPU fallback）；只对照 `n_batch/n_ubatch=256/256` 与 `512/512`。每档每臂一次，设备背景显存均 `1549 MiB`，LES 文件约 `99.9%` 驻页。四进程均退出 `0`，各档两轮六个码全对，同档两种批形的 DSpark 接受/起草计数一致。

| 文本档 | 首轮 CLI 首字（256 → 512） | 追问 CLI 首字 | 两轮 LES 上传 | 整卡 VRAM 峰值 |
|---|---:|---:|---:|---:|
| `8322 → 8399` token | `30.76 → 18.96 s` | `1.93 → 0.78 s` | `307.10 → 177.16 GiB` | `5056 → 5687 MiB` |
| `32846 → 32923` token | `121.86 → 74.23 s` | `2.09 → 0.82 s` | `1124.83 → 629.13 GiB` | `5792 → 7303 MiB` |

32K 首轮首字减少约 `39%`，两轮逻辑上传减少约 `44%`，续写吞吐基本不变。追问重算由 `333 → 81` 个 token 是 checkpoint 落点改变，不外推到其他上下文长度。代价是 32K 峰值多 `1511 MiB`，实际最小余量 `494 MiB`；8K 加 KV 的估算不足以覆盖这次 32K 峰值，不能当准入公式。**裁决**：`512/512` 是余量充分的 Vulkan 大 prefill 候选，`256/256` 仍是保守参考；本轮不改默认，不将热页缓存结果外推为冷盘或长图文性能。

证据：`build-vulkan/dspark-position-192654b/{prefill-run.log,prefill-32k-baseline.log}`，逐次参数、输出与资源轨迹在 `build-vulkan/v0-linux-bc791ce/prefill-192654b-{256,512}-{8k,32k}/`。

<a id="vulkan-teardown-271a47b"></a>

## 2026-11-29｜Vulkan 退出路径：所有权、pipeline 与验证层

固定 `271a47b`、RTX 5060 / NVIDIA `615.78.08`、D3‑1 单图、DSpark 宽度 `4`、完整 top‑8；同一请求仍用上一轮关闭 DSpark 的 40 ID 作为 oracle。Vulkan Loader 实际插入 `VK_LAYER_KHRONOS_validation 1.4.357.0`（并核对进程映射），同步验证开关另以 layer 的 `Current Validation Enabled` 信息核验。正式 CLI 普通、core、sync 三臂均退出 `0`，输出一致，无 VUID 或同步告警。一轮影子 core 触及 `75 MiB` 整卡可用显存被 watchdog 终止，不计通过。

- **pipeline 证据**：影子 backend 复用正式 shader 对象，记录应用侧 Vk pipeline 创建调用开始/返回。首组六次单图都完成同一组 `95` 个创建调用，每次应用侧观测到最多一个在途调用，没有卡在创建 API；最后一个是 `mul_mat_vec_bf16_f32_f32`，不能据此指控它是先前驱动后台编译的任务。此次未复现上一轮无 validation 的驱动锁等待；不能从 API 已返回推断驱动后台线程全结束。
- **确认两个所有权问题**：无模型只初始化/释放 backend，设备还有 `2` 个强引用（全局设备槽 + `ggml_backend_vk_buffer_type_context`）。给离散设备做一次 `4096 B` 往返拷贝，数值逐元素相同，但 `device.sync_staging → vk_buffer.device` 再多一个强引用；实模是 `3` 个引用，含 `2 MiB` staging，无未释放 pinned 项。普通退出未进入设备析构，应用也未显式调用 `vkDestroyInstance`。这与某次退出挂起是否同因独立。
- **静态析构不是安全修复**：影子 probe 在识别出全部余下引用后拆环，未开 layer 的实模 `3/3` 次完成显式 device→instance 销毁、逐 ID 一致；开启 core 的实模在释放 staging 时 `SIGABRT`。无模型在 GDB 中稳定复现：`init` 从 `DestroyFence`、`copy` 从 `FreeMemory` 进入 `vvl::GetDispatchDevice` 后 abort，调用者是 DSO 静态析构（`__cxa_finalize`）。这是影子清理方案自己的反例，不能与原始 `SIGABRT` 或 NVIDIA 锁等待合并。
- **只把销毁提前，可避开这个反例**：v3 将同一诊断清理从静态析构移到无模型 probe / CLI wrapper 的 `main` 返回前（CLI 请求线程和本地上下文已退出）。无模型 `init/copy` 两次在确认启用 core + synchronization 后正常退出且完成 device→instance 销毁，copy 数值不变。实模 control 不做显式销毁；另外 core、sync 各一臂做显式销毁。三臂均退出 `0`、40 ID 一致、无 VUID 或同步告警；显式两臂均走完全部销毁。这个对照验证了静态析构反例与调用时机相关，**没有**复现或关闭原始间歇卡退，也未证明单一进程结束探针足以覆盖长期进程的多 context/动态后端。

证据目录：`build-vulkan/exit-271a47b/`，含 `matrix/`、`matrix-confirm/`、`next/`、`sync-admission.log`、`teardown*/`、`v2-*.pipeline`、`min-gdb-{init,copy}.{log,pipeline}`、`early/`、`early-min-*` 与隔离构建/复验脚本。生产源码、默认设置和驱动未改动。

<a id="vulkan-tier0-e8bf14d"></a>

## 2026-11-29｜Vulkan Tier 0：分段耗时、实用档冷盘、路由与两个长上下文疑点

源码 `e8bf14d198e5e515328d4a3211172765524cede2`，RTX 5060 / NVIDIA `615.78.08`；沿用 V2 的 `mix_q3gud_im` LES、F16 DSpark、完整 top‑8、`512/512`、bank `256`、I/O 线程 `4`、主/草稿全 Vulkan、宽度 `2`、pinned `330 MiB`（无 fallback）。先从 `.#vulkan` 构建正式 CLI，再用隔离库加观测，未改变生产执行与默认值。8K 正式 / 影子对照的双轮回答和投机计数一致；常规影子臂、冷热、DSpark-off 和草稿 KV 诊断臂的贪心回答在每轮逐 ID 一致（共 46 ID，含两个 EOG）。两轮六个检索码均正确。

**首轮热页耗时**（不含加载和分词）。`process()` 的 packed wave 是等待 `preadv` 并行读和线程收尾的墙钟，不是磁盘设备时间；32K 同一批内 worker 读时间累计 `113 s`，不能把它加到墙钟。`slot_ids` 是上传回调内已有回读，不是 `process()` 读取的原始路由。

| 输入 | 主模型 `llama_decode` | packed wave | `slot_ids` 回读 | 上传 API 录制 | 上传前 / 后同步 | DSpark `process()` |
|---|---:|---:|---:|---:|---:|---:|
| `8322` token | `19.01 s` | `7.48 s` | `74 ms` | `7 ms` | `<1 ms / 6.49 s` | `0.33 s` |
| `32846` token | `74.41 s` | `28.63 s` | `283 ms` | `28 ms` | `2 ms / 24.94 s` | `1.04 s` |

32K 此轮首轮上传 `593.83 GiB`。单独在 8K 的三次 512 行批采样，用 Vulkan 设备时间戳夹住已存在的命令缓冲、原 fence 后读取（未加 submit/wait）：专家复制 `369/377/376 ms`（约 `26 GB/s`），相应 host 后同步 `375/383/381 ms`，设备复制字节逐批与 `copy()` 对齐。graph 命令缓冲为 `259/262/491 ms`；最后一批整批目标墙钟也多约 `232 ms`，不能把这些区间视作纯 shader active time 或无重叠相加。17 个 w2 验证批的同口径中位为 graph `18.3 ms`、上传 `35.2 ms`、host 后同步 `40.3 ms`。这支持优先减少读/上传流量和反复提交；消除 `slot_ids` 回读有价值，但单独做不能解释长 prefill 的几十秒。

**16 GiB、禁 swap 冷热配对**。冷臂只给 LES 文件建新 Btrfs reflink inode，`fincore` 验证初始 `0` 驻页；热臂重用原文件（约 `14 GiB` 驻页）。相同档位只变初始 cache；热页可由 scope 外持有，不能把 scope 的低 `memory.peak` 当独立机器 RAM 需求。首字从首个主模型 slice 到 CLI 首次交付文本；续步 P95 用 CLI 对每个提交 token 的交付时间，排除不可见 EOG，不用 `read()` 分片或草稿 token（每轮 `22` 个可见 token、21 个间隔）。这是单次配对，不是服务级 P95。

| 文本 | 首轮首字 热 → 冷 | 追问首字 热 → 冷 | 首轮 / 追问交付 P95（热 → 冷） | 冷臂物理读 / scope 峰值 |
|---|---:|---:|---:|---:|
| 8K | `19.40 → 21.67 s` | `0.78 → 0.78 s` | `110.4 / 111.3 → 115.9 / 111.3 ms` | `13.62 / 14.25 GiB` |
| 32K | `77.04 → 79.76 s` | `0.80 → 0.81 s` | `123.1 / 122.2 → 122.6 / 126.5 ms` | `13.89 / 15.02 GiB` |

物理读取自子进程末次样本，另用 cgroup 分设备 `rbytes` 对账；成功臂退出 `0`、无 OOM、无 swap，追问均只重算 `81` token。8K 第一次冷臂完成同样的回答后出现 `corrupted double-linked list` / `SIGABRT`（无 OOM），不计通过或性能样本；上表是同配置新 inode 重跑。不能把这次退出与先前 NVIDIA 锁等待并为同一原因。8 GiB 未测，不外推。

**路由门槛：Tier 3B 暂不立项。** 另用 8K、32K register 和固定单图长答复（实际 prompt `8331/32855/797`），关闭 DSpark 采干净的单行路由；每组 128 个提交 token、127 个前向，校验每步 40 层 × 8 个不同专家。以下对待测输入完全留出，以另外两个输入的计数排名固定每层专家；表内为覆盖的路由次数、取 40 层平均：

| 留出输入 | top‑16 | top‑32 | top‑48 | top‑64 | top‑128 | top‑64 覆盖 `>55%` 的层 |
|---|---:|---:|---:|---:|---:|---:|
| 8K | `36.65%` | `57.02%` | `71.86%` | `82.17%` | `96.97%` | `38/40` |
| 32K | `35.91%` | `55.27%` | `69.63%` | `80.14%` | `96.42%` | `38/40` |
| 单图 | `14.19%` | `26.95%` | `38.49%` | `48.37%` | `70.75%` | `7/40` |

同一输入前 64 步拟合、后 63 步验证，top‑64 各有 `37/40` 层过线。用全程数据事后排名虽可得到约 `90–91%`，但不是可兑现的固定池命中率。图文跨负载差异及小样本不足以证明固定热池适合产品负载。

**显存跳升：不是固定位置，也未见同量的 Vulkan 分配。** 热页无额外查询的 8K/32K 在 `5120` 批末到 `5632` 批初附近分别跳 `+881/+849 MiB`，同配置另有不跳的臂；冷页在 `512` 批末到 `1024` 批初也可见。8K 同配置关闭 DSpark 未见同级跳升。32K 16 GiB 冷臂同一采样窗口，NVML 整卡 `+880 MiB`、CLI 进程 `+879 MiB`；GGML 无对应 tensor buffer 分配，`VK_EXT_device_memory_report` 只记录到设备本地 heap、`VkDevice` 对象关联的 `+12 MiB`。因此不是桌面进程占用变化，也不能把未解释的约 `867 MiB` 归给新增 KV/compute buffer；该扩展[不要求上报驱动的底层共享大块](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_device_memory_report.html)，实际驱动分配/驻留原因仍待定位。`488.7 MiB` 是另有实测的草稿 compute buffer，不与此跳升合并归因。

**接受率下降：长草稿历史是原因之一，非预留容量或输出换样。** 8K 只把 `n_ctx` 增为 `34816`，接受数仍为 `15/16`、`14/18`；32K 完整历史降至 `8/32`、`6/32`，首个建议已与目标不同，不是在首轮拒绝回滚之后才发生。32K 同一输入只在起草前缩短草稿可见 KV 至末尾 `8192` 个位置（首次 `0…32845 → 24654…32845`，绝对位置和目标历史不变），接受数回升到 `11/26`、`12/24`，两轮生成耗时 `1.79/1.89 → 1.49/1.40 s`；逐 ID 一致。但交付 P95 `118.4/123.9 → 118.1/123.6 ms` 基本不变，接受率也未回到 8K 水平。这是诊断臂，不启用裁剪策略，不声称已区分注意力内容影响和数值/形状效应。

证据：`build-vulkan/tier0-20261129/`。`warm{8,32}-probe/`、`gpu8/` 是 CPU/设备计时；`scope-{warm,cold-retry}-8k/`、`mem-{warm,cold}-32k/` 含 cgroup 与资源轨迹；`scope-cold-8k/` 保留失败；`route-v2-*/route-coverage.json` 含逐层直方图与留出；`warm8-ctx32/`、`history32-{full,tail8}/` 为接受率对照。隔离构建、复跑与分析脚本同目录，不纳入生产路径。

<a id="vulkan-tier1a-e8bf14d"></a>

## 2026-11-29｜Vulkan Tier 1A：单图目标特征注入与合批独立对照

仍用 `e8bf14d198e5e515328d4a3211172765524cede2` 和 D3‑1 单图、固定 V 4.7 LES / F16 DSpark / 投影器、`512/512`、单 slot、完整 top‑8、330 MiB pinned（无 fallback）、热文件。正式 CLI 构建通过；只在隔离库中改变草稿图像输入，原 MTMD helper 每次成功完成目标前向后，在下一批覆盖输出前读取 `[4,12,20,28,36]` 层特征，走既有 DFlash 融合及 KV 注入。原图像子批 `252/240/240` 的四个 section-major M‑RoPE 位置平面与注入端逐批哈希相同；起草首位置仍为 `50` 而非行数 `779`。该臂不再为草稿重复运行投影器，首字差异包含这笔收益，不是特征融合本身的加速。

所有完成的图像臂与已有 **DSpark-off 40 ID oracle** 完全一致，包括非零退出但完整交付的那臂；D3‑1 纯文本共享路径也复核 40 ID 一致、接受数仍为 `28/42`。特征注入正确后才单独开启 `MB_MEDIA_EMBD_BATCH=1`，把相同 779 行的目标前向从 8 次减到 `503 + 276` 两批，合批位置逐批核对一致。未做全词表 logits 等价声明。

**交错复测**：每臂尝试 3 次，表中只统计正常退出且通过核验的中位数。首字取服务端 prompt eval 至首 token 决策（不含加载）；续写按最终提交 token，P95 取 CLI 对每个可见 token 的相邻交付间隔，不是 `read()` 分片。

| 单图配置 | 通过 | 首字 | Prefill 上传 | 续写 | 交付 P95 | 接受/起草 |
|---|---:|---:|---:|---:|---:|---:|
| 原批形，DSpark-off | `3/3` | `3.81 s` | `30.71 GiB` | `17.84 tok/s` | `61.0 ms` | — |
| 原批形，raw projector w4 | `2/3` | `4.11 s` | `30.71 GiB` | `12.29 tok/s` | `224.0 ms` | `26/51` |
| 原批形，目标特征 w4 | `2/3` | `3.93 s` | `30.71 GiB` | `24.13 tok/s` | `156.4 ms` | `27/44` |
| 合批，DSpark-off | `3/3` | `2.35 s` | `17.92 GiB` | `18.10 tok/s` | `61.0 ms` | — |
| 合批，目标特征 w4 | `3/3` | `2.47 s` | `17.92 GiB` | `24.31 tok/s` | `153.9 ms` | `27/44` |
| 合批，目标特征 w2（独立宽度复测） | `3/3` | `2.46 s` | `17.92 GiB` | `23.91 tok/s` | `115.4 ms` | `23/32` |
| 合批，目标特征 w1（独立宽度复测） | `3/3` | `2.47 s` | `17.92 GiB` | `20.60 tok/s` | `93.1 ms` | `16/23` |

**裁决**：合批使同一 w4 特征注入的首字和 prefill 上传分别降约 `37%` 和 `42%`；不依赖 DSpark 的 off 臂也得到同样的上传收益。w2 相对同批形 off 的续写吞吐高 `32%`，从开始处理 prompt 到提交 40 token 的服务端总时长约 `4.13 s` 对 `4.56 s`，但交付 P95 仍约 `1.9×`；w1 也未追平 off。保留“合批 off”低尾延迟参考和“合批特征 w2”吞吐候选，不改默认、不外推到长图文或 Metal。

**稳定性与晋级边界**：raw 臂一次在 `87 MiB` 可用显存被 watchdog 回收，首轮准入另有一次 `48 MiB` 止损；不计性能。未合批的特征注入一轮交付完 40 ID、打印 LES final 后 `SIGSEGV`，无栈，不能与已知 NVIDIA 退出卡死归为同因。合批成功不关闭退出门槛。`MB_MEDIA_EMBD_BATCH` 当前会在 encode/decode 全部成功前推进 `slot.prompt`，失败回滚与缓存复用未验证；提升为可维护的默认关闭实验前，需在固定图文追问及中断/错误路径验证不会复用半提交的主/草稿状态。

证据：`build-vulkan/tier1a-20261129/`；`gate-v2-*`、`gate-batch` 和 `gate-text` 是路径及数值准入，`matrix-*` 是五臂交错复测，`narrow-*` 是独立宽度对照。`run.json`、`summary.json`、原始日志、资源轨迹及隔离构建脚本一并保留；首版未实际进入特征 hook 的 `gate-fused` 不计候选成绩。

<a id="vulkan-tier1a-boundary-e8bf14d"></a>

## 2026-11-29｜图文缓存与失败边界（隔离实模）

沿用同一 D3‑1 单图，追加固定日期追问；关闭进程级 prompt cache，仅测 slot 前缀/检查点，并单独强制全算作 oracle。原两批 `503+276` 均跳过循环状态检查点，off 和特征 w2 虽答对，却都在追问重算 `854` 行。保留原 token 路径的末尾 `4` 个文本 token 后，批形为 `503+272+4`、首轮上传 `18.78 GiB`（原碎批 `30.71 GiB`）；恢复 `775` 行的检查点，w2 主/草稿逻辑最大位置均为 `45`，追问仅补算 `75+4` 行。w2 单次追问 prefill `2.72 → 0.75 s`、上传 `19.50 → 6.28 GiB`（同候选全算 → 有缓存）；off、w2、缓存和全算两轮均逐 `40+21` ID 一致，w2 接受/起草不变（`23/32`、`13/16`）。

- **准备失败反例**：模拟第二个图像块准备失败，原返回 `0` 混同“未走合批”，已推进 `261` 行但 KV 空；最终只计算 `518` 行，却报 `779`，没有请求错误且错 `8/40` ID。清理候选区分拒绝接管与失败；off、w2 各一次返回单个请求错误、零提交，清空 slot 后原 context 重试恢复 `40+21` ID 和 `775` 行缓存。
- **第二批草稿处理失败反例**：目标前向已成功、草稿未追上时，模拟 `common_speculative_process` 失败；原分支不回错误，空批重试触发 `SIGABRT`。清理候选同步后丢弃两侧序列、prompt 与检查点，回单个错误、零提交；原 context 在重试第二批时反复触及 `44–45 MiB` 空闲显存被 watchdog 回收，**不认可就地复用**。故障请求回执后退出 `0`，新进程新 context 重跑则通过 `40+21` ID 与缓存追问。没有放宽止损线，也未覆盖真正的后端 EIO/abort、多 slot 或非 M‑RoPE。

证据：`build-vulkan/tier1a-boundary-20261129/` 的 `legacy-v2-*`、`final-*`、`draft-error-exit/`、`draft-new-context/`、`draft-same-context-memory/`；生产路径未改变。

<a id="vulkan-tier1b-cpu-ids-e8bf14d"></a>

## 2026-11-29｜Vulkan Tier 1B：排除线程池热页提速，消除 `slot_ids` GPU 回读

对照固定 `e8bf14d`、LES 主模型与 F16 草稿、`512/512`、完整 top‑8、宽度 2、4 个 I/O worker、全 Vulkan、`330 MiB` pinned。先核对工作区已有 `LLAMA_MOE_VK_IO_POOL` 及三组 8K 热页 A/B：六次均退出 `0`、检索码和两轮上传字节一致；首轮首字中位 `19.00 → 19.15 s`，仅首轮 packed wave 中位 `7.19 → 7.37 s`。没有热页收益，不开启默认，也不把结果外推为冷盘裁决。

**CPU 槽位数据**：独立影子 A/B，I/O 池保持关闭。通过 scheduler 当次 split 的精确 input→copy 绑定取得 CPU 已生成的槽位数据，核对 op、设备、形状、布局；不读已经可能被 allocator 回收的原指针。直接查找只覆盖 `1520/4560` 次；后续 split 会复用同一个目标 `slot_ids`。在第一次绑定时保存自持有字节，仅在本次图执行内按目标张量身份复用，下一次前向清空标识；不能证明来源时继续走原回读。未改上传字节、范围或同步边界。

| 固定热页输入 | 两轮 `slot_ids` GPU 回读 | 首轮 `copy()` 取槽位耗时 | 首轮首字 | 缓存追问交付 P95 |
|---|---:|---:|---:|---:|
| 8K，交错两次/臂的中位 | `4560 → 0` | `78.56 → 3.26 ms` | `20.02 → 19.75 s` | `115.6 → 110.5 ms` |
| 32K，一次/臂 | `12120 → 0` | `295.59 → 12.16 ms` | `76.82 → 76.36 s` | `128.6 → 122.4 ms` |

统计范围含初始化图执行的回读计数，耗时列只含首轮 prefill。8K 和 32K 两轮上传仍分别为 `181409.41 / 644229.08 MiB`，各与既有逐 `46` ID、六个检索码及接受数一致。8K 的 `4560` 次独立核对模式均与 GPU 上的槽位字节完全一致；D3‑1 单图 w2 和启用 Vulkan 同步验证的 DSpark-off 均与原 40 ID oracle 一致，后者无 hazard/VUID。小型 `ubatch=1` staged probe 的 6 步**全词表 logits 逐字节一致**；独立单槽边界仍返回 `-3`（decode/prefill EIO）和 `2`（abort），后续重试均 `-3`。未叠加 Tier 1A 合批或开启 I/O 池。

**裁决**：去回读减少了这段 CPU 等待/读数，样本中有约 `0.6–1.3%` 首字收益；不把整笔首字差都归因于它。32K 首轮仍花约 `29.6 s` 在 packed wave、`24.9 s` 在上传后等待。目前保留为独立候选，不新增正式 scheduler API 或默认开关；下一刀优先对能安全合并的同步/提交做 A/B。

证据：已有池的 `build-vulkan/tier1b-pool-20261129/{base,pool}{1,2,3}/`；CPU 槽位影子构建与实测在 `build-vulkan/tier1b-cpu-ids-20261129/`，含 `verified-reuse/`、`b2-*`、`long-*`、`sync-off-d3/` 及 `logits/`。保留工作区原有线程池改动，本轮未修改生产源码。

<a id="vulkan-tier1b-submit-70dd5f8"></a>

## 2026-11-29｜Vulkan Tier 1B：同层目标缓冲区复用与 fence 提交

`70dd5f8` 上的隔离构建，保持固定 V 4.7 模型、完整 top‑8、pinned staging；CPU 槽位复用和 I/O 池关闭。D3‑1 单图 DSpark-off 的 `48` 次目标图（含初始化图）共 `1920` 个「图 × 层」样本，gate/up/down 每组均分属三个 split、共用一个目标 `slot_ids`。按同一 `ggml_backend_buffer` 内的完整张量字节范围，`1008` 组有一个重叠对、`912` 组三对均有重叠；gate/up 目标范围完全共址 `1488` 次。slot 选择相同的情况下，共址的 gate/up 提前一起上传会覆盖先消费的权重。当前没有三个权重同 split 的批量提交入口，不能把 [ggml‑org/llama.cpp@055c3c26e](https://github.com/ggml-org/llama.cpp/commit/055c3c26efe6995c99344417ddedb2f54d1aeeb4) 的批量传输 API 直接用作跨 split 提前上传。

**独立微优化**：仅限同一 compute queue 的 pinned 专家上传，把原 fence 附到已有的命令 submit，替代紧随其后的空 submit；不删 CPU 等待、重置或源/目的缓冲区别名保护，不涉专属 transfer queue。8K 热页两轮每次 `4560` 个上传边界，空 submit `4560 → 0`，等待仍 `4560`；上传仍 `181409.41 MiB`、双轮逐 `46` ID、检索码与接受数不变。两次/臂交错中位：首轮首字 `20.158 → 20.124 s`，上传后等待 `6.687 → 6.687 s`，追问逐 token P95 `118.8 → 117.1 ms`。首字差仅 `34 ms`，小于关闭臂两次间差 `90 ms`，**没有测出可归因的净加速**。

单图在实启 Vulkan 同步验证下附挂 `5760` 次 fence，保留全部等待，无 hazard/VUID，与原 40 ID 一致；短 staged probe 的 6 步全词表 logits 逐字节一致。独立单槽仍为 decode/prefill EIO `-3`、abort `2`、失败后重试 `-3`，未进入附挂路径。裁决：不晋级空 submit 微优化，不生搬批量 API。推进真正的上传/计算重叠前，须先证明跨 split 的读写顺序和 pinned 源生命周期；若改为独立目的区，还须单独核算显存。先按 Tier 1C 测小草稿 `ubatch`，为后续双槽/重叠实验腾出实测余量。

证据：`build-vulkan/tier1b-submit-20261129/`，含 `trace-d3/structural.json`、`sync-attach-d3/`、交错 `base*` / `attach*`、`logits/` 和影子构建脚本。未改生产路径或覆盖工作区已有线程池改动。

<a id="vulkan-tier1a-prod-consolidation"></a>

## 2026-11-30｜分支收敛与 Tier 1A 生产路径实模回归

完成 `experiment/les-ssd-streaming` 的模块级提交收敛、工作区资产/证据归档清理，并将 Tier 1A（图文 5 层目标特征注入与合批失败收口）从影子库整合进生产源码后在固定基准机完成全量复验：

- **提交链收敛（基于 `tc-mb/master@d364fca`）**：按独立可审 PR 模块顺序重建 `be9799e`（M0：DSpark 逻辑位置）→ `5cab915`（M2：GGUF/量化/打包校验）→ `c142a38`（M1：非 UMA context 存储、`copy_callback`、`test-les`）→ `29423c0`（M3：Metal 容错与对齐测试）→ `ac6bf96`（M4：`LLAMA_MOE_VK_PINNED_STAGING=1`）→ `5ec0cfb`（M5：单槽流式/双缓冲/`FADV_RANDOM`）→ `a3eeff2`（Tier 1A：`LLAMA_DSPARK_MEDIA_FEATURES=1` 与 `MB_MEDIA_EMBD_BATCH=1` 收口）。丢弃未提交的负收益 `les_io_pool`；已止损的 A1 两层 Vulkan L1 原型及重构前快照归档于本地 tag `archive/experiment-les-vulkan-l1`（`b3a30e9`），不再留在活跃分支。
- **资产与证据整理**：派生模型迁入 `/home/sakura/workspace/llm/models/`（`MiniCPM-V-4_7-35B-A3B-mix_q3gud_im-LES.gguf` `15,504,371,712 B`、`dspark-MiniCPM-V-4_7-35B-A3B-F16.gguf` `789,442,368 B`、`Qwen3.5-122B-A10B-Q4_K_M-LES.gguf` `76,537,466,880 B`）；14 组历史证据迁入 `build-les-evidence/`。
- **单元、打包与单槽脚本回归（`a3eeff2`）**：
  - `ctest --test-dir build-vulkan -R "^test-les" --output-on-failure`：**`23/23` 通过**；
  - `tools/moe/test_convert_les_gguf.py`（`uv` 提供 `numpy`/`pyyaml`/`tqdm`）：**`4/4` 通过**；
  - `tools/moe/vulkan-single-slot/run.sh`（`MiniCPM-V-4_7-35B-A3B-Q4_K_M` / `-LES`）：`pinned-staging`（与 staged logits 逐字节一致）、`faults`（`fail` / `abort` / `prefill-fail` 均按 `-3`/`2` 阻断）、`bounded`（2 GiB cgroup v2 下 `bounded/warm logits: byte identical`、`swap=0`）、`smoke-no-eval`（`native/staged/single` 6 步全部 `NMSE=0 / bitwise=True`）全部通过。
- **Tier 1A 生产路径实模 Vulkan 回归（`a3eeff2`，固定 `mix_q3gud_im-LES` + `F16 DSpark` + `mmproj-model-f16-4x.gguf`、`512/512`、`bank=256`、`LLAMA_MOE_VK_PINNED_STAGING=1` 实际 `330.00 MiB`、`--cache-ram 0`）**：

| 回归臂 | 环境变量（相对基线增量） | `prompt eval` | 起草 / 接受 | 退出码 & 生成文本对照 |
|---|---|---:|---:|---|
| **Arm A**（单图两轮 `DSpark-off`） | 默认全关 | `779` / `79` | — | `rc=0`；首轮 `"This image shows the front page..."`，追问 `"The date printed on the newspaper..."` |
| **Arm B**（单图两轮 `Tier 1A w2`） | `MB_MEDIA_EMBD_BATCH=1 LLAMA_DSPARK_MEDIA_FEATURES=1` | `779`（`503+272+4`）/ `79`（`75+4`） | `23/32` / `13/16` | `rc=0`；两轮生成文本与 Arm A **逐字符一致**，正确复用 `775` 行检查点 |
| **Arm C**（纯文本 D3-1 `w2` 开/关特征） | `LLAMA_DSPARK_MEDIA_FEATURES` 关 vs `1` | `648` vs `648` | `24/29` vs `24/29` | `rc=0`；开/关生成文本**逐字符一致** |
| **Arm D**（单图单轮非合批特征回调） | `LLAMA_DSPARK_MEDIA_FEATURES=1`（无合批） | `779`（`252/240/240`） | `23/32` | `rc=0`；`mtmd_helper_eval_chunk_single_cb` 路径输出与 Arm A 首轮**逐字符一致** |

**裁决**：分支源码、单元/单槽回归与 Tier 1A 生产路径功能等价全部通过（未另做多轮中位数性能计时；合批与特征注入保持默认关闭开关）。证据保留于 `build-les-evidence/tier1a-prod-20261130/`。
