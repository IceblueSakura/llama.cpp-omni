# `experiment/les-ssd-streaming` 交接卡与现行方向

> **维护约定（2026-11-30 更新）**：`docs/les/` 仅维护两份活文档——本文件（就地覆盖）与 [RESULTS.zh.md](RESULTS.zh.md)（只增不改实测台账）；上游原版文件保持不动。当前开发基线为 `tc-mb/master@d364fca`（含 #164、#167），收敛后的模块提交链见 `git log --oneline d364fca..HEAD`（已止损的 A1 两层 Vulkan L1 原型归档于本地 tag `archive/experiment-les-vulkan-l1`）。台账中的旧 SHA 仍是当时实测所用的版本。

---

## 1. 现行目标与硬约束

**先优化 MiniCPM‑V 4.7 35B‑A3B，再研究 MiniCPM‑o 全双工。** 固定 V 4.7 的 `mix_q3gud_im` 主权重、配套 DSpark 草稿和完整 top‑8，图文对照固定投影器与输入。在给定预算下扩大**有效上下文**，降低长文本/图文的首字延迟（TTFT）和长历史后追问的续步 P95；吞吐按最终提交给用户的输出 token 计算，不按草稿 token 计算。

- **开发顺序：Vulkan 为主，Metal 后续回灌。** Linux x86 独显是首个实现、归因和验收平台（目标配置 32 GB RAM + 8 GB VRAM）；候选改动在 Linux 站稳后再做 Windows Vulkan 的独立 I/O 与上传复验。MacBook、iPhone、iPad 的 Metal 路线保留；现有 Metal 结果用于回归参考，后续复用已验证的公共机制、测试与输入，按 UMA 工作集和应用内存限制独立验证，不照搬独显 staging。Metal 专属未决项不阻塞 Vulkan 开发；修改公共执行路径时仍保留 Metal 定向回归。本阶段不做 Android、CUDA 或 ANE。
- **预算**：Linux 第一基准仍是 9900X / RTX 5060 `8151 MiB` / `61.94 GiB` RAM / Btrfs NVMe。`2 GiB` 进程组限额、禁 swap 只作冷盘压力回归；实用档按需选 `8/16 GiB` 或本机不限额，分开报首跑和重复请求，不把限额等同于目标机物理 RAM。可选 Host/VRAM 热缓存不是准入前提。
- **正确性**：保留原路由和归并语义；同后端同配置参考 `NMSE < 1e-4`，优先逐字节一致。保留 `ubatch=1` 的单槽参考以及中断/读 EIO 的 fail-closed 边界（`-3`/`2`，失败后重建 context）；新实验默认关闭。

<a id="les-next"></a>

## 2. 下一步：Vulkan 性能提升顺序与退出稳定性门槛

1. **当前基线与瓶颈（Vulkan）**：[V0](RESULTS.zh.md#vulkan-v0-bc791ce) 短/真实请求与 [V1](RESULTS.zh.md#vulkan-v1-history-bc791ce) 文本 `8K/32K` 前中后检索及缓存追问通过（文本宽度 `2`、`256/256` 作保守参考）；[V2 pinned staging](RESULTS.zh.md#vulkan-pinned-8k-bc791ce) 在 8K 热缓存首轮/追问首字均约 `−31%`（实际 `330 MiB` pinned，无 fallback）；[V2 批形对照](RESULTS.zh.md#vulkan-pinned-batch-192654b) 将 32K 热缓存首字降至 `74.23 s`（两轮上传 `1124.83 → 629.13 GiB`），但整卡峰值 `7303 MiB`（仅剩 `494 MiB`）。[Tier 0 复测](RESULTS.zh.md#vulkan-tier0-e8bf14d) 拆出 32K 首轮 packed I/O 墙钟 `28.63 s`、上传后同步 `24.94 s`；约 `850–880 MiB` 的运行中显存跳升并非 32K 或 `~26K tok` 固定阈值，也不等于草稿 `488.7 MiB` compute buffer。单图 `779` tok 当前拆成 8 次 `llama_decode`（`30.5 GiB`）；热页 decode 因 `decode_window=0` 命中率为 `0%`，32K w2 的首轮接受率由 8K 的 `94%` 降至 `25%`。基准机 RTX 5060 与根桥均支持 PCIe 5.0 x8，NVMe 为 Micron 3400。Vulkan 构建使用 `.#vulkan` 内的 `cmake --build build-vulkan --target llama-cli`；旧 `Q4_K_M-LES` 不作本线基线。
2. **退出稳定性门槛（独立保留，与性能主线并行收口）**：[正式路径回归](RESULTS.zh.md#vulkan-dspark-position-fix) 已提交 `pos_next()`（四组逐 token 等价）。[本轮验证](RESULTS.zh.md#vulkan-teardown-271a47b) 确认设备残留 `device.sync_staging → vk_buffer.device` 与 `buffer_type.context` 强引用，应用侧 95 个 pipeline 创建均返回，未定位原 NVIDIA 清理/编译线程锁等待对应的具体 pipeline。**不要用库静态析构补关设备**（validation 下无模型也会 abort）；提前至 `main` 返回前则通过无模型和实模 core/sync 对照。后续在活跃上下文全部释放后定义显式停机顺序，补齐多 context、CPU-only、动态加载边界（保留 init/copy 与实模 40 ID oracle）；原间歇卡退仍需同负载复现才可关闭。关闭 DSpark 只作诊断。

### 性能提升执行顺序（新会话直接按此顺序推进）

| 顺序 / 阶段 | 目标与关键动作（代码入口 / 证据依据） | 验收与裁决门槛 |
|---|---|---|
| **Tier 0｜决定性量测** | [已测](RESULTS.zh.md#vulkan-tier0-e8bf14d)：16 GiB 冷热、逐 token 交付、前向/packed I/O 与上传等待分段、设备时间戳抽样、长文本/单图各 127 步路由；32K 只缩短草稿可见 KV、保留绝对位置的对照改善接受率但未改善交付 P95。 | **Tier 3B 暂不立项**：留出输入时 top‑64 在单图平均仅 `48.37%`，且未达到每层 `>55%`。显存跳升已确认归属推理进程，不是 ggml 新增同等大小的 buffer；具体驱动分配/驻留来源仍是 Tier 1C 残项。 |
| **Tier 1A｜图文净收益闭环** | [单图影子对照](RESULTS.zh.md#vulkan-tier1a-e8bf14d) 与[缓存与故障复测](RESULTS.zh.md#vulkan-tier1a-boundary-e8bf14d) 已整合入生产源码（`a3eeff2`，[生产回归](RESULTS.zh.md#vulkan-tier1a-prod-consolidation)）：保留 4 个文本尾 token 后用 `503+272+4` 批形复用 `775` 行检查点，追问只算 `79`，失败时同步清理两侧序列/prompt/检查点并回错。 | 生产四臂验证通过（Arm B `23/32`、`13/16` 与 Arm A 逐字符一致；Arm C/D 通过）。影子库曾测合批 w2 续写 `23.91 tok/s` 对 `18.10 tok/s`，交付 P95 `115.4 vs 61.0 ms`；草稿失败后原 context 重试仍触显存止损，**只认可退出后新 context 重跑**。默认关闭。 |
| **Tier 1B｜传输与同步瘦身** | [CPU 槽位数据](RESULTS.zh.md#vulkan-tier1b-cpu-ids-e8bf14d) 消除 8K/32K 的 `4560/12120` 次 GPU 回读，首字改善有限；I/O 线程池在 8K 热页无提速。[split 观测](RESULTS.zh.md#vulkan-tier1b-submit-70dd5f8) 确认三份权重跨 split 且目标重叠，不能直接合批预上传；同队列去空 submit 未测出净收益。 | 保持现有同步与默认。后续须证明跨 split 生命周期并守住 `NMSE < 1e-4`、Vulkan sync validation `0 hazard`、单槽 `-3`/`2`。充裕 RAM 档可独立评估 `mmap` + `memcpy`，冷盘/单槽仍严格走 `preadv + FADV_RANDOM`。 |
| **Tier 1C｜VRAM 瘦身** | ① 解耦草稿 `n_ubatch(ctx_dft)` 至 `64/128`（`draft_dflash::process()` 已有内部分块循环，预计省 `370–430 MiB`）；<br>② 延续 Tier 0 的进程与设备内存对账，定位并消除约 `850–880 MiB` 的运行中跳升；<br>③ 仅在扩 64K 或腾热池空间有证据需要时，再单独评估草稿/主模型 `Q8_0` KV。 | 释放 `1.2–2.0 GiB` VRAM 余量，不降 8K/32K 检索正确率与草稿接受率；显存余量稳定后再测长图文与 `64K`（V1 扩展）。 |
| **Tier 2｜Prefill 架构突破**<br>（V2：长上下文与冷盘） | 消除 32K `64 × 40` 层造成的 `49×` 流量放大（`629 GiB` vs 整模专家 `12.89 GiB`）：<br>• **方案 A（局部）**：批内按专家分桶有界聚合（打破 `ubatch=1` 冷盘限制）；<br>• **方案 B（推荐终极解）**：**层优先 Super-Batch 流式 Prefill**（`S=4K..8K`，残差流 `X[2048, S]` 仅 `32–64 MiB`；每层先以 `ub=256` 跑 Attn/GDN 更新 `KV[l]/RS[l]`，再按 16–32 专家双缓冲流式跑完该层全 `S` token，并在 `[4,12,20,28,36]` 导出隐藏态喂 DSpark；尾段 checkpoint 留常规路径，abort 回滚至 pre-superbatch 点）。 | 新路径默认关闭；单独验 Gate C 多行 `Q8_1`、完整 top‑8 与 abort/EIO 故障边界；32K 专家流量压至 `13–52 GiB`、冷/热 TTFT 均可重复改善后才扩展并回灌 Windows / Metal UMA。 |
| **Tier 3｜Decode 架构突破**<br>（V3：续步吞吐与 P95） | 吸取 A1（Gate 1 = STOP）教训，按实际路由数据推进：<br>• **3A（异步流水线）**：层内双设备槽重叠（扩展 `LLAMA_MOE_MATMUL_SPLIT` 至 Vulkan `transfer_queue`）+ 激活 `#163` `lookahead` 跨层预测预上传；<br>• **3B（全 40 层 VRAM 热专家池）**：**当前 HOLD**；仅当留出负载显示每层 top‑48~64 覆盖 `>55%` 时立项，用 Tier 1C 腾出的 `2–3 GiB` VRAM 常驻热专家并复用 `prewarm_experts()`，命中零读盘/零上传；<br>• **3C（算子尾段）**：传输不再占主导后再按需从 `llama.cpp-omni-operators` 摘取 `D02-Vk`（MoE prepass）/ `D07-Vk`（CM2 KV）。 | 以每个最终提交 token 的耗时、逐 token P95 与字节数裁决，不以接受率替代净速度；Windows 和 Metal 待 Vulkan 机制稳定后回灌。 |

**下一步**：Tier 1B 的直接跨 split 合批被目的区重叠否决，去空 submit 也未测出净收益。先做 Tier 1C 的草稿容量单变量 A/B：主模型仍用 `512/512`，仅在 `tools/server/server-context.cpp` 创建 DSpark 草稿 context 时把 `n_ubatch` 从 `512` 降到 `128`；用固定 8K/32K 量显存、逐 ID、接受率与交付 P95，`64` 仅在 `128` 过关后评估。图像 raw 草稿旧路径可能因非因果批宽受限，不混入此轮；保留 Tier 1A 合批/缓存和退出门槛。显存余量经实测确认后，再评估有明确读写依赖和源生命周期的上传/计算重叠，不把现有 `dst` 当独立槽。

**已有证据如何使用**：沿用 [RESULTS.zh.md](RESULTS.zh.md) 的 Gate C 数值归因、Gate B 单槽/双缓冲回归、A0 与 pinned staging 对照。旧 V 4.7 `Q4_K_M` 的 D3-1 文本/图文 TTFT 为 `168.46 / 193.00 s`，prefill 占请求读盘 `93% / 95%`，是 V2 的依据，不是 V0 的成绩。Qwen 122B D3-2/3 只作超 RAM 容量和读放大回归，不排长文本/图文扩测。A1 两层 L1 保持 **Gate 1 = STOP**，不扩层、不送审；PR 拆分继续暂停。

**Metal 状态**：`bc791ce` 在 `sakura-mac`（M5 / 32 GiB）通过[小型 P0](RESULTS.zh.md#metal-p0-bc791ce)及[追加 P0、固定模型 smoke](RESULTS.zh.md#metal-p1-v0-bc791ce)。文本和单图均实际投机并完成，但不能宣布 DSpark 数值门槛关闭。P1 默认原始 GGUF 在单进程加载时触发内存压力止损，尚无独立全词表数值对照；不在该机重试同一加载路径。P1 不阻塞 **LES 路线的开发和归因**，但仍限制对原始格式等价性的声明；需更大 UMA 或经验证的低风险原生 Metal 对照。

**何时转向 Omni**：固定 V 配置已在 Linux Vulkan 和至少一台 Metal 真机复现，已定位 `8K → 32K` 的主要代价，并有一项同预算真实图文净收益，再进入 MiniCPM‑o 4.5。先用[现有全双工 profiler](../../tools/omni/perf/DUPLEX_PROFILING.md)建立 LISTEN/SPEAK 决策 P95、首段音频 P95（均对照输入帧间隔）与平均 TTS RTF `< 1` 的基线。首个问题是用户打断时旧语音何时停止、何时恢复监听：用统一时钟区分计算与排队，再按证据借鉴 GStreamer 的有界队列、背压或取消/flush；不预设引入库或改写流水线。

---

## 3. 实验开关、复验入口与本地资产

- **默认关闭实验开关**：
  - 图文 staged 提速：`LLAMA_MOE_VK_PINNED_STAGING=1`（需要充裕 Host RAM，与单槽互斥）
  - 图文 DSpark 目标特征注入：`LLAMA_DSPARK_MEDIA_FEATURES=1`（支持单 chunk 回调与合批路径）
  - 图文混合整段 embedding 合批：`MB_MEDIA_EMBD_BATCH=1`（单 slot M‑RoPE，自动保留 4 尾 token 检查点并在失败时清理状态）
  - 单槽超内存流式：`LLAMA_MOE_VK_SINGLE_SLOT=1`（需配合 `LLAMA_MOE_DECODE_WINDOW=0`）
  - 同层双 Host 缓冲：额外加 `LLAMA_MOE_VK_SINGLE_SLOT_READ_AHEAD=1`
  - Linux 单槽关内核预读：额外加 `LLAMA_MOE_VK_SINGLE_SLOT_FADV_RANDOM=1`
  - 已归档实验（仅留本地 tag `archive/experiment-les-vulkan-l1`）：A1 两层 L1（`LLAMA_MOE_VK_L1_SLOTS`）
- **日常回归（`.#vulkan` devShell + 单一构建目录 `build-vulkan/` + [run.sh](../../tools/moe/vulkan-single-slot/run.sh)）**：

```sh
ctest --test-dir build-vulkan -R "^test-les" --output-on-failure
PYTHONPATH=$PWD/gguf-py uv run --no-project --with numpy --with pyyaml --with tqdm python3 -m unittest tools/moe/test_convert_les_gguf.py
bash tools/moe/vulkan-single-slot/run.sh build-vulkan "$LES_GGUF" pinned-staging
bash tools/moe/vulkan-single-slot/run.sh build-vulkan "$LES_GGUF" faults
bash tools/moe/vulkan-single-slot/run.sh build-vulkan "$LES_GGUF" bounded
bash tools/moe/vulkan-single-slot/run.sh build-vulkan "$NATIVE_GGUF" "$LES_GGUF" smoke-no-eval
# Qwen 122B 冷盘短文本复验（不覆盖既有证据；输出头留 CPU）
QWEN_RUN_FADV_RANDOM=1 python3 build-les-evidence/qwen122b-d3/run-short.py <new-name> 40 2 single cpu-output
```

- **本地模型与证据留存**：
  - V0 主模型与投影器：`/home/sakura/workspace/llm/models/MiniCPM-V-4.7-35B-A3B-gguf/`（含派生 `MiniCPM-V-4_7-35B-A3B-mix_q3gud_im-LES.gguf` 与已校验草稿 `dspark-MiniCPM-V-4_7-35B-A3B-F16.gguf`）。上方 `run.sh` 命令复验既有机制，不代替 V0 / Tier 1A 的 CLI + DSpark 验收。
  - 共享权重 `/home/sakura/workspace/llm/models/Qwen3.5-122B-A10B-GGUF/`（Unsloth `51eab4d59d53f573fb9206cb3ce613f1d0aa392b`）：三片 `Q4_K_M`（`71.28 GiB`）、派生 `Qwen3.5-122B-A10B-Q4_K_M-LES.gguf`（已过 783 项校验）及已校验但尚未加载的 `mmproj-F16.gguf`（`866.6 MiB`）。
  - 忽略证据目录 `build-les-evidence/`：旧基线与超内存 `phase1-evidence/`、`oversize-evidence/`、`qwen122b-d3/`；固定 V 4.7、退出排查与 Tier 0/1 实测 `v0-linux-bc791ce/`、`metal-p0-bc791ce/`、`metal-p1-bc791ce/`、`dspark-position-192654b/`、`exit-271a47b/`、`tier0-20261129/`、`tier1a-20261129/`、`tier1a-boundary-20261129/`、`tier1a-prod-20261130/`、`tier1b-pool-20261129/`、`tier1b-cpu-ids-20261129/`、`tier1b-submit-20261129/`。

---

## 4. 模块拆分与未来 `pr/` 分支提取参考

当前 `experiment/les-ssd-streaming` 已按独立模块顺序收敛提交（后续向上游 `tc-mb/master` 提 PR 时可直接按以下提交边界提取）：

- **M0（DSpark 图文逻辑位置修复）**：`be9799e`（`common/speculative.h`、`tools/server/server-context.cpp`，2 文件 2 行）——零 LES 依赖，独立修复多模态起草 RoPE 位置错位，可随时单独送审。
- **M2（格式 / 打包 / 量化加固）**：`5cab915`（`src/llama-moe-experts.{h,cpp}`、`src/llama-quant.cpp`、`src/llama-model*.{h,cpp}` 校验片段、`tools/moe/{convert_les_gguf.py,test_convert_les_gguf.py}`）——零后端依赖，可作独立前置 PR 或并入 M1。
- **M1（非 UMA LES 运行时闭环）**：`c142a38`（`ggml-backend.{h,cpp}` `copy_callback`、`src/llama-moe-storage.{h,cpp}`、非 UMA `src/llama-moe-slot.{h,cpp}`、`#163/#165/#166/#167` 对齐与 23 项 `tests/test-les.cpp`）——送审前需补 1 项 `#165` 前置 dense 层合成单测。
- **M3（Metal 分配容错与泄漏修复）**：`29423c0`（`ggml/src/ggml-metal/*`、`tests/test-metal-alloc.cpp` 与 `tests/test-backend-ops.cpp` 2 行）——与非 UMA Vulkan 零代码依赖，开 `pr/` 分支时**务必从 M1 剥离**，留待 Apple Silicon（M5）真机窗口独立提交。
- **M4（Vulkan Pinned Host Staging）**：`ac6bf96`（3 文件 `+63/-8`，已剥离对 M5 的 `LLAMA_MOE_VK_SINGLE_SLOT` 依赖，可直接堆叠在 M1 之上送审）。
- **M5（Vulkan 单槽 + 双缓冲 + `FADV_RANDOM`）**：`5ec0cfb`（单槽复用、同层双缓冲、`FADV_RANDOM` 与验证脚本）——待有界 prefill 收敛、接口定型后再独立开 `pr/` 分支或先开讨论。
- **M6 / Tier 1A（DSpark 图文特征注入与合批失败收口）**：`a3eeff2`（`tools/mtmd/mtmd-helper.{h,cpp}`、`common/speculative.cpp`、`tools/server/server-context.cpp`）——零 LES 依赖，默认关闭，独立可审；暂存本分支随多模态收益闭环演进。
- **已归档（不留主线、不送审）**：A1 两层 Vulkan L1 原型已归档至本地 tag `archive/experiment-les-vulkan-l1`（原 `b3a30e9` / `21a8739`）。
