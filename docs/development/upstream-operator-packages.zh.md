# 上游算子回移主控路线图

> **唯一权威源（SSOT）**，更新日期：2026-11-27。
>
> 候选稳定 ID（53 组）索引见 [原始调研底表](upstream-operator-survey.zh.md)（只读）；额外本地疑点见 [扩展调研](upstream-operator-extensions.zh.md)；逐批实测证据与 PR 提交格式规范见 [验收目录](operator-acceptance/README.md)。

**同步范围目录：** [需要同步](#需要同步) · [需要同步，但验收受阻](#需要同步但验收受阻) · [有条件同步](#有条件同步) · [不重复同步](#不重复同步)

## 1. 基线快照与本机验证边界

- **开发入口**：`/home/sakura/workspace/llm/omni/llama.cpp-omni-operators`，本地分支 `fix/operator-sync`（当前本地 HEAD `97057a3`，领先 `origin/fix/operator-sync@68d5d4e` 4 笔本地提交；原工作区冗余的 `conv-transpose-1d.cu` 与 `test-backend-ops.cpp` 反卷积未提交改动已回退，因为完整实现与测试已独立提交在 `pr/ggml-audio-bf16-ops@a579f7d`）。当前算子回移**阶段性暂缓**，主线优先推进 LES Vulkan 增强。
- **PR #156 已合并**：2026-11-22 [squash 合入](https://github.com/tc-mb/llama.cpp-omni/pull/156) `tc-mb/llama.cpp-omni:master`，合并提交 `6401b648e9dc7b66f721d055905ccb8efb53a8fc` 与原 PR head `7ba775565bf33578e4720c67175541d75f4e6fdc` 的整棵树一致（`641a3034a8b2e3bc5c5d6ca46aae6be47963594c`）。Linux x86_64/CUDA/Vulkan 与 Apple M5 Metal 的历史验收对应原 PR 树，不代替后续批次复验。
- **独立 PR 候选（现存 worktree）**：`/home/sakura/workspace/llm/omni/llama.cpp-omni-pr-audio-bf16`，分支 `pr/ggml-audio-bf16-ops@e60a703`（基于 `tc-mb/master@eefebf4`，已同步至个人 fork `origin/pr/ggml-audio-bf16-ops`），包含 3 笔干净提交：`a579f7d`（P4 音频 GPU `POOL_1D` / `PAD_REFLECT_1D` / CUDA `CONV_TRANSPOSE_1D` 含 Token2wav ISTFT 用例）、`d793ffb`（CPU/CUDA BF16 `RMS_NORM` / `SiLU` 与 CPU F16 `SET_ROWS`）、`e60a703`（Vulkan `im2col` BDA 对齐修复）。
- **已退役 worktree（磁盘已移除）**：原 `llama.cpp-omni-pr-operators/`（PR #156 快照）、`llama.cpp-omni-p4/`（旧基点 P4 候选）与 `llama.cpp-omni-p5/`（旧预演树）已清理出工作目录；相关历史记录与验收依据继续保留在 `operator-acceptance/` 文档中。
- **omni 基线**：原开发基点为 `350a835d5f8215145aa210a7df0f67e8877b5d6e`。2026-11-25 独立 PR 分支已基于 `tc-mb/llama.cpp-omni:master@eefebf4`（含 #156–#163）；后续整理新 PR 时重新核对实际目标 SHA，不用开发树或 fork 的 `master` 代替。
- **固定只读回移来源**：`ggml-org/llama.cpp@61dbf49228c8a96b72e40c89d93cb7c003411f8c`（本地 `/home/sakura/codespace/llama.cpp`，不 fetch）。
- **进度概览（53 组）**：**19 组随 PR #156 合入（含部分平台/子项切片）+ 5 组已在 dev 验收、待独立 PR（`C01/C02/C04/C06-CUDA/C09`）= 24 组已覆盖**。缺目标平台的 A/B 子项仍按第 4 节暂缓。剩余 29 组绝大多数为硬件/模型暂缓项或可选性能项。

| 维度 | 本机实测配置 | 可直接验证范围 | 不可代验（必须暂缓） |
|---|---|---|---|
| **CPU** | AMD Ryzen 9 9900X（x86_64，SSE4.2/AVX2/F16C/AVX-512F/DQ/BW/VL/BF16/VNNI） | 通用 CPU、x86 AVX2/AVX-512、ASan/UBSan | 无 `avx512_fp16`、无 Intel AMX、无 ARM NEON/SVE、无 RVV |
| **独立 GPU** | NVIDIA RTX 5060（8 GiB，sm_120a，Driver 615.78.08，CUDA 12.9.86，Sanitizer 2026.3） | CUDA (`GGML_CUDA_FA=ON`) + memcheck/racecheck/synccheck；Vulkan（CM2/CM1/generic + validation） | 无 ROCm/HIP 独显、无 Metal/MoltenVK、无 Intel GPU、无 OpenCL/WebGPU/Hexagon |
| **核显** | AMD Radeon 610M（2 CU，Nix 同 pin Mesa 26.2.3 RADV） | Vulkan RADV generic 交叉验证 | 不代表 AMD 独显性能或 ROCm/HIP |
| **本地模型** | `MiniCPM-V-4.7-35B-A3B`（MoE Q4_K_M/mix_q3gud + mmproj）、`MiniCPM5-2B`（Q8_0）、`MiniCPM-OCR-1.0`（Q8_0 + mmproj） | Dense LLM、MoE、视觉 ViT | 无 DeepSeek-V3.2/V4、Qwen 3.8 Flash Next、Mamba/GDN/RWKV6、3D 卷积、Q2_0/FP8 权重 |

### 本地交付原则

1. **范围与交付分开**：所有后端都进入范围盘点；CPU x86 / NVIDIA CUDA / Vulkan（含 RADV）具备本地验收条件。ROCm、Metal、无本机硬件与需特殊模型的项目记录缺少的验收条件（见第 4 节），不是据此判定无需同步。
2. **粗粒度整批闭环**：以依赖闭合的**功能批次**为单位实现、验证与回退——同一批共享构建与验证脚本（**可整批验证**），组内按依赖顺序保留少量逻辑提交，出错可逆序整体撤回（**出错整批回退**），不再按单个算子反复开验收轮（**减少过细粒度**）。
3. **先修完，再考虑 PR**：当前只在 `fix/operator-sync` 本地集成、验收和提交，不预定 PR 边界，不改 PR worktree、远端或 `master`。在功能批验收后，经明确批准提交；无关的未提交修改不进该批。
4. **未来整合由用户决定**：第 3 节的 P 编号与 PR 提案仅作历史参考。用户决定发布后，再从实际目标基线提取所选改动并按[验收规范](operator-acceptance/README.md#pr-功能批准入与拆分规范)独立复验。

---

## 2. PR #156 合并前的提交索引（`350a835..7ba7755`，10 笔）

| PR 提交 | 涵盖候选 | 内容摘要 |
|---|---|---|
| `241b85e` | A02, A04, B01 | CPU 量化 `CONCAT` + CUDA/Metal 类型检查、CUDA `CPY` 目标步长检查、CPU/CUDA `CLAMP` view |
| `44517a2` | A05, A09, A11 | CUDA MoE selection NaN、IQ4_NL 短行边界、`ARGSORT` CUB 键值缓冲分离与 `test-cuda-convert` |
| `1d4edfb` | B05, B06 | Vulkan matmul 真实 stride/精确 descriptor 范围、FA rowmax/scratch/MMQ shared 边界与 CUDA `MUL_MAT_ID` RHS 检查 |
| `205db3b` | A08 | Vulkan NVFP4 UE4M3 scale LUT 全编码覆盖 |
| `641cb21` | B04（部分） | CPU FA F16 V F32 累加、softcap padding 顺序及 CUDA/Metal 头维检查 |
| `ecfe93f` | A10 | CPU `RMS_NORM_BACK` / `SOFT_MAX_BACK` 输入输出缓冲复用保护与防溢出乘法顺序 |
| `ed062e4` | B02（CPU） | CPU `CONV_TRANSPOSE_2D` 多 batch、`nb13`、匹配工作缓冲区与 CUDA/Metal 支持性检查 |
| `4a8089c` | P1：B04 收口、B13 x86 切片 | CPU tiled FA 奇数向量尾列、F32 quick GELU/GEGLU |
| `b37d503` | P2：B03、B11、B12/M1-A、Metal `GROUP_NORM` | 视图与布局步长、Metal `GROUP_NORM` `ne03` 批次分发、CUDA/Vulkan/Metal/WebGPU 支持性检查与大分发网格拆分 |
| `7ba7755` | P3：B08、B07、B10/M1-B | CUDA Q8_1 求和补偿修正、MMF/MMID、FA 与归约同步 |

---

## 3. 既有交付与候选记录（P1–P9，非本轮分组或执行顺序）

P1–P3 已随 #156 合并。保留 P4/P5 的候选、预演及验收依据，不因重新盘点而丢弃；两者互不依赖，P5 所需的 P2/B12 已合入。P6–P9 是此前的提案。下表的编号、PR 划分和当时的准入建议不预定新一轮排期；当前阶段只看第 6 节。

| 批次 | 目标 PR | 涵盖候选与 dev 来源 | 整批验证门槛 | 整批回退边界 | 当前状态 |
|---|---|---|---|---|---|
| **P1** | **PR #156**（增量批 1） | **CPU 正确性收口**：`B04`收口（`959a23d`）+ `B13` x86 quick GELU（`d9ab965`） | 新建 CPU AVX2/AVX-512 ASan/UBSan：`FLASH_ATTN_EXT` + `test-gelu-quick` | 原 PR 栈零 GPU 依赖；上游按 #156 squash 提交交付 | PR 独立复验通过，已随 #156 合并 |
| **P2** | **PR #156**（增量批 2） | **跨后端视图/步长与大 Dispatch**：`B03`（`bdbb3fb`）+ `B11`（`e094a79`,`c64b5c6`）+ `B12/M1-A`（`4072918`,`23b967c`）+ Metal `GROUP_NORM`（`80d2c0c2c`） | 1 次四后端组合复验：CPU ASan + CUDA + Vulkan validation + Apple M5 Metal validation（`NORM/L2_NORM/GROUP_NORM/RMS_NORM/PAD/SUM/unary/GLU` 含交叠用例） | 依赖 P1（`ops.cpp` 相邻）；是 P3 `norm.cu` 和后续 P5 的前置 | PR 独立复验通过，已随 #156 合并 |
| **P3** | **PR #156**（增量批 3，**封板**） | **CUDA 量化与同步正确性**：`B08`（`81502de`）+ `B07`（`51f51e2`）+ `B10/M1-B`（`bba8cdf`） | 1 次 CUDA (`GGML_CUDA_FA=ON`)：`test-cuda-quantize` + FA/MMF/MMID/GROUP_NORM/SOFT_MAX + 全量 `compute-sanitizer` (memcheck/racecheck/synccheck) | 原 PR 栈顶；上游按 #156 squash 提交交付 | PR 独立复验通过，已随 #156 合并 |
| **P4** | **独立 PR #2**（音频通路） | **音频 GPU 通路与 Fallback**：M2（`b6f505e`：`C01` CUDA/Vk `POOL_1D`、`C02` Vk `PAD_REFLECT_1D`）+ `C06` CUDA `conv_transpose_1d` fallback（`72874f559`） | CPU ASan + CUDA memcheck + Vulkan validation：`POOL_1D`/`PAD_REFLECT_1D`/`CONV_TRANSPOSE_1D`；直接 kernel 探针覆盖 `p0`/`d0`/multi-plane，实际 launch 核对 omni GEMM 快路 | 独立 PR，出错整支撤回，不影响 P5 | `3391267` 在[原基点复验通过](operator-acceptance/2026-11-20-p4-audio-gpu.md#独立-pr-候选复验通过)；未发布，待目标 `master` 复验 |
| **P5** | **独立 PR #3**（类型与量化） | **类型与 Vulkan 量化通路**：M3（`ccfc624`：`C04` CPU/CUDA BF16 RMS 前向 + CPU F16 `SET_ROWS`；`C09` Vk IQ3_S/IQ4_XS + TQ1_0/TQ2_0） | CPU ASan + CUDA memcheck/racecheck + Vulkan 四管线模式（CM2/CM1/int-dot/fp）及实际 `ggml_vk_dispatch_pipeline` 证据 | 独立 PR（组内 C04/C09 代码正交，评审需要时可一刀拆分） | [本地预演完成](operator-acceptance/2026-11-20-m3-types-quantization.md#本地预演结果)，前置已合入；尚无目标 `master` 的基线对照和候选验收 |
| **P6** | **独立 PR #4**（*可选性能*） | **低风险确定性与 Vulkan 布局/FA KV**：`D06-CUDA`（`57d04820d`）+ `D10-Vk`（`98d1e92c2`/`ae4893a09`/`70c5f2632`）+ `D07-Vk 可验子集`（`6e093b80e`/`dc72703fc`/`3b83d12b0`/`d2b3eb9b6`） | CUDA + Vulkan (RTX 5060/RADV) 数值与 validation + `MiniCPM5-2B`/`MiniCPM-V-4.7` 固定输入 ≥5 次延迟对照 | 独立 PR，无净收益直接放弃 | 待准入评估 |
| **P7** | **独立 PR #5**（*可选性能*） | **Vulkan MoE 紧凑 Prepass**：`D02-Vk`（`90c26fcd4` + `966baae76`） | Vulkan `MUL_MAT_ID`（重复 ID/批宽边界/validation）+ `MiniCPM-V-4.7-35B-A3B` Vulkan MoE 端到端实测 | host/shader 私有布局捆绑，必须整批回退 | 待准入评估 |
| **P8** | **独立 PR #6**（*可选高门槛*） | **CUDA MoE 融合与 MMQ 重构**：`D05-CUDA`（`41ef91f7c`/`3466812d1`）→ `D03`（`69ee2ecc0`/`c49edf096`/`f5222f25c` + 必带 3 fixups `fc9ce6b9d`/`8a1a9b512`/`5d4c8eeb2`）→ `D04-CUDA`（`0fb8f1577`） | 先做 `MiniCPM-V-4.7` profile 确认热点；全量 `compute-sanitizer` + 固定预算端到端实测 | 改动大、高风险；增益不足直接搁置 | 待准入评估 |
| **P9** | **独立 PR #7**（*可选高门槛*） | **CPU x86 Tiled K/IQ-Quant**：`D01`（`d834d44e6` + `3dbcb7fca`，~3050 行） | **前置**：先核清 `X01`（`tiled.cpp` switch 控制流）与 `X06`（~512 KiB/线程 scratch）；实测 `MiniCPM-V-4.7` CPU prefill（每专家 ≥8 tokens）净收益 | 独立 PR，不引入零影响 | 待准入评估 |

---

## 4. 暂缓任务登记表（Deferred Registry）

下列候选与子项因缺目标硬件、需要特殊模型或涉及跨后端公共合同大改，**明确移出日常队列**，直至解除条件满足：

| 暂缓类别 | 候选 ID / 子项 | 暂缓原因 | 解除条件 |
|---|---|---|---|
| **Metal / macOS 平台** | `A03`, `A06`, `A07`, `A12`, `B02-Metal`, `B03-Metal`, `B09`, `C03`, `C04-Metal`, `C05-Metal`, `C06-Metal`, `C09-Metal`, `D02/D04/D05/D06/D07/D10` Metal 子项 | 阶段策略暂缓 Metal；需 Apple Silicon 真机 + Metal Shader Validation（`A12` 还需大内存），不能以 Linux 代验（`C03` 在 VoxCPM2 已有 workaround） | 安排独立 `sakura-mac` M5 验收窗口（不与 LES 任务抢占） |
| **ROCm / HIP 平台** | `B07-HIP`（`b68449857` wave64、`9145ddb95` gfx11/12 BF16 WMMA）、`B11-HIP`、`B12-HIP/MUSA` | 本机无 ROCm/HIP 独立 GPU（仅 2CU 核显），不能用 NVIDIA CUDA 代验；共享 `ggml-cuda` 代码已保留条件分支与旧契约 | 具备 ROCm gfx11/12 独立 GPU 及工具链环境 |
| **无本机硬件的 ISA / 其他 GPU** | `A01`, `B13-SVE/NEON`, `B13-AVX512FP16`（`284153e06`）, `D08`（ARM SVE/KleidiAI/AMX）, `C02-WebGPU`, `C08`（OpenCL/WebGPU）, `D07-Intel/AMD/OCL`（`a963f6595`/`733f57a99`/`e1f7593c3`）, `D09`（OpenCL/Hexagon） | Ryzen 9 9900X **无 `avx512_fp16` / AMX / ARM ISA**；本机无 Intel GPU / OpenCL / WebGPU / Adreno / Hexagon 验收环境；`D08` 静态 repack 亦与 LES 动态填槽冲突（`X05`） | 具备对应目标真机并明确平台交付需求 |
| **不适用项（永久跳过）** | `B13-F16C`（`685f70894`） | 上游仅用于回退中间提交 `#30270` 造成的退化，omni 从未引入 `#30270`，无此缺陷 | 无需回移 |
| **无模型可达 / 需特殊模型 / 非推理** | `C05-CUDA/Vk`（`CONV_3D`）、`C07`（Vk GDN/GLA 4150 行）、`C10`（Vk 训练/反向）、`D06-Vk`（`daef7b687` `k>=1024`）、`E04`（SSM/GDN）、`E05`（稀疏 FA/row-list）、`E06`（`COL2IM_1D`/`SWIGLU_CLAMP`）、`E07`（DSV4 Lightning Indexer/HC/TOP_K_MASK）、`E08`（Q2_0/OCP FP8） | `CONV_3D` 全仓零调用点；本地无 DeepSeek-V3.2/V4、Qwen 3.8 Flash Next、Mamba/GDN/RWKV6 或 Q2_0/FP8 权重模型（omni 音频已有自有 CUDA `conv-transpose-1d-gemm`）；`C10` 属训练非当前推理主线 | 对应模型正式接入 omni 或明确开启训练需求时作为独立 RFC 评估 |
| **公共合同未闭合 / LES 耦合** | `B12-SCALE`（`de5122d87`）、`B10-PDL`（`9e58d4d69`）、`D05-Vk`（`50182a53f`+`57291f264` `add_alloc_dep`）、`E01`（precision API）、`E02`（`MUL_MAT_ID(-1)`）、`E03`（RoPE offset/YaRN truncate） | `SCALE` 放宽后 SYCL/WebGPU 越界未闭合；PDL 大范围开关缺跨 kernel 同步验证手段；`D05-Vk`/`E01`/`E03` 改变核心构图或全后端 API；`E02` 跨 45 文件且与冻结的 **LES T5.1** 强耦合 | 算子与 CI 收尾后，针对全后端合同或 LES T5.1 协同开立独立 RFC |

---

## 5. 可复用本地验证环境速查

统一使用各 worktree 锁定的 `flake.nix` / `flake.lock`（不改 `flake.lock` 与主机环境），使用 `bash -c` 保留 devShell 编译器；每次新建独立构建目录（不复用迁移前旧路径 cache），配置加 `-DGGML_CCACHE=OFF` 避开主机 `sccache` 冲突：

- **CUDA（含 FA 与 Sanitizer）**：`nix develop --no-update-lock-file .#cuda --command bash -c '...'`，配置 `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real -DGGML_CUDA_FA=ON`，运行前设 `LD_LIBRARY_PATH=/run/opengl-driver/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}`；动态检测用 `compute-sanitizer --tool memcheck|racecheck|synccheck --error-exitcode 99`。
- **CPU ASan/UBSan**：复用 `.#cuda` devShell，`-DGGML_CUDA=OFF -DLLAMA_SANITIZE_ADDRESS=ON -DGGML_SANITIZE_ADDRESS=ON`（可配 UBSan）。
- **Vulkan（NVIDIA / RADV + Validation）**：`nix develop --no-update-lock-file .#vulkan --command bash -c '...'`，配置 `-DGGML_VULKAN=ON -DGGML_VULKAN_DEBUG=ON -DGGML_VULKAN_VALIDATE=ON`；强制关闭 CM2 时必须同时设 `GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR=1`；RADV 交叉验证须用项目同 nixpkgs pin 的进程级 Mesa `VK_DRIVER_FILES`，避免主机 Mesa glibc 冲突。

---

## 6. Next Action（全局唯一执行指针）

> **当前阶段状态（2026-11-27）：算子回移阶段性暂缓，主线优先推进 LES Vulkan 增强。**  
> 当前活跃执行指针见主仓 [`vulkan-les-direction.zh.md`](../../../llama.cpp-omni/docs/les/vulkan-les-direction.zh.md#3-近期三大验证门控已定序门控-c--门控-b--门控-a)（已定序：**门控 C → 门控 B → 门控 A**）。本工作区已清理与 `pr/ggml-audio-bf16-ops` 重复的未提交代码修改，保持文档与本地提交整洁待恢复。

**范围盘点继续保留。** 对每项上游最终行为，核对目标树是否已经具备，并区分「需要同步」「有条件同步」「已有/等价」「不适用」「待判」。只有目标已有、上游最终已撤回，或能说明为什么不属于算子及其必要配套，才从待同步范围移除。不按改动大小、设备是否在手或旧 P 编号筛选。缺硬件只阻塞验收；前置缺失要连同前置一起判断；尚未确认的性能收益不是正确性缺项。

**`fix/operator-sync` 本地已提交进展（相对 `origin/fix/operator-sync@68d5d4e` 领先 4 笔）：**

- `68d5d4e`（已推送）：[Vulkan 后端正确性](#下一批vulkan-后端正确性已合入-68d5d4e)（[组合树验收](operator-acceptance/2026-11-24-vulkan-backend-correctness.md)）。
- `8616a59`（本地）：`ggml: fix permute truncation, batched conv_1d layout, and test filter exit`。
- `af892cd`（本地）：`ggml-vulkan: fix scalar FA, buffer fills, concat, alias deps, argsort, top_k, and row bounds`。
- `d44b8f4`（本地）：`ggml-cuda: fix fastdiv UB, strided ROLL, quantized CONCAT, SSM_SCAN races, CPY, FA MMA 512, and snake fusion`。
- `97057a3`（本地）：`ggml-metal: fix private memset range, CPY dim0, TRI NaN mask, SOLVE_TRI OOB, tensor K-tail, and split GLU`（仅在 Linux 核对构建与通用回归 fixture；**待 Apple M5 真机 Metal 验证**）。

**恢复算子回移时的待办入口（暂不展开）：**
1. 为上述 4 笔本地提交补齐/整理批次验收记录（或决定发布 PR 时从实际目标 `master` 提取并独立复验），以及在 macOS 窗口复验 `97057a3`（Metal）；
2. 推进 `C09`（Vulkan IQ/TQ 量化路径 + 在实际目标基线对照 CUDA `IQ4_XS MUL_MAT_ID`，不混入[尾行实验补丁](operator-acceptance/2026-11-20-m3-types-quantization.md#本地预演结果)）；
3. 决定独立候选 `pr/ggml-audio-bf16-ops@e60a703`（`llama.cpp-omni-pr-audio-bf16/`）的 PR 发布与目标基线复验（P4 fallback、GEMM 快路与 [Token2wav Vulkan 默认路径](https://github.com/tc-mb/llama.cpp-omni/pull/162) 分别验收）；
4. 按需继续清点 [upstream-operator-scope.tsv](upstream-operator-scope.tsv) 中的剩余待判行。

### 下一批：Vulkan 后端正确性（已合入 `68d5d4e`）

**基点和文件边界。** 在 `llama.cpp-omni-operators/` 的 `fix/operator-sync`（本次计划时 `88fae57`）记录实际 HEAD、暂存区和相关文件的差异。保留已验证的 [`diag.comp` / `tri.comp`](operator-acceptance/2026-11-24-vulkan-diag-tri-fp16.md) 两行；新生产改动限 `ggml/src/ggml-vulkan/ggml-vulkan.cpp`。现有 `tests/test-backend-ops.cpp` 已有需要的 FA 用例，也含无关的反卷积改动：直接复用用例，不修改或暂存该文件。buffer 专项探针和验证日志放新 `build-vk-correctness-*/evidence/`；实际验收后写一份批次记录并引用已有 shader 证据。

| 实施顺序 | 改动边界 | 退出条件 |
|---|---|---|
| **1. 先取基线** | 用同一锁定 `.#vulkan`、同一 NVIDIA ICD、同一输入对照。基线可以保留当前 `DIAG`/`TRI` 两行，因为它们不影响 FA 或 buffer；两行自己的旧行为已单独对照。先运行下面的 FA 过滤用例和 buffer 读回探针，每个可能触发验证错误/中止的基线用例独立执行。 | 保存命中、预算、错误、哨兵差异和退出状态。不能把过滤零命中或 CPU 回退当作成功；设备未复现就记录限制，不写成基线实测失败。 |
| **2. 修正同步 buffer 去向和字节语义**（[#32725](https://github.com/ggml-org/llama.cpp/commit/b052049276778d47eb216739c9e1537d764c5585)、[#32727](https://github.com/ggml-org/llama.cpp/commit/9c10c94e16ebc4f3ed7c06264a93bf7e019c3f26) 的 Vulkan 切片） | `ggml_vk_buffer_memset` 用现有同步 `ggml_vk_buffer_write` 写入首尾不足 4 字节的部分，仅对非空、4 字节对齐的中段发 `fillBuffer`；`ggml_backend_vk_buffer_clear` 把 `uint8_t` 广播成 32 位图案。沿用 UMA 映射分支和现有同步行为；不改 `ggml_vk_buffer_memset_async`、共享后端 API、WebGPU 或 #32574 的 KV/fallback。 | 使用 `ggml_backend_tensor_memset` / `ggml_backend_buffer_clear` 原接口，强制非 UMA；逐字节读回，对齐快速路不退化，且无任何范围外写入或 Vulkan validation error。 |
| **3. 修正标量 FA 选参**（[#32244](https://github.com/ggml-org/llama.cpp/commit/301db633702f1d2c107d4feaa4268f07c0b508c5)） | 在 `get_fa_tuning_params_scalar` 避免把单行 tile 减为零，缩减后仍超预算则关闭 staging；在 `ggml_vk_flash_attn_scalar_shmem_support` 按 shader 的 `vec4` 数组计入 occupancy limiter（至少一个元素）。记录预算检查用到的 occupancy 值及实际 specialization 参数；不修改 CM1/CM2、AMD occupancy 策略或公开支持范围。 | 超预算用例实际命中 scalar，最终 `block_rows >= 1`、切换到不 staging 的配置且预算不过设备上限；预算内对照仍可 staging；CPU 对照数值、默认 Vulkan 路径均无回归。 |
| **4. 验收组合树** | 同一候选构建重跑 FA、buffer 和 `DIAG`/`TRI`；需要观察选参时只在本地临时输出 `vk_fa_tuning_params`，回退注入后重跑相关用例。 | 日志证明实际执行、结果正确且无新增 validation error。检查生产 diff 仅上述三个文件，保留完整来源和回退边界；整批完成后再准备本地提交，不带其他实验、不做 PR。 |

**FA 可复用用例。** 按第 5 节用 Vulkan devShell 新建基线和候选构建目录，Release 配置 `GGML_VULKAN=ON`、`GGML_VULKAN_DEBUG=ON`、`GGML_VULKAN_VALIDATE=ON`、`GGML_CCACHE=OFF`，构建 `test-backend-ops`。沿用 [FP16 写零验收](operator-acceptance/2026-11-24-vulkan-diag-tri-fp16.md) 的 NVIDIA ICD 与验证层，确认 Vulkan0 是 RTX 5060。令 `bin` 指向该构建的 `bin/`：

```bash
fa='^hsk=(192|128),hsv=128,nh=4,nr23=\[1,1\],kv=(113|1024),nb=1,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\]$'
GGML_VK_DISABLE_F16=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 \
  GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR=1 \
  "$bin/test-backend-ops" test -b Vulkan0 -o FLASH_ATTN_EXT -p "$fa"
env -u GGML_VK_DISABLE_F16 -u GGML_VK_DISABLE_COOPMAT -u GGML_VK_DISABLE_COOPMAT2 \
  -u GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR \
  "$bin/test-backend-ops" test -b Vulkan0 -o FLASH_ATTN_EXT -p "$fa"
"$bin/test-backend-ops" test -b Vulkan0 -o DIAG,TRI
```

已用现有 `test-backend-ops support -b CPU` 确认这个过滤器匹配 4 例，未执行算子：`192/128` 为预算边界，`128/128` 为同路径对照，KV `113/1024` 分别走有尾块和整块。Vulkan 两种模式均需确认四例实际执行及各自 pipeline，不能只看退出码；组合树还要重跑已保留的 `diag-tri-readback` 探针（重新链接到候选库），F16 `TRI` 仍只算 backend-only。

**buffer 探针矩阵。** 逐例用 `0x11` 初始化，再以 `0x5a` 填 `offset/size` 为 `1/1`、`2/2`、`9/13` 和 `4/8`；分别覆盖无中段、含首尾与对齐中段、全对齐。另测带 `view_offs` 的 F16 view、零长度不改数据、`clear(0x5a)` 与 `clear(0)`；每例读回整段，比较 CPU 字节预期（含范围外哨兵）。RTX 5060 必须记录 `uma: 0`，验证头尾和中段的实际路径。若当前 Vulkan 设备 buffer 是 host-visible，还须从日志区分映射写与 staging copy，不能把只命中前者当作后者也通过；RADV UMA 可以交叉对照，不能替代 NVIDIA 非 UMA。

**阻断与本地交付。** 实际 scalar 仍超限、buffer 哨兵受损或新增验证错误均阻断该批。最终组合树的必验用例均通过，详情见[验收记录](operator-acceptance/2026-11-24-vulkan-backend-correctness.md)。建议一个本地功能批提交，写明四笔完整上游 SHA、验收记录和 AI 披露，签署 DCO；按项目规则在取得具体提交批准后执行。

## 7. 固定参考点之后的增量候选（2026-11-24）

对照 `ggml-org/llama.cpp` 的 [`61dbf492…87f816e8`](https://github.com/ggml-org/llama.cpp/compare/61dbf49228c8a96b72e40c89d93cb7c003411f8c...87f816e87f35f91c8a6f7e561b1f1a7899bee254)（292 笔；其中 120 笔触及 `ggml/`、`tests/test-backend-ops.cpp` 或 `tests/test-backend-tensor.cpp`），适用性核对基于 `tc-mb/llama.cpp-omni@dc4a6c382357b4b90a3a0f15c3c962b4b5ffe929`。原来 53 组的稳定 ID、P4/P5 的来源与基点均不变。这次只做源码、依赖和补丁检查，**没有移植、构建、设备验收或性能结果**。每个主题从实际目标 SHA 提取，只带必要源码和维护测试，分别记录基线、候选、命中路径及回退。

### 已有目标树差异证据的修复（无序）

| 候选 / 来源（`ggml-org/llama.cpp`） | 为何适合 / 移植边界 | 将来如何验收 |
|---|---|---|
| **Vulkan 标量 FA 共享内存** [#32244](https://github.com/ggml-org/llama.cpp/commit/301db633702f1d2c107d4feaa4268f07c0b508c5) | omni 的 `ggml-vulkan.cpp` 已有相同的 staging 与预算函数，仍会在减半后保留超预算 staging，且预算漏算 shader 的 `occupancy_limiter`。只适配标量 FA 调优及预算，不引入 CM1/CM2 性能重排。原 hunk 上下文需调整。 | RTX 5060 开 validation，设 `GGML_VK_DISABLE_F16=1` 并关闭 CM1、CM2 及 CM2 decode vector；用 [#32216](https://github.com/ggml-org/llama.cpp/issues/32216) 的 `hsk=192,hsv=128,nb=1`（KV 113/1024）做对照，核对实际 scalar dispatch、预算、输出及默认路径回归。若旧树未复现，记录设备上限和路径，不称已复现。 |
| **Vulkan FP16 `DIAG`/`TRI` 写零** [#32379](https://github.com/ggml-org/llama.cpp/commit/ecafc67145201e59336bf389d0ab1a91b89a8fac) | 两个 shader 仍从整数常量构造 `float16_t`，而 storage-only FP16 应走浮点构造。只回移两个零值表达式，不带入更大的 BF16 改造；原 hunk 上下文需调整。 | 用现有生成器的编译选项生成 F16/F32 SPIR-V，核对零存储不引入 FP16 算术能力；在 Vulkan 实际执行 `DIAG`/`TRI`，逐元素核对填零与保留区域。区分当前编译器对照与上游报告中的旧 `glslc`。 |
| **独立后端修复：Vulkan buffer 填充** [#32725](https://github.com/ggml-org/llama.cpp/commit/b052049276778d47eb216739c9e1537d764c5585) + [#32727](https://github.com/ggml-org/llama.cpp/commit/9c10c94e16ebc4f3ed7c06264a93bf7e019c3f26) | 目标树 `memset_tensor` 已有 Vulkan 回调，但同步非 UMA 路径把未对齐范围直接交给 `fillBuffer`；全 buffer `clear` 则直接传单字节值而非广播到 32 位。只适配 `ggml-vulkan.cpp` 中的同步路径与 clear，不带上游文件拆分、WebGPU 改动或 [#32574](https://github.com/ggml-org/llama.cpp/commit/f4f6f2e7db76e98c95cc9b7fc608ea669c806044) 的通用 fallback/KV 改造。 | 独显 Vulkan validation 下验证 1/2 字节偏移、跨对齐边界、非零 `0x5a`、零清除及范围外哨兵；RADV UMA 作交叉对照，不替代非 UMA。omni 无上游 `test-backend-tensor` 目标，先用最小 buffer 探针对照，不引入整套测试框架。 |
| **CUDA `fastdiv` 参数和 MMQ 大输出偏移（不同缺项）** [#32698](https://github.com/ggml-org/llama.cpp/commit/b019be0c86e8adaf8b46627c091c24c1597b95f9) / [#32374](https://github.com/ggml-org/llama.cpp/commit/d4f5c26049774bb786276eb517f1e6b070d28ff4) | 前者的 CUDA 生产补丁可原样应用，防止构造非法 32 位移位参数，不是新增大尺寸支持。后者在 omni 的旧 `mmq.cuh` 也有相应的三个 32 位基址计算及 stream-k fixup；按本树移植，不带新 MMQ 布局。两者互不依赖。 | `fastdiv` 核对正常除法/取模和 `L=31/32` 的合法/拒绝边界。MMQ 校核乘法在求值前拓宽、有/无 stream-k 均回归；先做 `INT32_MAX` 附近的偏移算术检查。上游完整用例仅输出就约 8.9 GB，超过 RTX 5060 的 8 GiB，须更大显存实测才能标记完整验收。 |
| **Metal private buffer（待 macOS 验收）** [#32602](https://github.com/ggml-org/llama.cpp/commit/f8caa5ea30b5775512906ae3b7ee53b21a7a6e1d) | 目标树仍将 `offset + size` 作为 `NSMakeRange` 的长度，生产补丁可原样应用；不涉及 LES 的 shared/alloc-only 扩展或 Metal 重构。 | Apple M5 上让非零 offset 实际走 private blit，读回非零填充值及前后哨兵，并确认 shared 路径不变；Linux 不代验。 |

**验收工具另行处理**：[上游 #30279](https://github.com/ggml-org/llama.cpp/commit/5a4afd80779ba51166b59986e61a0bfbb9e1a4c6) 的「过滤器零命中返回失败」值得独立适配。目标树把跳过的 backend 计入 `n_ok`，因此仅靠退出码会把无效 `-b` 当成成功；只提取零命中语义，不带 Metal FA 专用测试。验证不存在的设备、未知算子、仅 unsupported、正常命中四种结果；在工具修好前，每批继续同时检查实际执行数和 dispatch。

### 性能与能力补齐：先验证收益或调用需求

- **需要性能对照**：CPU 大 `GET_ROWS` [#32514](https://github.com/ggml-org/llama.cpp/commit/ff6b8d176186ce1472a71800fcf3e6b221fcbb7b) 只在 `262144` 元素起使用多线程。omni 原调度与 `SET_ROWS` 共用单线程分支，必须只拆 `GET_ROWS`，沿用已有 F16/Q8_0 测试，不引入上游 FP8 fixture；比较阈值上下和 GPU offload 的单 token 开销。CUDA cooperative `SOFT_MAX` 寄存器优化 [#28982](https://github.com/ggml-org/llama.cpp/commit/e9641756539dffad314368098c78ee9c70d80b4e) 的生产补丁可应用，真实模型命中多块 cooperative 路径才做；复验 #156 的同步、长宽行数值和寄存器回退。两项均使用固定模型输入、至少 5 次对照；无净收益不回移。
- **按热点选择 Vulkan/CUDA 路径**：P7 的收益条件是真实 Vulkan MoE prefill 命中 `MUL_MAT_ID`；窄 `N<=32` 的 CM1/CM2 [#31990](https://github.com/ggml-org/llama.cpp/commit/d20426bbbe32dde9c352e954d305105b0e3dd1f8) 可作为实测之后的独立候选，不绑定大改动的 stream-k [#28528](https://github.com/ggml-org/llama.cpp/commit/573aa89de6b6912b7433c4da20a013f743dd1009)。音频 P4 已有真实调用，但 [#31855](https://github.com/ggml-org/llama.cpp/commit/ebc9fb933e774bb4ac0ba497a67948e16b7e5656) 的 CUDA 全行池化优化不命中 `audition.cpp` 的 `k=5`，不追加到 P4。
- **BF16 能力的前置与需求**：CPU/CUDA `ROPE` + BF16 源 `SET_ROWS` [#32387](https://github.com/ggml-org/llama.cpp/commit/7fce5439fe451cd48340b112ec37d2befe02c776) 改变 core 接受范围、CPU scratch、CUDA 融合与其他后端拒绝条件。仅在现有图确认产出 BF16 源或需要 BF16 KV 写入时独立评估，不能把「缓存是 BF16」当作 BF16 输入已命中。Vulkan 多算子 BF16 [#32202](https://github.com/ggml-org/llama.cpp/commit/43bd7a2a42210726fa77ae1c97a33c9151d7fbb3) 也是单独一批，不为它扩大 P5 或引入 FP8。

### 不当作可独立同步的修复

- **依赖缺失**：Vulkan radix `TOP_K` tie [#31931](https://github.com/ggml-org/llama.cpp/commit/adf554d2392ab490a0552abbbbe88a1d317c1a2e) 依赖目标尚无的 `daef7b687`（`k>=1024`），不是现有 Vulkan Top-K 的独立修补。CUDA MMQ launch shared-memory [#32392](https://github.com/ggml-org/llama.cpp/commit/a49db739fba21964e5a05c4d8c35e352b293242e) 属 P8 待选新布局的配套；few-row MMQ [#32065](https://github.com/ggml-org/llama.cpp/commit/8777c0c833effb3dec51f8db4f49f5c8b234c644) 若以后准入，必须连同零块修正 [#32566](https://github.com/ggml-org/llama.cpp/commit/46f4da217419ecac95708600e0f6ebc4bdb91cfd) 一起验收。
- **不是 P5 尾行偏差的现成修复**：[#31345](https://github.com/ggml-org/llama.cpp/commit/9fbe30c2a0c207f9de7f38b23c43bc044b7a9981) 修的是新 precision API 下逐 expert fallback；[#32505](https://github.com/ggml-org/llama.cpp/commit/b94959a64d011915d77a5381c7d4846dcda99530) 是多条路径的重复 expert ID 合同。对照的上游 tip 和 omni 仍用 token 输出列步长限制单 token MMVQ 写回；在所查区间未找到该尾行边界的直接上游修复。保留 [P5 基线对照](operator-acceptance/2026-11-20-m3-types-quantization.md#本地预演结果)，若复现则作为独立正确性任务核对幅宽、融合及读写边界。
- **仍有公共合同或硬件门槛**：Vulkan [#32735](https://github.com/ggml-org/llama.cpp/commit/8a97fa98ab1a454709bbf5ac979661feaeadec40) 补齐 `SCALE` shader 步长，不解除 omni core 的 `ggml_is_padded_1d` 与 SYCL/WebGPU 限制；继续按第 4 节暂缓。[#31775](https://github.com/ggml-org/llama.cpp/commit/c56be864f482dc88a6d62a0816a265034941935f) 改 scheduler split，属于 LES/调度专项；`COL2IM_1D` 后续修正、GDN、FP8/Q2_0、新 Metal matmul 和 RDNA3/4、ROCm、移动 GPU 专用优化，不以本机现有结果代验。

## 8. 同步范围盘点：以两端最终行为为准（未定稿）

**比较起点不是上次调研日期。** omni `3109cfe31b7c67e8ce7b7191d5e613594ecf7f0d` 记录从上游 `cb47092b007fcd5122eee2e8bb32ce972cdb23c2` 同步；两个提交的 **`ggml/` 子树都是 `d87f2dd8f79b6eae13bfa6ef8612fa67956e718e`**。本轮据此从 `cb47092b0`（不含）查到上游 `87f816e87`，与目标 `dc4a6c38` 比最终行为，不用中间某笔补丁能否 cherry-pick 代替。不能把这个子树结论外推到整个仓库。

**覆盖边界。** [来源索引（TSV）](upstream-operator-scope.tsv) 枚举 `ggml/` 和算子专项测试路径上的 1,406 笔输入（至旧调研点 1,286 笔，之后 120 笔）。按上游历史列出，**一行是一个来源提交，不是一个需同步算子或一个实施任务**。`线索` 列把已调研的切片关联到原 ID 或本路线图；无关联并不代表不适用。`不同路径数/涉及路径数` 比较该笔触及路径在两端最终树的文件模式和对象，便于复核；文件差异不证明行为缺失，同路径消失也要排查改名/替代。路径筛查之外的 model/mtmd 构图、配套格式、融合调用者及测试，按最终行为和被选依赖回查，不宣称这里已逐项审完。

复核索引分母（在上游参考仓库运行；输出 `1406`）：

```bash
git rev-list --count cb47092b0..87f816e87 -- ggml \
    tests/test-backend-{ops,tensor,sched}.cpp 'tests/test-cuda*' 'tests/test-quant*' \
    'tests/test-opt*' 'tests/test-rope*' tests/test-{conv-1d,export-graph-ops,metal-graph-optimize,tiled-mulmat}.cpp
```

本版 216 笔能关联已记录的切片，1,190 笔尚无此类关联。**这不是 216 笔已结案、1,190 个算子待搬。** 待核时先看行为在上游终点还在不在，再看目标实现与调用合同；遇到一串引入、修正和回退，应留下一个最终判断及多个来源，而非逐笔发任务。新后端（如上游新增的 `ggml-et`）和只改构建、文档、测试的输入，也要区分平台引入、算子依赖或不适用，不能因命中 `ggml/` 就算需要同步。

### 同步范围目录

按**已核对的行为**归类，不按整个提交归类。前两组都已确认需要同步，区别只是能否完成验收；第三组则是**是否需要同步本身**仍有前提。四组不是功能批次，也不表示先后顺序。尚未核对的来源和只核过部分 dtype/backend 的剩余切片，留在[来源索引](upstream-operator-scope.tsv)待判，不硬分进四组。

#### 需要同步

- **已有本地候选、尚未交付**：P4 的 CUDA/Vulkan `POOL_1D`、Vulkan `PAD_REFLECT_1D`、CUDA `CONV_TRANSPOSE_1D` fallback；P5 的 CPU/CUDA BF16 `RMS_NORM`、CPU F16 `SET_ROWS`、Vulkan IQ/TQ 量化路径。分别见 [P4 验收记录](operator-acceptance/2026-11-20-p4-audio-gpu.md)和 [P5 预演记录](operator-acceptance/2026-11-20-m3-types-quantization.md)；均不计作目标 `master` 已有。
- **目标行为缺失**：多 batch `ggml_conv_1d` 的输出顺序、CUDA `ROLL` 的非连续输入、CPU/CUDA BF16 `SiLU`、CUDA/Vulkan 按量化块 `CONCAT`。见[两端源码对照](#新确认的目标差异无序行不代表分组)。
- **后端正确性修复**：Vulkan 标量 FA 的共享内存预算、FP16 `DIAG`/`TRI` 写零、非 UMA buffer 的未对齐填充与非零清除；CUDA `fastdiv` 参数边界。见[上游提交与验收方法](#已有目标树差异证据的修复无序)。

**已确认项的功能切片**（仅第一项有执行顺序，不等同 PR 划分）：

| 功能面 | 同步切片与验证边界 |
|---|---|
| **Vulkan 三角与对角 shader**（首项已在开发树验证） | `DIAG`/`TRI` 写零用同一 storage-only FP16 规则；只动两个 shader，不改变 dtype、调度或公共 API。RTX 5060 逐元素读回和 SPIR-V 对照通过；F16 `TRI` 仅后端执行通过，公共构图仍限制 F32。见[验收记录](operator-acceptance/2026-11-24-vulkan-diag-tri-fp16.md)。 |
| 张量布局与搬运 | CUDA 跨步 `ROLL` 与 CUDA/Vulkan 量化 `CONCAT` 是独立切片：前者核对真实字节步长，后者核对量化块及拼接维；CPU `CONCAT` 不重复搬。 |
| 卷积输出与音频 | batched 正向 `ggml_conv_1d` 检查 batch/输出通道顺序；P4 的池化、反射填充和反卷积 fallback 仍独立验收，不合成一项。 |
| 计算类型与量化 | BF16 `SiLU` 与 P5 的 BF16 `RMS_NORM`、F16 `SET_ROWS`、Vulkan IQ/TQ 路径分别核对 dtype、实际分发和数值，不因都涉及类型就共用准入。 |
| 后端资源与 dispatch | Vulkan 标量 FA 预算、Vulkan 非 UMA buffer 填充、CUDA `fastdiv` 参数检查各有不同合同和验证，不作为一笔补丁。 |

#### 需要同步，但验收受阻

| 已确认的行为 | 完成验收还缺什么 |
|---|---|
| [CUDA MMQ 大输出的 64 位目标偏移](#已有目标树差异证据的修复无序) | 完整用例仅输出就约 8.9 GB，需更大显存；本机偏移算术检查不替代整算子验收。 |
| [Metal private buffer 的填充长度](#已有目标树差异证据的修复无序) | 需 macOS 真机实际走 private blit；shared 路径通过不能代验。 |
| [SYCL `CLAMP` 步长](#新确认的目标差异无序行不代表分组) | 需 SYCL 设备执行带步长的输入和输出。 |
| [OpenCL `SiLU`、`ARGMAX`](#新确认的目标差异无序行不代表分组) | 需 OpenCL 设备验证 F16/非连续 `SiLU` 及连续 F32→I32 `ARGMAX`。 |
| [WebGPU `ROLL`、`POOL_2D`](#新确认的目标差异无序行不代表分组) | 需 WebGPU 设备验证多轴循环偏移及带 padding 的池化。 |

#### 有条件同步

- **取决于调用合同**：普通 `CLAMP` 与 `_inplace` 的输出所有权，要先核对 omni 调用者对别名的依赖；Hadamard `MUL_MAT` 的 F16 右输入快路，要确认 hint 的消费者。见[源码对照](#新确认的目标差异无序行不代表分组)。
- **取决于能力范围和前置**：Hexagon `TIMESTEP_EMBEDDING`/`UPSCALE` 需要匹配的 host/DSP 实现；SYCL `GET_ROWS_BACK`、`SIGMOID_BACK` 和 `TRI` 反向取决于训练能力范围。Vulkan 非连续 `SCALE`、radix `TOP_K` ties、CUDA few-row MMQ 的修正均不能脱离各自前置。见[依赖说明](#不当作可独立同步的修复)和[暂缓登记](#4-暂缓任务登记表deferred-registry)。
- **取决于模型需求或收益**：CPU 大 `GET_ROWS`、CUDA cooperative `SOFT_MAX`、Vulkan 窄 N matmul、CUDA 全行池化、BF16 `ROPE`/`SET_ROWS` 和 Vulkan 多算子 BF16。判断条件见[调用路径与性能对照](#性能与能力补齐先验证收益或调用需求)；旧 P6–P9 不据此自动排期。

#### 不重复同步

- **目标已合入**：以 [#156 提交索引](#2-pr-156-合并前的提交索引350a8357ba775510-笔) 的后端、类型和行为为界。例如 CPU 量化 `CONCAT`、Metal `GROUP_NORM` 的 `ne03` 已修；不能据此划掉其他后端的同名算子。
- **上游最终没有这项差异**：Vulkan MMID 按平均每 expert token 数选 tile 的改动已撤回；CUDA BF16 `XIELU` 的 kernel 虽在，最终支持判断不放行。见本节末的[排除依据](#排除依据)。
- **目标不适用或不属生产算子**：`B13-F16C` 修的是 omni 未引入的退化；保留 omni 仍使用的 `ADD1`、`DIAG_MASK_INF/ZERO`。调度测试 `SLEEP`、测试过滤器零命中退出码另记为验收配套，不列为生产算子；[本地疑点](upstream-operator-extensions.zh.md)也不算作已有上游修复。

### 新确认的目标差异（无序，行不代表分组）

以下是除了第 2、4、7 节之外补核的行为。源码位置均可在两个固定终点用 `git show <SHA>:<路径>` 重查。这里的“缺”指源码合同或执行路径，不是设备测试结论。

| 目标缺什么 | 上游依据与两端区别 | 范围判断 |
|---|---|---|
| batched `ggml_conv_1d` 输出顺序 | `6868a52cb`；`ggml/src/ggml.c:ggml_conv_1d` 在 omni 直接 reshape；上游先区分 batch 与输出通道，再 permute 成连续输出。用 batch、输出通道均大于 1 的情况区别；与 P4 反卷积不同。 | 需同步 |
| CUDA `ROLL` 的非连续输入 | `f8def7fe1` 是中间限制，最终 `d88801604` 的 `roll.cu` 传入四维字节步长。omni 已放行 F32，但仍从形状推算连续地址。 | 需同步最终行为，不重复搬临时限制 |
| BF16 `SiLU`（CPU、CUDA） | `2090f60f0` 的一个切片。目标 `ggml-cpu/ops.cpp` 和 `ggml-cuda/unary.cu` 只走 F32/F16；最终上游 BF16 有分发和实现。不是 P5 的 BF16 RMS。 | 需同步；同一提交的其他操作分别判定 |
| Hadamard `MUL_MAT` 快路的 F16 右输入 | `4fea119de`、`6f856c709`；目标 CPU `ops.cpp` 与 CUDA `fwht.cu` 仅有 F32 快路。不是普通 F16 matmul 全部缺失。 | 有条件同步；核对 Hadamard hint 的消费者 |
| CUDA、Vulkan 的量化 `CONCAT` | `78d2f5246`、`ea63b4d32`；目标 `ggml-cuda.cu` 只接受 F32，`ggml-vulkan.cpp` 也无 Q4_0 拼接路径。最终上游可按块拼接符合布局约束的同类型输入。 | 需同步；不重复移植 #156 的 CPU 修复 |
| SYCL `CLAMP` 步长；SYCL `GET_ROWS_BACK` | `f3b407ca1`：目标 `element_wise.cpp` 线性寻址，上游分别传源/目的步长。`4d7d7703f`：目标只有正向分发，上游 `getrows.cpp` 有受类型和布局约束的 F16/F32 反向内核。 | 前者需修；后者是缺失的反向能力。均待 SYCL 验收 |
| OpenCL `SiLU` 输入范围；连续 F32→I32 `ARGMAX` | `ede610678`：目标只接受连续 F32，上游 `kernels/silu.cl` 有 F16 及跨步路径。`c7fc50941`：上游 `kernels/argmax.cl` 有归约及相等值选择规则，目标 `ggml-opencl.cpp` 无对应分发。 | 需同步对应后端能力，待 OpenCL 验收 |
| WebGPU `ROLL`、`POOL_2D` | `f5e6915c2`、`4db8b7638`。目标有 `PAD` 不代表有 `ROLL`；上游用 circular pad 实现 F32 `ROLL`，另有连续 F32 池化 shader，AVG 的边缘分母为完整窗口。 | 需同步对应后端能力，待 WebGPU 验收 |
| Hexagon `TIMESTEP_EMBEDDING`、`UPSCALE` | `dca216ad6`、`8a199ad31`。目标有公共构造，没有 HTP 分发/设备 kernel；上游需配套 host 参数校验、DSP opcode、HVX kernel 及 VTCM 预算。 | 有条件同步；host/DSP 版本和 HTP 真机是前提，不是排除理由 |
| `CLAMP` 输出所有权 | `6036c635e`；目标普通 `ggml_clamp` 返回输入 view，上游普通版独立输出，显式 `_inplace` 才共享存储。与 B01 的 CPU/CUDA view 寻址不是同一行为。 | 有条件同步；核对 omni 调用者是否依赖别名以及 allocator 约束 |
| `SIGMOID_BACK`、`TRI` 反向 | `ad50351f5`、`0eebb6edd`。前者是新增计算 opcode（CPU F32/F16），后者复用 `TRI` 构造反向图，不存在新 `TRI_BACK` opcode。 | 上游已有、目标缺失；列入反向能力，训练可达性与推理验收分开 |

**公共枚举已逐项核对。** 两端 `GGML_OP_COUNT` 为 96→101：新增 8 个名字（E06 `COL2IM_1D`、E07 的 `LIGHTNING_INDEXER` / `DSV4_HC_COMB/PRE/POST` / `TOP_K_MASK`，以及 `SLEEP`、`SIGMOID_BACK`），删除上述 3 个旧名；`SLEEP` 是 `ac830a9cb` 的调度测试配套。`ggml_unary_op` 名字不变，GLU 子类新增 `SWIGLU_CLAMP`，dtype 只新增 `Q2_0`、`F8_E4M3`；不要把精度参数当成新 dtype。枚举覆盖不代表同名 opcode 的布局、精度和每种后端路径都已核完。

### 排除依据

`94a0ae3e7` 的 Vulkan MMID 按平均每 expert token 数选 tile 被 `3c9e747f7` 撤回；两端最终均传 `nei1`，不列该切片。`5ad1c5da0` 虽添加 BF16 `XIELU` kernel，最终上游 CUDA 支持判断不接受 BF16 `XIELU`，不能从 BF16 `SiLU` 推定它是可直接同步的已支持路径。

*本路线图规划与上游差异核对有 AI 辅助。*
