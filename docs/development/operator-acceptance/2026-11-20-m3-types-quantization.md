# M3 验收：BF16 RMS、F16 行写入与 Vulkan 量化（2026-11-20）

本地输入 `b6f505e6baa3c54a18fbce3472f6fa773f7e9635`，固定只读参考 `ggml-org/llama.cpp@61dbf49228c8a96b72e40c89d93cb7c003411f8c`。下列上游提交均在该参考的祖先历史中。上游差异核对、回移适配及验收有 AI 辅助。

| 修复包 | 原始上游提交 | 本地适配 |
|---|---|---|
| C04 BF16 `RMS_NORM` | [`31953bcf74ba489a8bbb0c936c5fcf24fcf9485c`](https://github.com/ggml-org/llama.cpp/commit/31953bcf74ba489a8bbb0c936c5fcf24fcf9485c) | 只启用通用 CPU 与 NVIDIA CUDA 前向。保留本地 CUDA 256/1024 线程、Y/Z 循环、归约同步和连续输出限制；不带 CUDA 向量化、BF16 ADD/MUL/融合或反向。未适配后端的能力门控按原 kernel 对齐。 |
| C04 F16 源 `SET_ROWS` | [`68a521b591edd2f36a456809230d63aa81003dfc`](https://github.com/ggml-org/llama.cpp/commit/68a521b591edd2f36a456809230d63aa81003dfc)、[`7cbd61002d0815d440a48db011360998ca61346b`](https://github.com/ggml-org/llama.cpp/commit/7cbd61002d0815d440a48db011360998ca61346b) 的 CPU 部分，加 [`5cdadfc326163ed1fa66cf609fb1761f7928900c`](https://github.com/ggml-org/llama.cpp/commit/5cdadfc326163ed1fa66cf609fb1761f7928900c) | F16 到 F16 按行原样复制；F16 到有 `from_float` 的类型先用逐线程 F32 scratch。只改变需转换的节点的线程规划，保留 F32 源和 F16 直拷路径。CUDA/Vulkan 等未移植 F16 源的后端拒绝；可回退的图由 CPU 执行。 |
| C09 Vulkan IQ 整数通路 | [`bbd488c42abbcf725e7c713bc184eb0ca4a73986`](https://github.com/ggml-org/llama.cpp/commit/bbd488c42abbcf725e7c713bc184eb0ca4a73986)、[`b1ff4ca23630ac7c5a275405353ddb5c486332c9`](https://github.com/ggml-org/llama.cpp/commit/b1ff4ca23630ac7c5a275405353ddb5c486332c9) | IQ3_S 的 MM/MM-ID，以及 IQ4_XS 的 MM/MM-ID/MMV/MMV-ID。沿用本地 `CREATE_MMQ`、shader 生成和 push constants；IQ3_S 计入 2048 B LUT 并采用 K 类 tile，IQ4_XS 计入 int8 codebook。没有引入上游 IQ4_XS 浮点 loader 重排或 matmul specialization 重构。 |
| C09 Vulkan TQ 通路 | [`a7cd2f0e98ffa4e939276287be1fa76891908d2e`](https://github.com/ggml-org/llama.cpp/commit/a7cd2f0e98ffa4e939276287be1fa76891908d2e)、[`8fe90e1fbfc065f17a0b233c9df239423cd24a75`](https://github.com/ggml-org/llama.cpp/commit/8fe90e1fbfc065f17a0b233c9df239423cd24a75) | 复用现有 TQ1_0/TQ2_0 格式，接入浮点 MM/MMV/ID、`GET_ROWS` 与内部反量化到 F16；不启用公共 `CPY`。TQ2_0 反量化按 shader 的每组 `256 * 256` 元素分发，修正固定上游中的 `256 * 64` 注册。Metal/SYCL 的相邻能力调整仅为拒绝未实现的路径。 |

未改变模型图、权重格式或现有 KV 写入路径。BF16 权重并不意味着模型会向 `RMS_NORM` 输入 BF16；F16 缓存目的地并不意味着 `SET_ROWS` 源为 F16。不据算子验收宣称模型端到端收益。GPU 固定分配的目标视图也不一定能回退到 CPU；此处只验证可调度的图。

## 同一候选树的结果

| 实际检查 | 结果 |
|---|---|
| `RMS_NORM,RMS_NORM_BACK,SET_ROWS` | CPU AVX2 ASan/UBSan **287/287**，CUDA **175/175**，Vulkan **180/180**。新增 BF16 RMS CPU 8 条、CUDA 7 条执行；CUDA 拒绝 1 条带行间距的原地用例，Vulkan 拒绝 8 条 BF16。新增 F16 `SET_ROWS` CPU 3 条执行，CUDA/Vulkan 各拒绝这 3 条。拒绝不计通过。 |
| BF16 RMS 独立数值和调度 | 含非零偏移、带间距输入、原地及零行；四条用例各以 host double RMS oracle 验证，BF16 允差 1 ULP。CUDA 三条实际落 GPU，带间距的原地用例落 CPU；Vulkan 四条均落 CPU。F16 `SET_ROWS` 源放在两个 GPU 上时各验证一条 CPU 回退，精确匹配。 |
| CPU F16 `SET_ROWS` scratch 对照 | 4 线程、独立 `MUL` 与写入在同图，含 I32/I64 索引广播和 padded views。模拟旧的单槽 scratch 尺寸 `1280` B 时，ASan 在 F16→F32 行转换报告越界写；实际规划 `4352` B 后 F32、Q8_0 均通过独立数值与 padding 检查。F16 目的地 `0` B scratch，原样保留 NaN payload，三条均通过。这里是缩减工作区的对照，不是旧源码构建。 |
| CUDA BF16 RMS 动态检测及 F32 回归 | memcheck、racecheck 各 **7/7**，分别 **0 errors / 0 hazards**（racecheck 关闭 PDL）。含 `ne[2]`/`ne[3]` 各自跨 65535 的循环。F32 `RMS_NORM,RMS_NORM_MUL_ADD` fusion 开关两组各 **55/55**。 |
| Vulkan C09 数值、实际管线 | 默认 `NV_coopmat2v`、`KHR_coopmat`、普通 shader + 整数点积、普通 shader + 禁用整数点积，四组各 **52/52**。普通整数模式实际发射 IQ3_S/IQ4_XS 的 `matmul_*_q8_1` 和 `matmul_id_subgroup_*_q8_1`，并发射 activation 量化。默认模式发射 IQ4_XS `mul_mat_vec_*_q8_1_f32`，另强制 MMVQ 的 ID 组 **4/4**、命中 `mul_mat_vec_id_iq4_xs_q8_1_f32`。禁用整数点积的对照只走浮点。 |
| Vulkan TQ 专项 | 默认 CM2 和仅关闭 vector decode 的 CM2 分别验证 TQ2_0 向量/标量解码，标量专项 **10/10**。TQ1_0/TQ2_0 的 `GET_ROWS` 和浮点 MM/MMV/ID 实际执行。F16 RHS 探针每模式 **4/4**，逐元素与 CPU 解码加独立 dot oracle 精确匹配；非 CM2 同时命中两个 `dequant_tq*_0` 和独立 F16 matmul，其中 TQ2_0 为 100608 元素、确实发射 2 个工作组。 |
| 关联回归 | C09 CPU ASan/UBSan **52/52**，CUDA **34/34**（18 条 TQ 预期拒绝）；Vulkan 原有 Q4_0/Q2_K/Q6_K 共 **33/33**。最终 Vulkan 运行全部退出 0，未报告 validation 错误。 |

## 复验和边界

Ryzen 9 9900X，RTX 5060 / driver 615.78.08。使用当前路径下 `build-operators-b04/asan-avx2`、`build-operators-m1/cuda-fa`（sm120a，FA 保持开启，验证关闭 CUDA Graph）、`build-operators-b03-vulkan`（再配置 `GGML_VULKAN_DEBUG=ON`、`GGML_VULKAN_VALIDATE=ON`，启用 `VK_LAYER_KHRONOS_validation`）。用仓库 `.#cuda`/`.#vulkan` devShell 定向构建 `test-backend-ops`，保持 `flake.lock` 不动。

```bash
# T 为目标构建目录的 bin/test-backend-ops，在对应 devShell/设备环境中：
"$T" test -b "$backend" -o RMS_NORM,RMS_NORM_BACK,SET_ROWS -j 1
"$T" test -b "$backend" -o MUL_MAT,MUL_MAT_ID,GET_ROWS \
  -p '^(type_a|type)=(iq3_s|iq4_xs|tq1_0|tq2_0),' -j 1
```

Vulkan 普通整数模式设 `GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR=1 GGML_VK_DISABLE_COOPMAT=1`；再设 `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 GGML_VK_DISABLE_MMVQ=1` 为浮点对照。保留 KHR coopmat 时，在这张卡上仅关闭 CM2 **不**足以命中整数 MM/MM-ID。用 `ggml_vk_dispatch_pipeline` 证据判定实际选择，不用 pipeline 创建日志代替。

`build-operators-m3/evidence/` 保存日志、逐任务复验命令/退出状态、`types-probe.cpp`、`tq-f16-probe.cpp` 和 BLAKE3 manifest。未验收 HIP/MUSA、Metal、RISC-V/SpaceMIT、SYCL、OpenCL、CANN、OpenVINO、其他 Vulkan 设备或吞吐量。M3 已在开发分支提交为 `ccfc624abbd7a0b51cf89a7d6c31eb893b3ba8a1`，未更新 Draft PR #156。独立 P5 可按 C04 类型与 C09 的 IQ / TQ 依赖边界拆分评审。

## P5 基线预检（2026-11-21）

核对当时的 `tc-mb/llama.cpp-omni:master@350a835d5f8215145aa210a7df0f67e8877b5d6e`：M3 不能在该树原样交付。C04 的 CUDA BF16 `RMS_NORM` 沿用 P2/B12 的 Y/Z 循环与封顶分发（dev 提交 `c64b5c69bf253504973e2628fb083e52c1caa0f1`），维护用例要求 `ne[2]` 和 `ne[3]` 各跨过 65535。P4 只改音频通路，不提供这个前置；该基点和 P4 本地提交上均复现了相关冲突。另外还有 Vulkan `supports_op` 与测试上下文冲突，不能在基线未就绪时宣称已完整移植。

在单独的 `llama.cpp-omni-p5` / `verify/p5-m3-on-p156` 上用 #156 的本地快照 `cae9ca55dbc374662fb86e77675ef2f40b23acc0` 做**仅本地预演**。M3 的 28 个源码与维护测试文件可原样导入，暂存树为 `ff531cf97e811bb6487bcebe5750ac959632cfda`；临时索引逆向应用后回到快照树 `661cb9d5062156882348c5ba968105a496cc6ace`。不含 P4，不改变当时 #156 的 worktree/分支。这份预演不是目标树验收；实际基线与下一步见[主控路线图](../upstream-operator-packages.zh.md#6-next-action全局唯一执行指针)。

### 本地预演结果

在 `build-p5-rehearsal/{cpu,cuda,vulkan}` 新建 RelWithDebInfo 构建（`GGML_NATIVE=OFF`）；仍使用 Ryzen 9 9900X / RTX 5060，CPU 枚举检查例外仅施于 `test-backend-ops.cpp`。

| 检查 | 结果 |
|---|---|
| CPU ASan/UBSan | C04 **287/287**、C09 **52/52**；BF16 RMS 数值 **4/4**，F16 源 `SET_ROWS` 四线程 **3/3**。退出 0，无 sanitizer 报告。 |
| CUDA C04 | **175/175**；独立 BF16 RMS 数值和调度 **4/4**，另确认 F16 源 `SET_ROWS` 的 CPU 回退。F32 RMS 融合开关各 **55/55**；BF16 RMS memcheck / racecheck 各 **7/7**，分别 **0 errors / 0 hazards**。 |
| Vulkan validation | C04 **180/180**，独立 BF16 RMS 与 F16 行写入回退到 CPU 符合预期。C09 四模式各 **52/52**，实际执行 IQ 整数 MM/MM-ID 和 IQ4_XS MMV/MMV-ID；TQ 标量 CM2 **10/10**、F16 RHS 两组各 **4/4**（TQ2_0 反量化发射两个工作组），关联量化 **33/33**。退出 0，无 validation 错误。 |
| CUDA C09 关联回归 | **33/34**、退出 1；唯一失败是 `IQ4_XS MUL_MAT_ID`（`m=73, n=1, k=768, m_v=81`），其他未支持的用例不计为通过。该结果未记为通过。 |

**CUDA C09 基线对照**：候选的同一用例单独执行 12 次有 7 次数值失败。用相同测试驱动、相同过滤与设备配置，改加载从 `cae9ca5` 新建的四个 ggml 库（`ldd` 确认 `ggml`、`ggml-base`、`ggml-cpu`、`ggml-cuda` 均来自基线），同样 7/12 次失败。测试输入为随机生成；这些次数只证明偏差在 P5 之前已存在，不比较两树的失败概率。不删用例、不放宽容差；将其作为独立 CUDA 正确性问题跟踪。

**独立尾行对照**：用另一份 `cae9ca5` 快照新建 CUDA 库，唯一源码差异是 `ggml/src/ggml-cuda/mmvq.cu` 单 token 写回的行边界：`MUL_MAT_ID` 按单个 expert 的输出行范围裁剪，而不是用覆盖整 token 的列步长。使用相同驱动和过滤，原基线 20 次中有 6 次数值失败，实验版 **20/20**；实验版的 CUDA C09 关联矩阵另跑 **34/34**（退出 0）。结果验证了写回边界对这条数值偏差的影响。实验版只验证该写回假设，不是生产修复；未验收融合、读边界、其他设备或最终 `master`。未将改动加入 P5 或 #156。

构建、检查脚本和 job 记录在 `llama.cpp-omni-p5/build-p5-rehearsal/evidence/`，基线对照见 `job-cuda-baseline-iq4.jsonl`，独立写回实验见 `mmvq-tail-write-bound.patch` 和 `job-mmvq-tail-{baseline,build,row-bound}.jsonl`。P5 预演树仍未提交。最终交付前需在包含 P2/B12 的实际目标基线上重新验收，并明确处置这条已知 CUDA 数值失败。
