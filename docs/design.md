# 设计与需求追踪

## 1. 问题模型

题目中的故障不是单个缓存键过期，而是多个权威维度同时变化：

- kernel 自动调优产生多个未完成候选；
- 模型热切换改变模型版本和权重契约；
- 进程滚动重启改变 worker/process term；
- 设备恢复改变设备 incarnation、驱动代次或显存契约；
- 显存池整理可能回收仍被捕获图引用的缓冲区；
- 并发重试可能复用旧票据或旧输出槽。

本实现把这些维度编码为不可变指纹和单调栅栏，把“候选通过校验”和“成为执行权威”分成两个原子步骤。没有真实 GPU 时，kernel 数值由确定性模拟器执行；协调器的锁、CAS、票据、引用计数、容量和线程压力都是真实代码路径。

## 2. 身份与栅栏

`EnvironmentFingerprint` 的摘要覆盖：

- `device_instance_id`：物理设备实例；
- `device_incarnation`：复位/恢复后的设备任期；
- `driver_generation` 与 `driver_version`：驱动代次；
- `model_id`、`model_version`：模型版本；
- `MemoryContract.version`、`pool_generation`、对齐和工作区上限：显存契约。

`ShapeIdentity` 的摘要覆盖操作名、逻辑形状、dtype、strides、对齐。张量布局变化会产生不同 `shape_key` 和 `shape_digest`，并通过 `change_shape_layout()` 撤销旧布局权威。

每个 `ShapeAuthority` 保存当前 `revision` 和随机化 fence token。每次提升候选或切换权威时 revision 递增并轮换 token。每个 `ExecutionGeneration`、`ExecutionPlan`、`CaptureGraph`、`RunTicket` 都复制当时的 `env_digest`、`shape_digest`、`revision` 和 `fence_token`。

发布 `CandidatePublication` 必须同时满足：

1. `env_epoch_id` 存在且 epoch 仍 ACTIVE；
2. `process_term` 等于协调器当前进程代次；
3. shape authority 位于该 epoch；
4. 发布的 revision/fence 等于当前 authority；
5. tuning job 存在、未取消且绑定同一 worker/process/worker term/fence；
6. candidate ID 与 job 绑定，report digest 与 candidate content digest 一致；
7. `ValidationReport.gate_ok()` 为真；
8. 候选和产物能通过资源容量与字节预算。

任一条件失败都返回结构化 `PublishReceipt`。陈旧发布计入 `publications_dropped_stale` 并写审计环，不写入当前权威，也不替换计划或图。

## 3. 数值门控

校验域包括 `zeros`、`ones`、`small_mixed`、`large_values`、`negative_mixed`，并可加入带 stride 的 `strided_view`。候选模拟器显式建模两类错误：

- `tail_guard=False` 时只启动完整 tile，剩余元素为 `None`；
- `stride_aware=False` 时按连续存储读取，非连续布局得到错误偏移。

参考实现使用同一 dtype 舍入规则计算 oracle，检查缺失元素、绝对误差和相对误差。`gate_ok()` 要求报告完成、覆盖率完整、所有必需域都运行且全部通过。中断报告即使已运行的域正确，也不能进入正式路径。

正式请求执行时还会再次用 oracle 检查输出；若已验收计划在运行时产生超差结果，票据失败并释放缓冲区，不会把错误结果作为成功响应返回。

## 4. 执行、图和显存生命周期

`begin_request()` 只读取当前 ACTIVE authority，并在锁内完成：

- 校验 generation/authority fence；
- 取得不可变 plan/graph；
- 校验图的全部绑定；
- 分配请求私有输入/输出缓冲区；
- 创建绑定到精确 generation/graph/buffer 的 `RunTicket`。

`execute_ticket()` 不重新选择权威，因此切换发生在 begin 与 execute 之间时，旧票据仍只使用旧代次资源；这是安全的在途排空。新请求在切换后 begin，必然使用新代次。旧代次在仍有 running ticket 时不会关闭图或回收工作区；最后一个票据完成后，`_reap_generation_if_idle_locked()` 才关闭图并回收该代次缓冲区。

`BufferPool` 的每个缓冲区有 address、contract version、generation 和 pin 集合。图工作区以 `graph_id` 为 owner pin；请求 I/O 以 `ticket_id` pin。`reclaim()` 对有 pin 的缓冲区抛出 `BufferInUse`。`compact()` 只回收无 pin 的 free 块，并比较所有存活缓冲区地址；图的 `GraphBinding` 保存捕获时的 buffer ID、地址、大小和契约，`verify_bindings()` 会检测缺失、地址变化、缩小或契约漂移。

请求结果包含 `request_id`、`ticket_id`、generation、plan、graph、私有输出 buffer ID 和值校验和。每个请求使用独立输出缓冲区；结果映射以 request ID 为键。重试调用 `retry_request()` 后回到队列，下一次 `begin_request()` 重新解析当前权威并创建新票据。

## 5. 恢复和缓存

`PlanCache` 是有界的持久化式计划记录。记录只保存可重建的配置、形状、摘要和验收摘要，不保存未校验状态。设备恢复创建新的 `AutotuneCoordinator`（代表新进程/设备任期）并调用 `recover_from_disk()`：

- 按 `env_digest + shape_digest` 选择完全匹配记录；
- 对匹配配置重新运行数值门控后才能恢复为 generation；
- `prune_mismatch()` 删除所有不属于当前指纹的旧记录；
- 没有匹配记录或恢复校验失败时，立即安装安全 baseline。

因此设备恢复不会复用上一任期的计划和捕获图；新图和缓冲区在新 pool/contract 上重建。测试用 `time.perf_counter()` 验证恢复调用远低于 5 秒；验收 SLO 模型使用保守的 `0.42s` 恢复时间。

## 6. 并发和资源边界

协调器使用可重入锁保护状态转换；公开发布、请求、切换和恢复方法都是线程安全的。确定性混沌测试使用单线程 LCG 事件序列，可重复；线程压力测试用四个线程分别执行请求、调优发布、周期切换和显存整理，最后调用 `assert_invariants()`。

`BoundedMap` 和 `BoundedQueue` 记录每个键的计费大小，覆盖条目数和字节数。`RingLog` 使用 `deque(maxlen=...)`。默认限额见 README。任何超限都抛出 `CapacityExceeded`/`MemoryPressureError`，由调用方记为预期拒绝或失败，不会让集合无限增长。

## 7. SLO 计算口径

`performance.evaluate_slo()` 生成 2000 个带确定性抖动的 baseline/chaos 服务时延样本，计算 P99 比值。吞吐比由两部分组成：

- 服务能力比：`baseline_latency / (recovered_latency + fencing_overhead)`；
- 可用率：`(window - recovery_downtime - compaction_pause) / window`。

当前验收参数给出恢复 `0.42s`、吞吐比约 `0.936`、P99 比约 `1.059`，满足题目门槛。`measure_local_throughput()` 另外真实执行协调器请求路径并统计本地操作速率，证明实现可运行；它不冒充 GPU 吞吐。

## 8. 需求追踪

| 题目要求 | 实现位置 | 回归测试 |
| --- | --- | --- |
| 同一形状多套未完成结果 | `coordinator.start_tuning()`、`TuningJob`、场景并发 5 个作业 | `test_generation_fence.py`、`test_acceptance_scenario.py` |
| 旧 worker 迟到发布覆盖新候选 | `publish_candidate()` 栅栏检查、`_drop_publication_locked()` | `test_late_old_publication_cannot_overwrite_promoted_candidate` |
| 部分数值检查方案被执行 | `ValidationReport.gate_ok()`、`numeric.validate_candidate()` | `test_numeric_gate.py`、`test_partial_failed_candidate_is_rejected_before_authority_change` |
| 设备/驱动/模型/布局/契约变化失效 | `EnvironmentFingerprint`、`switch_environment()`、`change_shape_layout()` | `test_generation_fence`、`test_layout_and_device`、`test_recovery_cache` |
| 迟到结果丢弃且不重新占位 | 陈旧 receipt 不写入 maps/current authority | 主场景 `ancient_compile...`、`old_process...` |
| 每次执行和图属于一个代次 | `RunTicket`、`ExecutionGeneration`、`CaptureGraph` | `test_request_retry_generation`、`test_memory_graph` |
| 并发切换/重试不混用 | 不可变 ticket、当前 authority 解析、`retry_request()` | `test_inflight_ticket...`、`test_retry_after_failure...`、线程压力 |
| 设备恢复不复用旧计划 | `PlanCache.prune_mismatch()`、`recover_from_disk()` | `test_recovery_cache`、`test_device_instance_replacement...` |
| 显存整理不引用回收缓冲区 | `BufferPool` pin、`compact()`、`CaptureGraph.verify_bindings()` | `test_memory_graph`、主场景 compaction check |
| 静默错误/结果串请求 | oracle 复查、私有输出 buffer、request checksum | `test_distinct_request_values...`、主场景隔离 check |
| 5 秒恢复、75% 吞吐、P99 +15% | `performance.evaluate_slo()`、恢复测试 | `test_slo_contract`、验收报告 |
| 各类内存真实上限 | `ResourceLimits`、`BoundedMap`、`BoundedQueue`、`BufferPool` | `test_resource_limits`、`test_bounded` |
| 未受影响模型结果一致 | 双 `AutotuneCoordinator` 场景 | 主场景 stable before/after checks |
| 持续并发/中断/压力 | `run_chaos_seed()`、`run_chaos_suite(32)`、`run_threaded_stress()` | `test_chaos_suite_eight_seeds`、`test_threaded_stress_has_no_defects` |

## 9. 验证命令

```bash
python3 -m unittest discover -s tests -v
./run_checks.sh
python3 -m gpu_autotune_validator acceptance --strict \
  --output artifacts/gpu-autotuner-report.json
```

最近一次完整 `run_checks.sh` 结果为 35 个测试全部通过，严格验收 `passed=true`，32 个混沌种子无 violation/unexpected error。
