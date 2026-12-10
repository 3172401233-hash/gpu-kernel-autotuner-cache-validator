# GPU Kernel Autotuner Cache Validator

一个仅依赖 Python 标准库的确定性参考运行时与验收套件，用来验证 GPU kernel 自动调优在并发调优、模型热切换、滚动重启、设备恢复和显存压力下的代次一致性。它不要求本机有 CUDA 或 GPU：kernel 数值行为由可执行的仿射 kernel 模拟器和参考 oracle 产生，协调器、栅栏、缓存、图绑定、资源配额和故障序列都是真实 Python 状态与并发控制，不是只输出文字的方案文档。

## 运行

```bash
python3 -m compileall -q gpu_autotune_validator tests
python3 -m unittest discover -s tests -v
./run_checks.sh

python3 -m gpu_autotune_validator acceptance --strict \
  --output artifacts/gpu-autotuner-report.json
python3 -m gpu_autotune_validator demo
python3 -m gpu_autotune_validator chaos --cases 32
```

`./run_checks.sh` 依次执行编译、35 个 `unittest`（包含 8 个混沌种子和线程压力）以及 `--strict` 验收；严格验收运行完整主故障链和额外 32 个确定性混沌种子，并写出 `artifacts/gpu-autotuner-report.json`。`artifacts/` 保留为本地验收产物目录，反馈平台提交源码时使用 pathspec 排除该目录。

## 核心保证

- **一个执行和一张捕获图只属于一个调优代次。** `ExecutionGeneration`、`ExecutionPlan`、`CaptureGraph`、`RunTicket` 和 `RequestResult` 都绑定同一个 `generation_id`、环境摘要、形状摘要、revision 和 fence token。新请求只能从当前 ACTIVE authority 取票；已经开始的请求持有不可变票据和缓冲区租约，可在切换后排空，但不会复用新代次的 kernel、图或输出。
- **变化即失效。** `EnvironmentFingerprint` 包含设备实例、设备恢复 incarnation、驱动代次/版本、模型 ID/版本和显存契约版本；`ShapeIdentity` 包含形状、dtype、stride、对齐和操作类型。模型热切换、设备恢复、驱动变化、张量布局变化或显存契约变化都会撤销旧 epoch/shape authority，取消旧调优作业，并让旧发布因 epoch、revision、fence 或 process term 不匹配而被丢弃。
- **迟到结果不能重新占位。** `publish_candidate()` 在锁内依次检查 epoch 状态、进程代次、shape revision、fence token、作业绑定、worker/process term、报告摘要和数值门控。旧 worker 的长编译结果即使数值正确，也只能得到 `dropped_stale` 回执，不会写入候选权威、覆盖新计划或替换捕获图。
- **数值门控是正式路径的前置条件。** 每个候选必须完成全部必需输入域检查且 `ValidationReport.gate_ok()` 为真。未完成、中断、失败、缺尾块、错误 stride 假设或只覆盖部分域的报告都会被拒绝；协调器没有绕过门控执行候选的公共路径。
- **捕获图不能引用回收缓冲区。** `BufferPool` 使用引用钉扎、契约版本、对齐地址和硬预算。图工作区缓冲区由 `CaptureGraph` 持有 pin；`reclaim()` 遇到 pin 会拒绝，`compact()` 只回收无 pin 空闲块并验证存活地址不变。图关闭并确认无在途票据后，才释放旧代次缓冲区。
- **请求输出隔离。** 每个 `RunTicket` 分配私有输入/输出缓冲区，结果按 `request_id` 和票据生成校验和；测试用不同输入验证每个结果对应自身输入，且输出缓冲区 ID 不重复。重试会重新解析当前 authority，生成新票据、新图绑定和新缓冲区，绝不续用旧 ticket。
- **恢复不跨任期复用缓存。** `PlanCache` 是有界的已验收计划记录。设备恢复时只接受环境摘要和形状摘要完全一致的记录；不一致记录会被剪枝。没有匹配缓存时立即安装通过完整门控的 baseline，保证恢复路径不等待调优。
- **所有状态有真实上限。** `BoundedMap`、`BoundedQueue` 和 `RingLog` 同时限制条目数与字节数并精确记账；默认限额覆盖调优任务 64、候选 256/16 MiB、计划 128/4 MiB、图 64/1 MiB、等待请求 512/16 MiB、活跃票据 128、结果 1024/32 MiB、审计事件 1024 和模拟 GPU 显存 256 MiB。

## SLO 证据

验收报告中的确定性 SLO 模型使用 baseline 与恢复后服务时延、fence 开销、恢复停机和显存整理暂停计算：

- 恢复时间模型为 `0.42s`，低于 `5s` 限制；真实 `recover_from_disk()` 路径也有小于 5 秒的回归测试。
- 吞吐比约为 `0.936`，高于 `0.75`。
- P99 时延比约为 `1.059`，低于 `1.15`。
- 主场景中未受影响的第二设备/模型在目标切换和恢复前后各 40 个请求，校验和集合保持不变。

这些数字是本仓库确定性模型的验收证据；接入真实 GPU 时，将 `numeric.run_candidate_kernel()` 替换为实际 kernel/数值比对，将 `performance.evaluate_slo()` 的时延输入替换为 CUDA event 或服务端实测值即可，代次栅栏和资源协议不需要改变。

## 代码布局

- `gpu_autotune_validator/models.py`：指纹、形状、配置、报告、代次、作业、票据、结果和资源限额。
- `gpu_autotune_validator/bounded.py`：硬容量 map/queue 和环形审计日志。
- `gpu_autotune_validator/numeric.py`：确定性 kernel 模拟器、参考 oracle、输入域和全域校验。
- `gpu_autotune_validator/memory.py`：显存池、pin、整理、缓冲区和捕获图绑定。
- `gpu_autotune_validator/cache.py`：有界持久化计划缓存记录。
- `gpu_autotune_validator/coordinator.py`：权威切换、发布 CAS、门控、请求票据、重试、恢复和不变量检查。
- `gpu_autotune_validator/performance.py`：P99/吞吐 SLO 模型和本地探针。
- `gpu_autotune_validator/scenarios.py`：题目故障链、32 种子混沌和线程压力。
- `gpu_autotune_validator/acceptance.py` 与 `__main__.py`：严格验收报告和 CLI。
- `tests/`：35 个单元、并发、恢复、容量和端到端回归测试。
- `docs/design.md`：不变量论证和需求追踪矩阵。

## 最小 API 示例

```python
from gpu_autotune_validator import AutotuneCoordinator
from gpu_autotune_validator.models import EnvironmentFingerprint, MemoryContract, ShapeIdentity

fp = EnvironmentFingerprint(
    device_instance_id="gpu-0", device_incarnation=1, driver_generation=550001,
    driver_version="550.54.14", model_id="llm", model_version="v1",
    memory=MemoryContract(version=1, pool_generation=1),
)
shape = ShapeIdentity(name="shape", shape=(129,), dtype="float16")
runtime = AutotuneCoordinator(fp)
runtime.bootstrap_shape(shape)
runtime.submit_request("req-1", shape.key)
result = runtime.serve_request("req-1")
assert result.success and runtime.assert_invariants() == []
```
