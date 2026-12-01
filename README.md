# 泵站振动预测 · 双工作器异步训练服务

用 NumPy 实现的线性回归，预测泵站振动信号的**下一次振幅**（基于前 3 个采样）。
两个 CPU 工作器通过 HTTP 异步领批、算梯度、提交更新。服务实现了**有界陈旧度**
（bounded staleness）与**陈旧梯度同步重算**协议，并可通过 API 指定批次延迟、
查询模型权重，以及每个批次「算梯度时采用的步号」与「实际更新步号」。

技术栈：Python 3.11 · NumPy · FastAPI · Uvicorn · Docker Compose。

记录仪可以把补传的振幅读数实时接入**尚未封存**的数据段；值班员指定截止号封存后，
该段读数按现有滞后顺序与中心化规则组成一个批次，立刻加入训练队列（`/claim`、
`/submit`）。详见第 5 节。

---

## 1. 快速开始

### Docker Compose（推荐）

```bash
docker compose up --build -d
curl -s localhost:8000/health          # {"status":"ok"}
python3 demo/demo.py                   # 完整演示（需 pip install httpx）
python3 demo/streaming_demo.py         # 补传读数 / 跨段组批 / 失败回滚
# 或纯 curl 版：
bash demo/curl_examples.sh
bash demo/streaming_curl.sh
docker compose down
```

### 本地开发

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
pytest                                 # 48 个测试
python demo/two_workers.py             # 两个独立 worker 并发训练
```

OpenAPI 文档：<http://localhost:8000/docs>

---

## 2. 数据与模型

**内置样本**（`app/data.py`，无需外部文件，确定性生成）：

```
振幅(t) = 1 + 0.22·sin(2πt/48) + 0.10·sin(2πt/11+0.4)
            + 0.06·sin(2πt/4.7+1.1) + 0.05·N(0,1)
```

360 个采样 → 357 个滞后样本，切成 36 个批次（每批 9–10 个）。
特征为中心化后的 `(amp[t-1], amp[t-2], amp[t-3])`，标签为 `amp[t]` 的中心化值。

**模型**：`ŷ = w·x + b`（NumPy 手写 MSE 与解析梯度，见 `app/model.py`），
SGD 更新 `w ← w − lr·∇L`，默认 `lr = 0.1`。
`/predict` 返回去中心化后的下一次振幅预测；不带 `window` 时使用数据集末尾窗口。

---

## 3. 一致性协议（核心逻辑，`app/trainer.py`）

模型维护一个单调递增的**版本号** `version`，每成功应用一次梯度 +1（即“步号”）。
每个批次记录：

| 字段 | 含义 |
|---|---|
| `computed_version` | 工作器**算梯度时**看到的模型版本 |
| `update_step` | 该批次梯度**实际生效**后的模型版本 |
| `applications` | 该批次被应用的次数（始终 ≤ 1） |

### 规则

1. **领批即取快照**：`POST /claim` 在返回前记录当前 `version` 与权重，
   模拟延迟发生在锁**之外**，因此另一工作器可以继续推进。
2. **陈旧度判定**：提交时 `lag = version − computed_version`。
   - `lag ≤ 1`（不超过一步）→ 用**当前**权重应用该梯度，`update_step = 新版本`；
   - `lag > 1` → **丢弃**结果，该批次进入**重算**（recompute）流程。
3. **重算期间**：
   - 同一时刻只允许一个活动重算，其它陈旧批次排队；
   - 另一工作器**总共仍可再更新一步**（`MAX_RECOMPUTE_ALLOWANCE = 1`），
     此后新的提交一律 `deferred`，直到重算结果生效；
   - 重算在领取时以最新版本为基准重新计算，提交后应用并解除阻塞。
     由于额度只有一步，重算任务最多只慢一步，因此必然可应用。
4. **每批只更新一次**：批次应用后，任何再次领批/提交都返回
   `already_applied` 并带上**原始** `update_step`（幂等）。
5. **领批租约**：一次领批会预留该批次，默认 5 s（`TRAIN_CLAIM_LEASE_MS`）。
   租约内重复领批返回 `already_pending`；租约过期后重新领批会作废旧任务
   （旧任务提交返回 `superseded`），避免客户端崩溃把批次永久卡死。
   被延迟（`deferred`）的任务**仍占用预留**，客户端应重试同一个 `/submit`，
   而不是丢弃它。

### 状态机

```
claim(v) ──compute──▶ submit
                         │ lag ≤ 1 ──────────────▶ applied (version+1)
                         │ lag > 1 ──▶ recompute scheduled
                         │              │ 其它任务最多再应用 1 步
                         │              │ 之后提交 → deferred
                         │              └─ claim(phase=recompute) → submit → applied
                         └ 批次已应用 → already_applied（返回原 update_step）
```

---

## 4. API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/config` | 超参、陈旧阈值、重算额度、租约、封存跨度上限 |
| GET | `/dataset/info` | 样本数、批次大小、特征名、末尾窗口 |
| POST | `/claim` | 领批并计算梯度。参数 `worker_id`、`batch_id`、可选 `delay_ms`、`phase`（`auto`/`normal`/`recompute`） |
| POST | `/submit` | 提交 `worker_id` + `job_id` |
| GET | `/model` | 当前权重、偏置、版本、全局 MSE、统计 |
| GET | `/batches` | 所有批次的 `computed_version` / `update_step` / 应用状态 |
| GET | `/batches/{id}` | 单批次详情 + 全部历史任务 |
| POST | `/batches/{id}/delay` | 给指定批次设置默认计算延迟 `{"delay_ms": N}` |
| GET | `/delays` | 已设置的批次延迟 |
| GET | `/state` | 模型 + 批次 + 重算状态的完整快照 |
| GET | `/recompute` | 活动/排队/已完成的重算 |
| GET | `/events` | 最近的协议事件（排障用） |
| POST | `/predict` | `{"window":[a,b,c]}`，省略则用数据集末尾窗口 |
| POST | `/readings` | 接收读数：`worker_id`、`readings:[{"index","value"}]`、可选 `corrections` |
| GET | `/stream` | 读数缓冲区、截止号、已封存段、组批中状态、封存结果 |
| POST | `/seal` | 封存到截止号：`{"cutoff": N}`，可选 `simulate_failure`、`grouping_delay_ms` |
| POST | `/admin/reset` | 重置模型与全部训练状态；可选 `{"drop_stream": true}` |

### 返回状态一览

| `status` | 含义 | 客户端动作 |
|---|---|---|
| `claimed` | 已领批并算完梯度 | 调 `/submit` |
| `applied` | 已更新，返回 `update_step` | 完成 |
| `already_applied` | 该批已更新过，返回原 `update_step` | 完成（幂等） |
| `recompute_required` | 梯度太陈旧，已丢弃并触发重算 | 稍后重新领批 |
| `deferred` | 等待重算完成 / 重算额度用尽 | 重试**同一个** `/submit` |
| `already_pending` | 该批已有在途任务 | 提交在途任务或等租约 |
| `superseded` | 任务被更新的领批取代 | 重新领批 |
| `rejected` | 参数/归属错误（`worker_mismatch` 等） | 修正请求 |

---

## 5. 记录仪补传与封存组批

值班员（或记录仪）通过 `POST /readings` 报送**从 0 起编号**的单路振幅读数。
读数在封存前可乱序到达，也可用 `"corrections": true` 更正已收到的样本。
值班员用 `POST /seal {"cutoff": N}` 指定向前推进的截止号。

### 组批规则

- 用**截至截止号、且尚未封存**的读数组成预测目标，目标区间为
  `(上次截止号, 本次截止号]`；可跨段取数——目标 `t` 的三个滞后
  `t-1, t-2, t-3` 即使落在上次截止号之前，只要读数还在缓冲里就能用。
- 每个目标的前 3 个采样号**都有读数**才成为样本；缺目标读数、
  缺任一滞后或 `t < 3`（历史不足）都跳过，并在 `skipped` 中给出原因与缺失号。
- 同一段的所有样本**组为一个批次**，按目标采样号升序，特征顺序为
  `(amp[t-1], amp[t-2], amp[t-3])`、与内置数据同样减去全局均值
  `mean_amplitude`，标签为 `amp[t]` 的中心化值。
- 批号形如 `seal-000012`（取截止号），只在**封存成功时**加入 `/batches`，
  返回 `batch_id` 与 `target_sample_numbers`。若该段没有任何完整样本，
  只推进截止号，不建批次（`status: "advanced"`，`batch_id: null`）。

### 封存期间与失败语义

- 组批（含模拟的 `grouping_delay_ms`）在锁外进行：期间**截止号之后的读数照收**，
  旧批次照常 `/claim`、`/submit`；但**本段内**的补报和更正会被暂时拒绝
  （`reason: "sealing_in_progress"`，`retry_after_seal: true`）。
- 同一时刻只允许一个封存在组批，另一个请求返回 `seal_in_progress`。
- 封存成功后才切换截止号、写入批次并刷新训练集；此后再提交本段读数
  一律以 `already_sealed` 拒收（`corrections` 也一样）。
- 封存失败（`simulate_failure: true` 的测试钩子，或组批异常）时：
  截止号、`/batches` 清单、`/stream` 的封存结果**全部保持原样**，
  本段重新开放补报/更正（`segment_reopened: true`），可重试。
- 对**已经成功**的截止号重发 `/seal`，原结果原样返回并加 `"replayed": true`，
  不会重复建批次；比当前截止号更早、且不是成功记录的截止号返回
  `cutoff_moved_backwards`。
- `POST /admin/reset` 默认**保留**已封存读数与批次，只清空模型/训练状态，
  因此已封存批次可以重新 `/claim`、`/submit`（`applied=false`、`update_step=null`）。
  需要清空整个缓冲区时用 `{"drop_stream": true}`。

### 状态一览

| `status` | 含义 |
|---|---|
| `accepted` / `rejected` | `/readings`：是否至少接收一条（逐条结果见 `accepted`/`rejected`） |
| `sealed` | 组批成功，返回 `batch_id`、`target_sample_numbers` |
| `advanced` | 无完整样本，只推进截止号 |
| `seal_failed` | 组批失败，截止号与批次清单不变，本段重新开放 |
| `seal_in_progress` | 已有封存在组批 |
| `seal_aborted` | 组批期间训练状态被重置 |

`/stream` 的 `pending_segment` 列出当前未封存的采样号，`seal_results` 按截止号
保留每次成功封存的完整结果（持久化于进程内，供重发与排障）。

---

## 6. 演示请求

**A 算得慢、B 领先两步 → A 的梯度作废并重算：**

```bash
curl -s -X POST localhost:8000/claim -H 'content-type: application/json' \
  -d '{"worker_id":"A","batch_id":"batch-000","delay_ms":300}'
curl -s -X POST localhost:8000/batches/batch-001/delay -H 'content-type: application/json' -d '{"delay_ms":0}'
# B 完成 batch-001、batch-002（版本 1、2）后再提交 A：
curl -s -X POST localhost:8000/submit -H 'content-type: application/json' \
  -d '{"worker_id":"A","job_id":"<A 的 job_id>"}'
# → {"status":"recompute_required","stale_steps":2, ...}
curl -s -X POST localhost:8000/claim -H 'content-type: application/json' \
  -d '{"worker_id":"A","batch_id":"batch-000","phase":"recompute"}'
```

完整可运行脚本：`demo/curl_examples.sh`（纯 curl）、`demo/demo.py`（含并发场景）、
`demo/two_workers.py`（两个独立进程各跑一个事件循环）。

**实测片段**（`demo/demo.py`）：

```
worker-B applied batch-001: step 1, computed at v0
worker-B applied batch-002: step 2, computed at v1
worker-A submit (stale by 2 -> recompute required)  status=recompute_required
worker-B during recompute: applied (step 3)       ← 重算期间允许的一步
worker-B second attempt: deferred (waiting_for_recompute)
recompute applied: computed_version=3, update_step=4
worker-B deferred job after recompute: applied (step 5, stale=1)
resubmit an already-applied job: already_applied, repeated=true, update_step=5
final: version=36, applied_batches=36/36, training_mse=0.0178
```

### 补传 / 封存演示

`demo/streaming_demo.py`（或 `demo/streaming_curl.sh`）演示：乱序补报 + 更正 →
封存建批 → 下一段跨上次截止号取滞后 → 无完整样本只推进截止号 → 失败封存回滚 →
已封存批次训练 → 重发成功截止号 → 重置后重新领取。实测片段：

```
segment 0..11 arrives out of order (5 and 9 late)   10 accepted
late reading 5 / correction for 5 / late reading 9  accepted
seal cutoff 11  -> sealed seal-000011, targets 3..11 (9 samples)
seal cutoff 12  (no complete sample) -> advanced, batch_id=null
segment 14..18 without sample 16 -> seal_failed, cutoff stays 13
back-fill 16 while re-opened -> accepted
retry seal cutoff 18 -> sealed seal-000018 (targets 16,17,18)
trained seal-000011: applied step 1
trained seal-000018: applied step 2
replay seal cutoff 18 -> original result, replayed=true
reading in a sealed segment -> rejected already_sealed
after /admin/reset -> seal-000011 claimable again (computed_version=0)
```

---

## 7. 测试与自测结果

```
$ pytest
48 passed
```

覆盖：数据集确定性、梯度与数值微分一致性、一步内陈旧接受、两步陈旧拒绝、
重算期间“一步额度 + 之后阻塞”、每批幂等、租约过期与重领、重算接管在途任务、
两工作器并发全流程收敛、API 各错误码（404/422）、模拟延迟触发重算；
以及补传封存：组批的滞后/缺失/历史不足判定、跨段取数、中心化、
乱序与更正、重复截止号重放、无样本只推进、成功/失败后的收数边界、
封存期间“段内暂停、段外照收、旧批照训”、并发封存拒绝、重置保留/清空。

并发压测（36 批随机打乱、两个 asyncio 工作器、随机 0–20 ms 延迟）实测：

```
version 36   mse 0.0178
stats {'claims': 41, 'submits': 47, 'applied_steps': 36, 'rejected_stale': 5,
       'deferred': 1, 'superseded': 5, 'recomputes_scheduled': 5,
       'recomputes_completed': 5}
batch lag histogram {1: 27, 2: 9}     # update_step − computed_version ∈ {1,2}
errors: NONE
```

校验项：36 批全部应用且各仅一次；`update_step` 恰为 1..36 的排列；无残留重算；
`version == 36`。训练 MSE 从初始 0.0338 降至 ~0.018（最小二乘最优约 0.0091，
SGD 单轮未完全收敛属预期）。

---

## 8. 设计取舍与未完成项

**取舍**

- **进程内状态**：训练状态保存在单进程内存中，Uvicorn 单进程运行。
  两个“CPU 工作器”是并发的 HTTP 客户端，而不是两个容器。
  这样协议语义清晰、可测试；横向扩展需要外置状态/分布式锁，未实现。
- `asyncio.Lock` 保护所有状态变更；模拟延迟与 NumPy 计算在锁外，
  因此单事件循环下两工作器可真正交错推进（压测已验证）。
- 「重算期间另一工作器可更新一步」实现为**全局额度 1**（而非每个工作器各一步），
  即重算窗口内模型最多前进 1 步，这也是“重算结果最多落后一步、必然可应用”的原因。
- 重算只能由工作器主动 `claim(phase="recompute")` 驱动（`auto` 模式会自动选择），
  没有后台自动重算线程；若无人认领，该批会保持待重算。
- **封存在锁外组批**：拿到读数快照后释放锁，期间新读数/领批/提交都可继续；
  提交时用 `_sealing` 状态对象做一致性校验，若期间发生 `/admin/reset` 则丢弃结果
  并返回 `seal_aborted`。段内读数在组批期间暂时拒收，是为了保证“封存时的读数
  集合 == 组批所用集合”，避免刚补报的样本静默漏批。
- **读数永久保留**：已封存读数仍作为后续段的滞后特征，因此不清除；内存随采样号
  增长，单进程场景可接受。`max_seal_span`（默认 100000）限制单次跨段跨度，
  防止误传超大截止号导致的长循环。
- `grouping_delay_ms` / `simulate_failure` 是显式的测试与演示钩子，
  而非隐藏行为。

**未完成 / 已知限制**

- 未集成 Docker 实机验证：本环境未安装 Docker，`docker compose up` 未实际执行；
  `Dockerfile`/`docker-compose.yml` 已做静态校验（YAML 可解析、路径与命令一致，
  `TRAIN_MAX_SEAL_SPAN` 已加入 compose 环境），并按同一 uvicorn 命令在本地跑通
  服务与全部演示。
- 无持久化（重启即重置）、无鉴权、无指标导出（Prometheus 等）。
- 单进程内存状态不支持多副本；工作器崩溃依赖 5 s 租约兜底，而非心跳续约。
- 封存批次在 `/model` 的 `training_mse` 中参与计算（内置样本 + 已封存流批次），
  但 `/predict` 的默认窗口仍取内置数据集末尾，不随补传读数更新；未实现
  “用最新封存读数预测”。
- 未实现早停/学习率调度；模型固定为 3 阶线性 AR。
- 未做封存批次与内置批次的来源级统计报表（仅 `source` 与 `seal` 元数据）。

---

## 9. 目录结构

```
app/
  data.py      内置数据生成与批切分
  stream.py    封存组批规则（滞后完整判定 / 跨段取数 / 中心化）
  model.py     NumPy 线性回归：MSE + 解析梯度
  trainer.py   有界陈旧度 / 重算状态机 / 幂等 / 领批租约 / 补传与封存
  main.py      FastAPI 路由与请求模型
tests/
  test_trainer.py  协议单元测试（13）
  test_stream.py   补传/封存单元测试（21）
  test_api.py      API 集成测试（14）
demo/
  demo.py             单进程双工作器完整演示
  two_workers.py      两个独立进程并发训练
  curl_examples.sh    纯 curl 演示
  streaming_demo.py   补传 / 跨段组批 / 失败回滚演示
  streaming_curl.sh   同上，纯 curl 版
Dockerfile / docker-compose.yml / requirements*.txt / pytest.ini
```
