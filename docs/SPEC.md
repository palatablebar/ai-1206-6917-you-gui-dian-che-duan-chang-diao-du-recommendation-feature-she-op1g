# 契约与接口规范 (`tram_depot_feats`)

## 1. 联锁特征跨代契约 (`v1` / `v2` / `v3`)

| 版本 | 关键输入字段 | 转换规则 | 规范输出字段 |
|---|---|---|---|
| `v1` | `turnout_position` (`0/1/2`), `aspect_signal` (`R/Y/G`), `speed_limit_kph` | 映射离散位姿与信号严重度；缺失轴计差补 `0.0` | `position_code`, `aspect_severity`, `speed_bin`, `axle_balance_bin` |
| `v2` | `turnout_position` (`NORMAL/REVERSE/MID`), `aspect_signal` (`STOP/CAUTION/PROCEED/SHUNT`), `speed_band` | 按规范编码映射严重度并对齐速度分箱 | `position_code`, `aspect_severity`, `speed_bin`, `axle_balance_bin` |
| `v3` | 全量规范字段 + `shunt_mode` + `axle_counter_delta` + `config_hash` | 校验 `config_hash` 并直接执行分箱与归一化 | `position_code`, `aspect_severity`, `speed_bin`, `axle_balance_bin` |

## 2. 特征时间戳与车号规范

- 车号 `tram_id` 执行 NFKC 规范化与零宽字符清理，保留原始前导零字符串（如 `"0042"` 不转换为整数）。
- 决策时刻 `decision_ts` 与事件时刻 `event_ts` 统一解析为 UTC 时间戳，严格满足 `event_ts <= decision_ts`。
- 禁止传入特征聚合的未来标签字段：`future_on_time_rate`、`realized_punctuality_label`、`next_departure_delay_sec`、`post_dispatch_on_time`。

## 3. 信号断流三级兜底与 OOD 门限

- `L1_LIVE`：信号流在线、心跳延迟 `<= 90s` 且通过物理界限与马氏能量阈值检测（`ood_energy <= 16.0`）。
- `L2_NEIGHBOR`：实时流失效或超期时，读取同一 `config_hash` 下近邻股道在 `<= 600s` 内的有效缓存。
- `L3_BASELINE`：近邻缓存缺失或失效时，回退至 `configs/depot_baseline_stats.json` 中对应股道或 `DEFAULT` 段场历史基线。
- `OOD_REJECTED`：传感器读数出现非有限数、越界物理值或高能量偏离时触发显式拒判并记录原因。

## 4. 股道基线拟合与“借全场”策略 (`track_baseline_borrow`)

调度推荐使用按股道拟合的标准化车距 (`headway_sec`) 与限速 (`speed_limit_kph`)。训练记录先按 `event_ts <= fit_cutoff_ts` 因果截断，再按 `track_id` 分别维护 Welford 通道状态，并合并出全场池化状态 `Y`。

### 4.1 通道感知的借场权重

对通道 `c`、股道 `t`（本地有效样本数 `n_t,c`），位置融合权重为可信度收缩：

- 股道位置权重 `w_t = 1 - min(cap_c, κ_loc,c / (n_t,c + κ_loc,c))`，全场权重 `w_Y = 1 - w_t`；
- 融合均值 `μ_sel = w_t·μ_t + w_Y·μ_Y`；
- 尺度（方差）单独向全场收缩：`var_sel = (1 - b_var)·var_t + b_var·var_Y`，`b_var = κ_var,c / (n_t,c + κ_var,c)`，保证样本少、零方差股道仍有可用标准差。

策略由 `configs/tram_feature_policy.json` 的 `track_baseline` 段配置，默认值体现“怎样借”的判断：

| 通道 | 角色 | `κ_loc` | `yard_weight_cap` | 借场行为 |
|---|---|---:|---:|---|
| `headway_sec` | observational | 10 | 0.85 | n=2 时股道权重仅 1/6，主要借全场均值稳方差；样本增多后股道权重单调上升 |
| `dwell_sec` / `turnaround_sec` | observational | 10 | 0.85 | 同上 |
| `speed_limit_kph` | structural | 0 | 0.0 | 股道挂牌限速是契约属性（T-02=40、T-03=25），**位置完全保留股道自身值**，只借全场尺度；`yard_weight_cap=0` 硬顶防止把 25/40 的股道差冲淡成全场均值 ~40 |

每个股道的决策标签随帧返回：`TRACK_LOCAL`（`n >= min_track_samples` 且通道股道权重占优）、`YARD_SHRUNK`（样本不足，按可信度借场）、`YARD_FALLBACK`（该股道无记录，整体回退全场）；逐通道另有 `STRUCTURAL_PRESERVED` / `CREDIBILITY_SHRINK` / `TRACK_LOCAL` / `YARD_PRIOR_FALLBACK` 决策与全部权重。

### 4.2 因果截止与契约失效（防穿越）

- 快照 `TrackBaselineSnapshot` 携带 `fit_cutoff_iso` 与 `config_hash`。出帧选择器只接受 `fit_cutoff_epoch <= decision_epoch`（相等允许，与 `event_ts <= decision_ts` 一致）且 `config_hash == 当前激活契约` 的快照；晚于决策时点的快照标记 `FUTURE_CUTOFF` 并进入 `excluded_candidates`，**绝不用于出帧**。
- 同 hash 下选择截止时间最新（并列取注册序号最大）的快照。
- 契约 `upgrade` / `rollback` 提交成功后，hub 立即调用 `TrackBaselineRegistry.invalidate_for_contract_change(new_hash)`：所有绑定旧 `config_hash` 的训练快照移入失效墓碑并在 SQLite `baseline_snapshots` 表置 `INVALIDATED_CONTRACT`；此后出帧若无可用工件，接口返回 `409 NO_USABLE_BASELINE` 并携带全部排除原因，重新 `/api/baselines/fit`（自动盖新 hash）后即恢复出帧。

### 4.3 漂移评估沿用出帧选中的基线

`POST /api/drift/baseline-evaluate` 的每个用例携带 `/api/features/frame` 返回的完整帧（`frame.track_baseline`），评估器直接读取该帧选中快照的融合均值/方差，不重新拟合、不另选基线，并回显 `snapshot_id` 与 `reused_frame_selection=true`。

对实际窗口计算相对选中基线的有符号 z 偏移 `z = (mean_actual - μ_sel) / sqrt(var_sel + eps²)`：

- `z >= shift_alert_z`（默认 3.0）→ `BASELINE_SHIFT_ALERT_UP:<channel>`；
- `z <= -shift_alert_z` → `BASELINE_SHIFT_ALERT_DOWN:<channel>`；
- 超过 `shift_warn_z`（默认 2.0）给 WARN；
- 窗口样本数 `< drift_min_samples` 给 `INSUFFICIENT_DATA`。

因此即使实际窗口自身分布恒定（如整窗恒为 460 或恒为 170），相对基线向任一方向的大幅偏移都会告警；稳定窗口（z≈0）不误报。提供 `reference_values` 时同时复用 `tram_drift_probe` 的 PSI 评估。

### 4.4 同一批回放核对

`sample_data/track_baseline_replay.json` 是唯一回放批次，包含：27 条训练记录（T-01..T-05 各 2 条、T-06 仅 1 条、T-07 有 16 条）、一个截止晚于决策时点的 `replay_future_cutoff` 陷阱快照（含 T-03 限速 15 的“未来”记录）、5 个帧用例、4 个漂移用例（稳定 / 恒值上偏 / 恒值下偏 / 驻留上偏）与契约换版场景。核对入口：

```bash
# 进程内起真实 HTTP 服务并按批次核对（72 项断言）
PYTHONPATH=src python3 -m tram_depot_feats.cli replay
# 或独立脚本（默认自建隔离服务；--base-url 可核对已运行服务）
python3 scripts/verify_replay.py --quiet
python3 scripts/verify_replay.py --base-url http://127.0.0.1:8000
```

`tests/test_track_baseline_replay.py` 用同一批次分别经真实 HTTP 与 hub 客户端核对接口返回的特征帧和告警。

## 5. HTTP API 端点

- `GET /healthz`：健康探针与当前激活契约版本摘要。
- `GET /api/contract/active`：查询当前激活契约版本、`config_hash` 与血缘 DAG。
- `POST /api/contract/upgrade`：携带 `expected_version` 升级契约并广播失效下游缓存。
- `POST /api/contract/rollback`：携带 `expected_version` 回切至指定历史版本。
- `POST /api/features/frame`：组装单趟电车调度特征帧（含 `track_baseline` 选中基线与逐通道借场决策，`welford` 标准化改用选中的股道融合模型）。
- `POST /api/features/batch`：对多趟电车变长序列执行掩码隔离动态拼批组装。
- `POST /api/stats/welford/fit`：按指定截止时间戳拟合历史 Welford 统计量（同时注册为股道基线快照）。
- `GET /api/baselines`：列出全部 ACTIVE / INVALIDATED 股道基线快照与借场策略。
- `POST /api/baselines/fit`：按 `records` + `fit_cutoff_ts` 拟合按股道/全场基线并注册到当前契约 hash。
- `POST /api/baselines/select`：按 `track_id` + `decision_ts` 预览出帧将选中的基线与排除原因。
- `POST /api/drift/evaluate`：运行离线 PSI 漂移与断流率评估。
- `POST /api/drift/baseline-evaluate`：携带帧响应，沿出帧选中基线做双向大幅偏移告警（+可选 PSI）。
- `GET /api/audit/ledger`：查询哈希链台账与完整性校验结果。
- `POST /api/audit/export`：原子 `os.replace` 导出台账 JSON 快照。
