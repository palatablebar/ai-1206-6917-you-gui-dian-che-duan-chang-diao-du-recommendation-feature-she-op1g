# 系统架构设计 (`tram_depot_feats`)

## 1. 背景与目标

有轨电车段场调度推荐系统在早晚高峰折返密集期需要实时组装股道联锁、折返间隔与车体运行特征，但在工程落地中面临四类核心风险：一是历史事件回溯时误混入决策时刻之后的未来事件或发车正点率结果字段；二是车载应答器与联锁终端存在 `v1`/`v2`/`v3` 多代报文混用；三是轨旁信号断流或传感异常导致实时流缺失或数值越界；四是调度策略升版或回滚后下游缓存未同步失效。本系统以零第三方依赖的 Python 3.11 标准库构建确定性特征装配与版本管理引擎。除既有八大子包外，新增 `track_baseline_borrow` 股道基线借场子包与 `replay_verify` 同批回放核对器，把“按股道拟合、少样本借全场但保留限速差、截止时间防穿越、换版快照即失效、沿选中基线双向漂移告警”固化为可回放的服务不变量。

## 2. 模块划分与依赖拓扑

系统采用严格单向有向无环图（DAG）组织 9 个独立功能子包，并由顶层协调器 `feature_hub.py` 与 SQLite WAL 存储层 `wal_store.py` 串联：

1. `depot_stream_guard`：无跨模块依赖，负责车号规范化（NFKC、去零宽字符、保留前导零）、空值哨兵替换及 `event_ts <= decision_ts` 因果截断。
2. `turnout_schema_bridge`：无跨模块依赖，负责道岔与股道联锁特征跨代桥接、速度分箱与基于 `config_hash` 的转换缓存。
3. `headway_welford_stat`：无跨模块依赖，使用单趟 Welford 算法仅对历史截止窗内样本拟合统计量，并提供零方差防除零标准化。
4. `signal_outage_mux`：无跨模块依赖，执行物理域与马氏能量 OOD 拒判，并按实时流、近邻股道缓存、段场历史基线三级策略兜底。
5. `tram_batch_packer`：无跨模块依赖，构造显式掩码对齐变长特征序列，确保填充哨兵不渗入池化与投影计算。
6. `tram_contract_vault`：依赖 `wal_store` 与下游缓存接口（`turnout_schema_bridge`、`signal_outage_mux`、`depot_feat_audit`），执行 DAG 环路检查、乐观锁升版/回切与 `config_hash` 广播失效。
7. `depot_feat_audit`：无跨模块依赖，维护 SHA-256 哈希链审计台账与同目录临时文件原子替换导出。
8. `tram_drift_probe`：无跨模块依赖，负责特征 PSI 漂移、断流率与空桶/零正例场景下的安全离线评测。
9. `track_baseline_borrow`：依赖 `headway_welford_stat` 的 Welford 状态与 `tram_drift_probe` 的 PSI，按股道拟合 + 全场池化，执行通道感知可信度收缩（观测通道借位置、`speed_limit_kph` 结构通道保股道值只借尺度）、`fit_cutoff <= decision_ts` 因果选择、`config_hash` 契约绑定与换版立即失效，并提供沿出帧选中基线的有符号双向偏移告警。`replay_verify.py` 是跨模块的同批回放核对器，经 HTTP/ Hub 双客户端驱动 `sample_data/track_baseline_replay.json`。

## 3. 核心算法与不变量

- **因果截断与哨兵隔离**：事件时间戳统一转换为 UTC 秒后过滤 `event_ts <= decision_ts`，任何未来时间戳及 `future_on_time_rate`、`realized_punctuality_label` 等结果字段在聚合前强制剥离；`-999`、`N/A` 等哨兵转换为 `None` 而不参与均值计算。
- **股道基线因果选择与借场不冲淡限速差**：训练快照按 `fit_cutoff_ts` 拟合，选择器仅放行 `fit_cutoff_epoch <= decision_epoch` 且 `config_hash` 匹配当前契约的快照，未来截止快照进入排除台账；稀疏股道对车距等观测通道按 `n/(n+κ)` 可信度向全场收缩位置与尺度，而 `speed_limit_kph` 作为结构通道以 `κ_loc=0、yard_weight_cap=0` 完整保留股道挂牌限速，只借用全场方差稳定标准化分母。契约换版/回切后注册表与 SQLite `baseline_snapshots` 中的旧快照立即置失效。
- **漂移沿出帧基线双向告警**：漂移评估直接消费帧响应中的 `track_baseline` 选中融合统计（同一 `snapshot_id`），以有符号 z 偏移区分 `ALERT_UP`/`ALERT_DOWN`，恒定分布窗口的单向大幅平移同样触发；同一回放批次同时核对接口帧与告警。
- **单趟 Welford 数值稳定性**：采用增量差值更新 `M2`，避免大常数偏置下的灾难性相消；标准差低于阈值时直接输出 `0.0` 并记录零方差诊断标志。
- **批不变性动态掩码**：批打包器在张量填充槽写入极端哨兵值并配合二值掩码，池化与线性投影仅对掩码有效位求和与归一化，保证单条计算与动态拼批最大误差 `< 1e-6`。

## 4. 存储并发与缓存一致性

契约状态持久化于 SQLite WAL 模式。每次升版或回滚均在 `BEGIN IMMEDIATE` 事务中校验 `expected_version == active_version`，拦截并发陈旧提交。提交成功后生成新的 `config_hash`（回滚亦生成区分代次的哈希），同步触发 `turnout_schema_bridge`、`signal_outage_mux` 与 `depot_feat_audit` 清理旧缓存。

## 5. 运维接口与离线评测

系统提供标准 CLI（`demo`、`degraded`、`assemble`、`contract`、`drift`、`replay`、`serve`）与 `ThreadingHTTPServer` HTTP JSON 接口，默认容器暴露 `8000` 端口并映射宿主机 `19417` 端口。离线评测探针在空分桶、常数列及全负样本下均返回有限数值，避免上线前评估链路中断。`replay` 命令与 `scripts/verify_replay.py` 以 `sample_data/track_baseline_replay.json` 为同一批回放，经真实 HTTP 核对 `/api/features/frame` 的股道基线帧与 `/api/drift/baseline-evaluate` 的双向告警，并覆盖契约换版后旧快照立即失效与重拟合恢复。
