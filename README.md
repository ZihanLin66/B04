# B04 三章合并完整程序

把原来的三个独立章节合并为**一个入口、一条命令、一张七列提交表**：

| 章节 | 原工程 | 本程序中的位置 | 产物 |
|---|---|---|---|
| 第 1 章 信号分选 | `team_name_code_v2`（MATLAB `run_test_submission` 的 Python 移植，7 个主阶段 + 自适应分组/节律复核/DTOA 分段/参数带纠错/CPI-PRI 细化/最终 B 关联） | `b04merge/sorting/` | `object_id`、`local_cluster_id`、A/B 航迹关联 |
| 第 2 章 型号识别 | `B04_PDW_engineering_v7` 的同站纯 BiGRU 对象级八分类（`object_station_neural/best_object_model.pt`） | `b04merge/type_recognition/` | 每个对象一个 `target_class`（R01–R08） |
| 第 3 章 工作模式识别 | `B04_state_portable_20261203`（R01–R08 规则链，输出 0=搜索/1=粗跟踪/2=精跟踪） | `b04merge/state_engine/` | 每个脉冲一个 `target_state` |

三章通过同一份 `pulse_id` 逐级传递：分选给出 `object_id` → 型号按对象填 `target_class` → 工作模式以 `object_id + target_class` 为输入填 `target_state`。

## 一、一键运行

在包根目录执行（Windows PowerShell）：

```powershell
python run_all.py `
  --a "D:\数据\初赛数据_A榜_A类传感器训练数据.csv" `
  --b "D:\数据\初赛数据_A榜_B类传感器训练数据.csv" `
  --output "D:\结果\full_run"
```

程序自动完成三章并把最终表写到 `D:\结果\full_run\pulse_predictions.csv`。

第 2 章需要 PyTorch。程序会按以下顺序自动寻找可 `import torch` 的解释器：

1. `--torch-python` 指定的路径；
2. 环境变量 `B04_TORCH_PYTHON`；
3. 当前解释器；
4. `D:\software\anaconda\envs\pytorch\python.exe`；
5. PATH 上的 `python`。

找不到时可用参数显式指定：

```powershell
python run_all.py --a A.csv --b B.csv --output out --torch-python "D:\software\anaconda\envs\pytorch\python.exe"
```

## 二、输入

| 文件 | 必需列 | 说明 |
|---|---|---|
| A 类 PDW CSV | `pulse_id, platform_id, toa, param1, param2, param3, doa, datetime, scenario_id, sensor_lontitude, sensor_latitude, sensor_height` | `toa` 微秒，`param1` MHz，`param2` μs，`param3` 原始幅度；也接受 `toa_s/rf_mhz/pw_us/pa_dbm` 规范列 |
| B 类航迹 CSV | `scenario_id, track_id, datetime, target_lontitude, target_latitude, target_height` | 逐秒航迹点；用于 A/B 关联 |

分选与工作模式只使用观测字段；`target_id/target_class/target_state` 即使存在也不参与预测（只用于离线评分）。

## 三、输出

```
<output>/
  pulse_predictions.csv      最终七列提交表（型号、状态均已填写）
  object_track_links.csv     A/B 航迹关联表
  summary.json               运行摘要（各章耗时、对象型号、校验结果）
  _stages/
    01_sorting/
      pulse_predictions.csv   分选结果（target_class/target_state 为空）
      object_track_links.csv
    02_type/
      cache/                  型号特征缓存（pulse_id/toa/platform/type_features）
      out/pulse_predictions.csv 已填 target_class
      out/object_predictions.csv、object_probabilities.npy、summary.json
    03_state/
      out/pulse_predictions_with_states.csv 已填 target_state
      out/object_*.log、object_*/...        每对象审计
```

最终列固定为并且顺序固定为：

```text
scenario_id,data_version,pulse_id,local_cluster_id,object_id,target_class,target_state
```

- `target_class`：R01–R08 之一，同一对象统一型号；
- `target_state`：只能是 `0`（搜索）、`1`（粗跟踪）、`2`（精跟踪），导出前会校验；
- `local_cluster_id`：分选按 `(场景, 接收平台, 对象)` 生成，与真实编号不等价，评分按可重标口径；
- `pulse_id` 覆盖原始 A 表全部脉冲，顺序与 A 表一致。

程序最后会流式校验：列名/列序、行数是否等于原始 A、`pulse_id` 是否唯一、型号是否合法、状态是否只含 0/1/2。

## 四、分阶段复用

已有分选结果时可跳过第 1 章：

```powershell
python run_all.py --a A.csv --b B.csv --output out `
  --sorting-csv "已有结果\pulse_predictions.csv"
```

中途失败后可从已完成章节继续（`_stages` 下的结果会被复用）：

```powershell
python run_all.py --a A.csv --b B.csv --output out --resume
```

其它参数：`--work` 指定中间目录，`--device auto|cuda|cpu` 控制第 2 章推理设备，`--batch-size` 控制批大小。

## 五、目录与代码映射

```
run_all.py                         唯一入口（CLI）
b04merge/
  orchestrator.py                  三章编排、环境探测、结果校验
  sorting/                         第 1 章：原 team_name_code_v2/src 全量代码
  type_recognition/
    norm.py                        型号模型的平台列表与归一化常量
    prepare_features.py            A CSV -> 归一化特征缓存（pandas）
    infer.py                       同站 BiGRU 对象级型号识别 + 回填（torch）
    model.py                       ObjectPulseBiGRU 定义
    pdw_features.py                95 维 PDW 编码
    sequences.py                   DTOA/序列工具
    model.pt                       同站对象模型权重（2.0 MB）
  state_engine/                    第 3 章：原 B04_state_portable_20261203
    run.py
    profiles.json
    engine/                        R01–R08 规则链全部模块
requirements.txt
README.md
```

三个章节的算法没有改写：第 1 章沿用原分选 `main.run`，第 2 章沿用原 `infer_test_object_station_neural` 的逐站切块/512 脉冲/站间按脉冲数加权融合，第 3 章直接调用原 `run.py`。编排层只做路径、环境、数据传递和校验。

## 六、环境

| 章节 | 依赖 |
|---|---|
| 1 信号分选 | Python 3.10+，numpy、pandas、scipy |
| 2 型号识别 | 上表 + torch（CPU 或 CUDA 均可） |
| 3 工作模式 | 同第 1 章 |

```powershell
python -m pip install -r requirements.txt
```

实测环境：Python 3.13.5；分析环境 numpy 2.1.3 / pandas 2.2.3 / scipy 1.15.3；PyTorch 环境 torch 2.10.0+cu128 / numpy 2.4.3（RTX 5060 Laptop，第 2 章走 CUDA）。第 1、3 章只用 CPU。

## 七、验证记录

### 7.1 60 秒训练子集端到端

- 输入：训练集前 60 s，1,953,649 脉冲；
- 结果：`pulse_predictions.csv` 1,953,649 行，七列齐全，状态仅 0/1/2；
- 与训练真值逐脉冲对比：型号准确率 **99.345%**，状态准确率 **97.342%**，型号+状态联合 **97.078%**；
- 该子集只有 60 s，分选把 11 个真实目标拆成 15 个对象（窗口过短导致过分割），因此对象/簇完整性低于全量；这是子集冒烟测试，不代表全量精度。

### 7.2 全量训练集（含真值评分）

- 输入：15,869,054 脉冲，11 个真实目标；
- 输出：15,869,054 行、11 个对象、44 个 `local_cluster_id`，型号全部正确；
- 逐脉冲指标：型号准确率 **99.9736%**（Macro-F1 99.9422%），状态准确率 **99.1414%**，簇/对象 V-measure **99.8843%**，四项联合 **99.0609%**，综合分 **99.7209%**；
- 端到端耗时 1250 s（分选 680 s，型号 97 s，工作模式 424 s，其余为导出与校验）。

### 7.3 全量测试集

- 输入：8,600,592 脉冲；
- 输出：11 个对象、42 个簇，七列齐全，状态仅 0/1/2；
- 11 个对象型号与已有最终结果逐一相同；与上一版测试提交逐脉冲对比：型号一致率 **99.9839%**，对象纯度/完整性 **99.98%**（差异来自上一版的人工 CPI 修正，属预期）；
- 端到端耗时 902 s（分选 494 s，型号 72 s，工作模式 310 s）。

全量运行结果与评分明细保存在工作区 `merged_runs/`（不随程序包分发）。

## 八、设计约定与注意

1. **工作状态只有三种**：0=搜索、1=粗跟踪、2=精跟踪；禁止 -1、“待定/未知”。程序在最终导出前强制校验。
2. **型号是对象级**：同一 `object_id` 的所有脉冲使用同一 `target_class`；第 3 章 strict 口径要求该对象型号唯一。
3. **不读取真值**：三章均不使用 `target_id/target_class/target_state` 作为输入特征或判决依据。
4. **ID 可重标**：`object_id`、`local_cluster_id` 的具体数值无竞赛含义，评分按分组一致性（purity/completeness/V-measure）计算。
5. **第 2 章的平台假设**：模型训练于 103001/103002/104001/104002 四个接收平台；输入出现其它平台会显式报错，不会静默错配。
6. **临时文件**：为兼容受限文件系统，分选导出直接写目标文件，不再使用系统临时目录。
