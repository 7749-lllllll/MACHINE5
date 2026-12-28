# MACHINE5_TaskB_1

参照 `LYWDYX923616/MACHINE5` 项目结构组织的实验五任务B第一次项目（seed=17）。

## 目录

```text
.
├── main.py                 # 一键运行入口
├── requirements.txt
├── CHANGELOG.md
├── data/raw/               # FD001—FD004原始TXT数据
├── src/
│   ├── config.py           # 路径、窗口、模型和随机种子
│   ├── data_loader.py      # 数据读取
│   ├── preprocess.py       # 工况划分、归一化和窗口构建
│   ├── model.py            # 模型训练、预测与指标
│   ├── train.py            # 两轮对照中的第一次实验
│   └── evaluate.py         # 汇总指标并生成报告
├── outputs/                # 指标、逐台预测和诊断JSON
├── logs/                   # 过程日志和幻觉识别单占位
└── reports/                # 自动生成的任务B报告
```

## 运行

```bash
pip install -r requirements.txt
python main.py
```

## 实验内容

- B1：FD004全局归一化全传感器 vs 按工况归一化全传感器。
- B2：按工况归一化下，全传感器、HPC假设子集、Fan假设子集、合并假设子集。
- 参照：FD001全局归一化全传感器。
- 测试评分仅使用每台发动机最后一个运行循环及对应RUL真值。
- HPC/Fan子集是文献假设，不是部件标签，也不构成故障归因验证。

详细结果见 `reports/task_b_report.md` 和 `outputs/task_b_metrics.json`。
