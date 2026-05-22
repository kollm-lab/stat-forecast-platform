# 多维统计预测与数值模拟可视化平台

基于 Python Flask + ECharts + 统计学算法的多维统计预测与数值模拟可视化平台，集成三种预测模型、蒙特卡洛模拟，以及多智能体协作系统。

## 功能模块

### 数据处理
- CSV 文件上传与解析
- 手动 JSON 数据录入
- 自动数据清洗（去重、缺失值填充）
- 特征标准化与训练/测试集划分

### 统计模型
- **线性回归** — 基于 sklearn LinearRegression
- **决策树** — 基于 sklearn DecisionTreeRegressor，支持 max_depth、min_samples_split 参数调节
- **LSTM 神经网络** — 基于 TensorFlow Keras，支持 lookback、units、epochs、batch_size 参数调节

### 数值模拟
- **蒙特卡洛模拟** — 基于模型残差分布进行随机采样
- 输出预测区间（可配置置信水平）与概率分布

### 数据可视化
- ECharts 预测曲线（含置信区间）
- 误差分析柱状图
- 概率分布图（直方图 + 渐变色）

### 多智能体协作
- **OrchestratorAgent** — 主 Agent，任务调度与分发
- **ModelAgent** — 模型训练、预测、模拟调度
- **VizAgent** — 图表数据格式化
- **TestAgent** — 精度验证（MSE、MAE、RMSE、R²）
- **DocAgent** — Markdown 运行报告生成

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动服务

```bash
python app.py
```

### 3. 打开浏览器

访问 `http://localhost:5000`

### 4. 使用流程

1. **数据输入** Tab → 上传 CSV 文件或点击"生成演示数据"
2. **模型训练** Tab → 勾选模型、调整超参数 → 点击"开始训练"
3. **数值模拟** Tab → 设置蒙特卡洛参数 → 点击"运行模拟"
4. **结果可视化** Tab → 查看预测曲线、误差分析、概率分布和 Agent 状态

## 项目结构

```
├── app.py                  # Flask 主应用 + API 端点
├── requirements.txt        # Python 依赖
├── README.md
├── agents/
│   ├── orchestrator.py     # 主 Agent
│   ├── model_agent.py      # 模型子 Agent
│   ├── viz_agent.py        # 可视化子 Agent
│   ├── test_agent.py       # 测试子 Agent
│   └── doc_agent.py        # 文档子 Agent
├── models/
│   ├── linear_regression.py
│   ├── decision_tree.py
│   └── lstm.py
├── simulation/
│   └── monte_carlo.py      # 蒙特卡洛模拟
├── data/
│   └── processor.py        # 数据清洗与预处理
├── utils/
│   └── helpers.py          # 工具函数
├── static/
│   ├── css/style.css
│   └── js/main.js
└── templates/
    └── index.html
```

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/upload` | CSV 文件上传 |
| POST | `/api/data/manual` | 手动数据录入 |
| POST | `/api/data/prepare` | 数据预处理（特征标准化、划分数据集） |
| POST | `/api/train` | 训练模型 + 蒙特卡洛模拟 |
| POST | `/api/simulate` | 单独运行蒙特卡洛模拟 |
| POST | `/api/demo` | 生成演示数据 |
| GET | `/api/status` | Agent 工作状态 |
| GET | `/api/results` | 完整结果 |
