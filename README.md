# 🤖 ReAct Travel Agent

> **A zero-framework ReAct Agent in 228 lines of pure Python** — 手写 ReAct 推理循环，无 LangChain / LangGraph 依赖。

给定一个城市，Agent 会自主完成：**查询实时天气 → 根据天气推荐景点 → 自然语言总结**。

---

## ✨ Highlights

| Feature | Detail |
|---|---|
| Agent 范式 | **ReAct**（Thought → Action → Observation 闭环） |
| Framework | **None** — 228 行原生 Python |
| LLM | OpenAI 兼容接口（DeepSeek Flash / GPT / 国产模型皆可） |
| Tools | wttr.in（天气 JSON）+ Tavily Search（景点推荐） |
| Tool Parsing | 正则手写解析器，替代 SDK Function Calling |
| 可靠性 | max-5 步防死循环 · 30s 超时 · 6 种异常分支全覆盖 |

---

## 🧪 Benchmark Results

**50 城市跨洲实测**（中/英双语，覆盖亚/欧/美/大洋），使用 DeepSeek V4.1 Flash：

| Metric | Value |
|---|---|
| 端到端任务成功率 | **100.0%** (50/50) |
| 平均响应时间 | **6.14s** |
| P95 响应时间 | **7.8s** |
| 平均迭代步数 | **3 步**（天气 → 景点 → 总结，完美收敛） |
| 格式合规率 | **100.0%** |

> 完整数据见 [benchmark_result.json](./react-travel-agent/benchmark_result.json) | 简历摘要见 [benchmark_result.md](./react-travel-agent/benchmark_result.md)

---

## 🏗️ Architecture

```
┌─────────────┐     Thought      ┌──────────────┐
│   System    │ ──────────────▶  │              │
│   Prompt    │     Action       │  LLM Client  │
│ (强约束)     │ ◀──────────────  │  (OpenAI 兼容)│
└─────────────┘                  └──────┬───────┘
                                         │ Action 字符串
                                         ▼
                                  ┌────────────────┐
                                  │ 正则工具解析器    │  parse_action()
                                  │  + 字典路由分发   │  available_tools{}
                                  └────────┬───────┘
                                           │
                        ┌──────────────────┼──────────────────┐
                        ▼                                     ▼
                 ┌────────────┐                        ┌────────────┐
                 │ get_weather │                        │get_attraction│
                 │ wttr.in API │                        │ Tavily API  │
                 └──────┬─────┘                        └──────┬─────┘
                        │ Observation                        │ Observation
                        └──────────────┬─────────────────────┘
                                       ▼
                                   （回到 LLM 下一轮）
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install requests tavily-python openai
```

### 2. Configure API Keys

**方式 A：.env 文件（推荐）**
```bash
cp .env.example .env
# 编辑 .env，填入你的 Key
```

**方式 B：临时环境变量**
```bash
# LLM（DeepSeek Flash 为例）
export LLM_API_KEY="sk-xxx..."
export LLM_BASE_URL="https://api.deepseek.com"
export LLM_MODEL_ID="deepseek-chat"

# Tavily Search
export TAVILY_API_KEY="tvly-xxx..."
```

> `.env` 已在 `.gitignore` 中，不会被意外提交。

### 3. Run the Agent

```bash
python "first agent test.py"
```

输出示例：
```
[01/03] Thought: 查询北京当前天气
        Action: get_weather(city="北京")
        Observation: 北京当前天气：Sunny，气温-0摄氏度

[02/03] Thought: 根据晴天推荐景点
        Action: get_attraction(city="北京", weather="Sunny")
        Observation: 故宫、天坛、颐和园...

[03/03] Action: Finish[今天北京晴天，推荐故宫、天坛、颐和园等...]
```

### 4. Run Benchmark

```bash
python benchmark.py
```

---

## 📁 Project Structure

```
.
├── README.md                     # 项目说明（本文件）
├── .gitignore
├── .env.example                  # API Key 配置模板
└── react-travel-agent/
    ├── first agent test.py       # 主 Agent（ReAct 循环 + 2 工具 + 228 行）
    ├── benchmark.py              # 50 城市批量测试脚本
    ├── benchmark_result.json     # 完整实测数据（自动生成）
    └── benchmark_result.md       # 简历友好摘要（自动生成）
```

---

## 🔑 Why No Framework?

- **懂底层才会调上层**：手写一遍 ReAct 循环 + 正则工具解析器，就能看穿 LangChain Function Calling 背后的实现（`re.search + dict`），后续换框架时能精准改核心逻辑。
- **零依赖、可嵌入**：228 行就能跑起来的轻量 Agent，适合快速业务验证。
- **格式可控**：正则兜底截断 LLM 溢出的多组 Thought-Action，比 SDK 原生 Function Calling 更适合固定场景。

---

## 🛠️ Tech Stack

- **Python 3**（原生，无 Agent 框架依赖）
- **ReAct** — 手写推理循环
- **re (regex)** — LLM 输出解析 + 格式兜底
- **requests** — HTTP 客户端
- **OpenAI SDK** — 兼容接口封装
- **Tavily Python** — 语义搜索
- **wttr.in** — 天气 API

---

## 📄 License

MIT
