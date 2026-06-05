# nextAttention — 预测驱动的对话记忆系统

一种双智能体 LLM 框架，使用**预测作为触发器**实现自适应对话摘要。

> **📄 论文:** [预测驱动的对话记忆：一种自适应对话摘要的双智能体框架](https://zenodo.org/records/20553586) — Zenodo

## 概述

NextAttention 使用两个协作智能体：

- **Agent A（对话智能体）** — 处理用户对话，使用对话摘要 + 近期历史作为上下文，流式生成回复。
- **Agent B（预测与记忆智能体）** — 在每次助手回复后，从 **3 个不同角度**预测用户的下一句话。当用户实际消息与所有预测偏离时，触发针对性的摘要重新生成；当预测匹配时，进行轻量级增量更新。

这种预测驱动的门控机制在连贯对话中减少了不必要的 LLM 调用，同时在话题转移时确保及时刷新记忆。

### 交互流程

![架构图](https://raw.githubusercontent.com/TankTangAI/NextAttention/master/docs/images/fig1.png)

```
用户: U_t
  → Agent B（比对）: 将预测与实际 U_t 进行比对
    → 相似   → 轻量级摘要更新（最近 2 轮）
    → 不相似 → 深度摘要重新生成（最近 10 轮，分歧感知提示词）
  → Agent A: 流式生成回复 R_t（上下文：摘要 + 历史）
  → Agent B（预测）: 从 3 个角度预测下一条消息 U_{t+1}
用户: U_{t+1} ...
```

## 快速开始

### 环境要求

- Python >= 3.10
- 一个 LLM API 密钥（OpenAI、DeepSeek 或本地 Ollama 实例）

### 安装

```bash
git clone <repo-url>
cd NextAttention
pip install -r requirements.txt
cp .env.example .env
# 编辑 .env，填入你的 API 密钥和偏好的模型
```

### 运行 CLI 界面

```bash
python -m src.main              # 新对话
python -m src.main -c 3         # 继续对话 #3
python -m src.main -v           # 详细模式：显示所有 LLM 提示词和回复
```

### 运行 Web 界面

```bash
python -m src.main --web              # 启动 http://localhost:8000
python -m src.main --web -p 3000     # 自定义端口
```

## 配置说明

所有设置在 `.env` 中（从 `.env.example` 复制）：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `LLM_BACKEND` | `openai` | 可选 `openai`、`deepseek` 或 `ollama` |
| `OPENAI_API_KEY` | — | OpenAI API 密钥 |
| `OPENAI_MODEL` | `gpt-4o-mini` | 默认 OpenAI 模型 |
| `DEEPSEEK_API_KEY` | — | DeepSeek API 密钥 |
| `DEEPSEEK_MODEL` | `deepseek-chat` | DeepSeek 模型 |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama 服务器地址 |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Ollama 模型名称 |
| `AGENT_A_MODEL` | （自动） | 覆盖 Agent A 模型 |
| `AGENT_B_MODEL` | （自动） | 覆盖 Agent B 模型 |
| `MAX_HISTORY_MESSAGES` | `20` | Agent A 的历史上下文长度 |

Agent A 和 Agent B 可以独立使用**不同模型**（例如：对话用强模型，预测用便宜模型）。

## 项目结构

```
NextAttention/
├── src/
│   ├── main.py              # 入口（CLI 和 Web）
│   ├── config.py            # 环境配置
│   ├── agent_a.py           # 对话智能体（流式回复）
│   ├── agent_b.py           # 预测与摘要智能体（3 角度）
│   ├── debug.py             # LLM 调用的调试日志
│   ├── api.py               # FastAPI 后端（REST + SSE 流式）
│   ├── db/
│   │   ├── models.py        # SQLAlchemy ORM（conversation, message, prediction, summary）
│   │   └── repository.py    # 数据访问层
│   ├── llm/
│   │   ├── base.py          # LLM 后端抽象接口
│   │   ├── openai_backend.py
│   │   ├── deepseek_backend.py
│   │   └── ollama_backend.py
│   └── ui/
│       ├── app.py           # 终端界面（rich + prompt_toolkit）
│       ├── renderer.py      # Markdown 渲染、面板组件
│       └── web/
│           └── index.html   # Web 聊天界面（三栏布局）
├── requirements.txt
├── pyproject.toml
└── .env.example
```

## 数据库结构

SQLite 数据库文件 `conversations.db`：

| 表名 | 关键字段 |
|------|---------|
| `conversation` | id, title, created_at |
| `message` | id, conversation_id, role（user/assistant）, content |
| `prediction` | id, conversation_id, predicted_content（3 条预测的 JSON 数组）, actual_content, similarity_result, llm_reason |
| `summary` | id, conversation_id, content, version（递增） |

## Web 界面

三栏布局，访问 `http://localhost:8000`：

| 左侧栏 | 中间 | 右侧栏 |
|--------|------|--------|
| 对话列表 | 聊天区域（流式 Markdown） | LLM 交互详情 |
| 新建对话按钮 | Agent B 预测结果 inline 展示 | 摘要（点击展开） |
| 消息数统计 | Enter 发送，Shift+Enter 换行 | 预测历史与比对结果 |

### API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/conversations` | 列出所有对话 |
| `POST` | `/api/conversations` | 创建新对话 |
| `GET` | `/api/conversations/{id}` | 对话详情：消息、预测、摘要 |
| `POST` | `/api/conversations/{id}/chat` | 发送消息，SSE 流式返回 |
| `GET` | `/api/conversations/{id}/summary` | 当前摘要 |

## CLI 内置命令

在终端界面内使用：

| 命令 | 功能 |
|------|------|
| `/summary` | 查看当前对话摘要 |
| `/list` | 列出所有历史对话 |
| `/new` | 开始新对话 |
| `/exit` | 退出 |

**输入快捷键**：
- `Enter` — 发送消息
- `Alt+Enter` — 插入换行

## 工作原理

### 多角度预测

Agent B 在每次助手回复后，通过单次 LLM 调用从 **3 个视角**预测用户下一句话：

1. **话题延续** — 用户自然地延续当前话题。
2. **批评性分歧** — 用户表达不同意见或转向相关方向。
3. **话题转换** — 用户引入一个全新的主题。

### 相似度判断

当用户实际消息到达时，Agent B 将所有 3 条预测加实际消息发送给 LLM：

- **任一预测匹配 → "相似"** — 轻量级摘要更新（最近 2 轮，4 条消息）。
- **全部预测未命中 → "不相似"** — 深度摘要重新生成（最近 10 轮，20 条消息），使用包含预测失败上下文的分歧感知提示词。

### 摘要策略

| 情况 | 历史范围 | 提示词 |
|------|---------|--------|
| 相似 | 最近 2 轮 | 标准更新：基于近期对话刷新摘要 |
| 不相似 | 最近 10 轮 | 分歧感知：包含预测与实际对比，分析转折点 |

## 许可证

MIT