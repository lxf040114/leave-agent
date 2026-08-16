# 智能请假审批 Agent（项目2）

🌐 **在线 Demo**：https://leave-agent-k3kp9aphepy6qzbeawwwxk.streamlit.app/

一个会"自己分步干活"的 LLM Agent：收到一句自然语言请假申请后，通过 **Function Calling（函数调用）**
让大模型**自主决定**调用哪些工具、以什么顺序、传什么参数，完成
**解析申请 → 检索公司制度 → 合规判定 → 生成审批意见**，并输出结构化审批结论。

> 这是简历项目2，区别于项目1（文档问答助手）：项目1 是"人问机答"的 RAG，
> 本项目是"机主动编排多步任务"的 Agent，演示 AI 应用岗最看重的**工作流自动化 + 工具调用**能力。

## ✨ 功能特性

- **真正的 Function Calling Agent**：不是写死的流水线——`extract_application` / `retrieve_policy` / `judge_compliance`
  三个工具交给大模型自主调度。模型会根据申请类型**自己判断要检索什么、查几次**（例如病假会分别查
  "医院证明要求"和"天数/薪资"），工具调用轨迹在界面中可视化。
- **多步 Agent 编排**：代码只负责跑"模型调用工具 → 执行工具 → 结果喂回"的循环，直到模型给出最终意见
- **自然语言解析**：把口语化申请抽成结构化字段（类型/起止/天数/是否带证明）
- **RAG 制度检索**：从公司请假制度中检索与本次请假相关的条款（工具可被多次调用）
- **合规判定推理**：对照"申请 + 制度"给出 批准 / 需补材料 / 驳回 及理由
- **结构化 JSON 输出**：每步均用 `response_format=json_object` 强制 JSON
- **可视化界面**：Streamlit 展示 Agent 四步执行过程 + 🛠️ 工具调用轨迹

## 🧱 技术栈

| 能力 | 技术 |
|---|---|
| 大模型 | DeepSeek API（OpenAI 兼容，`tools` / `tool_calls` 实现 Function Calling） |
| 向量检索 | Chroma（本地持久化）+ 默认 embedding 模型 |
| 结构化输出 | `response_format={"type":"json_object"}` |
| 界面 | Streamlit |
| 语言 | Python 3.13 |

## 📁 项目结构

```
leave_agent/
├── agent.py            # 核心：Function Calling Agent（工具定义 + 工具调用循环 + 兜底）
├── app.py              # Streamlit 界面（四步过程 + 工具调用轨迹可视化）
├── test_agent.py       # 端到端验证脚本（3 个用例）
├── requirements.txt
├── .env.example        # 密钥模板（复制为 .env 后填 Key）
├── .gitignore
└── sample_docs/
    └── 示例-公司请假制度.txt   # 内置示例制度，开箱即用
```

## 🚀 快速开始

```bash
# 1) 建虚拟环境并装依赖
python -m venv .venv
.venv\Scripts\activate          # Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt

# 2) 配置密钥
copy .env.example .env         # 填入你的 DEEPSEEK_API_KEY

# 3) 启动
streamlit run app.py           # 打开 http://localhost:8501
```

> DeepSeek 新用户通常需先充值几元才能调用（免费额度常暂停），否则报 402。

## 🧪 命令行验证

```bash
.venv\Scripts\python test_agent.py
```

会跑三个用例：合规病假（带证明）/ 缺材料病假 / 事假，分别验证 批准 / 需补材料 / 批准 的判定逻辑。

## 🔍 核心流程（Function Calling 驱动）

```
申请文本
  │
  │  system prompt 告知模型工作流与可用工具
  ▼
模型自主决定调用工具（代码只跑循环，不写死顺序）：
  ├─🔧 extract_application(text)   → {applicant, leave_type, days, has_medical_proof, ...}
  ├─🔧 retrieve_policy(query)      → 从 Chroma 检索相关制度条款（模型可多次调用不同查询词）
  ├─🔧 judge_compliance()          → {decision, reasons, missing, citations}
  │       决策：approve / request_info / reject
  ▼
模型写出最终审批意见（自然语言）  ← 工具调用结束后由模型生成
```
> 关键区别：检索"查什么、查几次"由模型根据申请内容自行判断，而非硬编码。
> 极端情况下模型若未走工具，代码有兜底流水线保证界面仍有输出。

## 💡 简历亮点（可写进简历）

- 基于 LLM 的**多步 Agent 工作流 + Function Calling 工具调用**，自动处理请假审批，减少 HR 重复劳动
- 融合 **RAG 检索 + 结构化 JSON 输出 + 合规规则推理 + 自主工具调度**
- 本地可运行、界面可视化 Agent 决策过程与工具调用轨迹

## 🔧 后续可扩展

- 接入真实 HR 系统 / 企业微信，自动发审批结果
- 增加请假余额校验（连数据库）作为新的 Function Calling 工具
- 多轮追问补全缺失材料（让模型在 judge 后主动追问）
- 把 judge 也改为带证据引用的可解释判定，并加人工复核节点

## ⚠️ 说明

`.env` 含个人 API Key，已被 `.gitignore` 忽略，**请勿提交**。示例制度仅为演示，非真实公司规定。
