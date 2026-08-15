# 智能请假审批 Agent（项目2）

一个会"自己分步干活"的 LLM Agent：收到一句自然语言请假申请后，自动完成
**解析申请 → 检索公司制度 → 合规判定 → 生成审批意见** 四步，输出结构化审批结论。

> 这是简历项目2，区别于项目1（文档问答助手）：项目1 是"人问机答"的 RAG，
> 本项目是"机主动编排多步任务"的 Agent，演示 AI 应用岗最看重的**工作流自动化**能力。

## ✨ 功能特性

- **多步 Agent 编排**：不是单次问答，而是一个有四步流水线的 Agent
- **自然语言解析**：把口语化申请抽成结构化字段（类型/起止/天数/是否带证明）
- **RAG 制度检索**：从公司请假制度中检索与本次请假相关的条款
- **合规判定推理**：对照"申请 + 制度"给出 批准 / 需补材料 / 驳回 及理由
- **结构化 JSON 输出**：每步均用 `response_format=json_object` 强制 JSON
- **可视化界面**：Streamlit 展示 Agent 四步执行全过程

## 🧱 技术栈

| 能力 | 技术 |
|---|---|
| 大模型 | DeepSeek API（OpenAI 兼容） |
| 向量检索 | Chroma（本地持久化）+ 默认 embedding 模型 |
| 结构化输出 | `response_format={"type":"json_object"}` |
| 界面 | Streamlit |
| 语言 | Python 3.13 |

## 📁 项目结构

```
leave_agent/
├── agent.py            # 核心：四步 Agent 编排（解析/检索/判定/回复）
├── app.py              # Streamlit 界面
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

## 🔍 核心流程

```
申请文本
  │
  ├─① extract_application()  → {applicant, leave_type, days, has_medical_proof, ...}
  │
  ├─② retrieve_policy()       → 从 Chroma 检索相关制度条款（RAG）
  │
  ├─③ judge_compliance()      → {decision, reasons, missing, citations}
  │       决策：approve / request_info / reject
  │
  └─④ compose_reply()         → 给员工看的最终审批意见
```

## 💡 简历亮点（可写进简历）

- 基于 LLM 的**多步 Agent 工作流**，自动处理请假审批，减少 HR 重复劳动
- 融合 **RAG 检索 + 结构化 JSON 输出 + 合规规则推理**
- 本地可运行、界面可视化 Agent 决策过程

## 🔧 后续可扩展

- 接入真实 HR 系统 / 企业微信，自动发审批结果
- 把"检索制度"做成 Function Calling 工具，让模型自主决定何时查
- 增加请假余额校验（连数据库）
- 多轮追问补全缺失材料

## ⚠️ 说明

`.env` 含个人 API Key，已被 `.gitignore` 忽略，**请勿提交**。示例制度仅为演示，非真实公司规定。
