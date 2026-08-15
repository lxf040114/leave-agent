"""
智能请假审批 Agent —— 项目2 核心（真正基于 Function Calling 的 Agent）
=====================================================================
与"写死四步"的版本不同，这一版把工具交给大模型自己调度：

  模型收到一句请假申请后，会自主决定【调用哪些工具、以什么顺序、传什么参数】：
    🔧 extract_application(text)  解析申请 → 抽出结构化字段
    🔧 retrieve_policy(query)     检索《公司请假制度》相关条款（RAG，可按需多次调用不同查询词）
    🔧 judge_compliance()         对照申请+制度做合规判定（批准 / 需补材料 / 驳回）

  代码只负责：定义工具、跑"模型调用工具 → 执行工具 → 把结果喂回模型"的循环，
  直到模型不再调用工具、直接写出给员工的审批意见。

对比上一个写死流水线的版本：检索什么、查几次，现在由模型自己判断——
这正是简历上"Agent / Function Calling / 工具调用"想表达的核心能力。
复用项目1 已验证的 DeepSeek 接口与 Chroma 向量库写法。
"""

import os
import re
import json
import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---------- 配置 ----------
CHROMA_DIR = "chroma_leave_db"
COLLECTION = "leave_policy"
POLICY_DOC = "sample_docs/示例-公司请假制度.txt"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # chromadb 默认本地 embedding，无需联网 Key

_client = chromadb.PersistentClient(path=CHROMA_DIR)
_collection = _client.get_or_create_collection(name=COLLECTION)


# ---------- 通用 LLM 调用 ----------
def _get_client() -> OpenAI:
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY，请复制 .env.example 为 .env 并填入密钥")
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


def _chat(messages: list, json_mode: bool = True) -> dict:
    """调用 DeepSeek，返回 dict。json_mode=True 时强制 JSON 输出。

    坑（项目1 踩过）：DeepSeek 开 json_object 时，prompt 里必须出现 "json" 这个词，
    否则报 400。这里做兜底：若整段消息都没 "json"，自动补一句。
    """
    client = _get_client()
    if json_mode:
        blob = " ".join(m.get("content", "") for m in messages).lower()
        if "json" not in blob:
            messages = messages + [{"role": "user", "content": "请以 json 格式输出。"}]
        kwargs = {
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
        }
    else:
        kwargs = {"model": "deepseek-chat", "messages": messages, "temperature": 0.3}
    resp = client.chat.completions.create(**kwargs)
    raw = resp.choices[0].message.content
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end != -1:
            return json.loads(raw[start : end + 1])
        raise


def _chat_tools(messages: list, tools: list):
    """带工具的调用，返回 SDK message（含 tool_calls），由调用方负责把结果喂回。"""
    client = _get_client()
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        temperature=0.3,
        tools=tools,
    )
    return resp.choices[0].message


def _msg_to_dict(msg):
    """把 SDK 返回的 message 转成可存回 messages 列表的 dict（保留 tool_calls）。"""
    d = {"role": msg.role, "content": msg.content or ""}
    if getattr(msg, "tool_calls", None):
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
    return d


# ---------- 文本切分（让检索更精准） ----------
def split_text(text: str, max_len: int = 160) -> list:
    """按换行/句号切分，过滤空行，控制每块长度。"""
    raw = re.split(r"[\n。；;]", text)
    chunks, buf = [], ""
    for piece in raw:
        piece = piece.strip()
        if not piece:
            continue
        if len(buf) + len(piece) <= max_len:
            buf = (buf + "，" + piece) if buf else piece
        else:
            if buf:
                chunks.append(buf)
            buf = piece
    if buf:
        chunks.append(buf)
    return chunks


def build_index(force: bool = False):
    """把公司请假制度切分后灌入向量库（只灌一次）。"""
    if not force and _collection.count() > 0:
        return
    if _collection.count():
        _collection.delete(ids=_collection.get()["ids"])
    with open(POLICY_DOC, encoding="utf-8") as f:
        text = f.read()
    chunks = split_text(text)
    _collection.add(
        ids=[f"c{i}" for i in range(len(chunks))],
        documents=chunks,
    )


# ---------- 工具实现（模型决定调用时，由本机代码真正执行） ----------
def extract_application(text: str) -> dict:
    """从自然语言申请中抽结构化字段。"""
    system = (
        "你是请假申请解析助手。从用户的请假申请文本中抽取关键信息，"
        "输出 json 对象，字段包括："
        "applicant(申请人,无则空串)、leave_type(请假类型,如 病假/事假/年假/婚假/产假)、"
        "start_date(开始日期,尽量写成 YYYY-MM-DD 或原文)、end_date(结束日期)、"
        "days(请假天数,数字)、reason(请假事由)、has_medical_proof(是否提及医院证明/病历,布尔)。"
        "只输出一个 json 对象，不要额外文字。"
    )
    user = f"【请假申请】\n{text}\n\n请以 json 格式输出抽取结果。"
    return _chat([{"role": "system", "content": system}, {"role": "user", "content": user}])


def retrieve_policy(query: str, top_k: int = 4) -> list:
    """根据【模型提供的查询词】检索相关制度条款（RAG 检索）。"""
    res = _collection.query(query_texts=[query], n_results=top_k)
    return res["documents"][0]


def judge_compliance(application: dict, clauses: list) -> dict:
    """对照申请与制度，给出 批准/需补材料/驳回 及理由。"""
    system = (
        "你是公司请假制度合规审核员。请严格依据【相关制度条款】审核【申请信息】。\n"
        "判定规则：\n"
        "1) 若申请满足制度要求 → decision 为 'approve'(批准)。\n"
        "2) 若申请缺少必要材料或信息(如病假未提证明、未说明日期) → decision 为 'request_info'(需补充材料)，"
        "并在 missing 列出缺什么。\n"
        "3) 若申请明显违反制度(如超期、不符合条件) → decision 为 'reject'(驳回)，并在 reasons 说明。\n"
        "必须输出 json：{\"decision\": \"approve|request_info|reject\", "
        "\"reasons\": [理由列表], \"missing\": [缺失项列表], \"citations\": [引用的制度原文片段]}。"
        "只输出一个 json 对象，不要额外文字。"
    )
    user = (
        f"【申请信息】\n{json.dumps(application, ensure_ascii=False, indent=2)}\n\n"
        f"【相关制度条款】\n" + "\n".join(f"- {c}" for c in clauses) +
        "\n\n请以 json 格式输出审核结论。"
    )
    return _chat([{"role": "system", "content": system}, {"role": "user", "content": user}])


def compose_reply(judgement: dict, application: dict) -> str:
    """把结构化判定转成给员工看的审批意见。"""
    decision = judgement.get("decision")
    reasons = judgement.get("reasons", [])
    missing = judgement.get("missing", [])
    name = application.get("applicant") or "同学"
    if decision == "approve":
        body = "✅ 审批通过。" + (" ".join(reasons) if reasons else "")
    elif decision == "request_info":
        body = "⏳ 需要补充材料后才能审批：" + ("；".join(missing) if missing else "信息不全")
        if reasons:
            body += "。说明：" + " ".join(reasons)
    else:
        body = "❌ 审批未通过。" + (" ".join(reasons) if reasons else "")
    return f"{name}，您好：\n{body}"


# ---------- 工具 schema：交给模型，让它决定何时调用 ----------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "extract_application",
            "description": (
                "从员工的原始请假申请文本中解析出结构化字段"
                "(applicant/leave_type/start_date/end_date/days/reason/has_medical_proof)。"
                "处理任何申请的第一步都必须调用本工具。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "员工的原始请假申请文本"}
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_policy",
            "description": (
                "根据查询词从《公司请假制度》向量库中检索相关条款原文。"
                "当需要确认某种请假类型的审批要求、所需材料、天数/薪资限制、提前申请时限、审批权限时调用；"
                "可按需多次调用不同查询词以覆盖不同方面（如病假可分两次查"
                "'病假 医院证明 病历 要求' 与 '病假 天数 薪资'）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索词，例如 '病假 需要 医院证明' 或 '事假 提前 申请 时限' 或 '年假 天数 限制'",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "judge_compliance",
            "description": (
                "对照已解析的申请信息与已检索到的制度条款做合规判定。"
                "必须在 extract_application 与（足够次数的）retrieve_policy 之后调用，"
                "返回 decision(approve/request_info/reject)、reasons、missing、citations。"
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

_SYSTEM_PROMPT = (
    "你是公司 HR 的「智能请假审批 Agent」。你可以通过调用工具来完成审批，"
    "请严格按照下面的工作流自主调度工具，不要跳过任何一步：\n"
    "1) 首先调用 extract_application 解析员工的请假申请，抽出结构化字段；\n"
    "2) 根据解析出的请假类型，主动调用 retrieve_policy 检索《公司请假制度》中相关的条款。"
    "你应当针对该类型的关键要求构造检索词，并可多次调用以覆盖不同方面"
    "（例如病假可分别查『病假 医院证明 病历 要求』『病假 天数 薪资』；"
    "事假可查『事假 提前申请 时限』『事假 审批权限』）。\n"
    "3) 拿到申请与制度后，调用 judge_compliance 做合规判定，得到 批准/需补材料/驳回 及理由；\n"
    "4) 最后，用中文写一段给员工看的审批意见（说明结论与理由，不要调用工具，直接回复）。\n"
    "注意：检索什么、查几次由你根据申请内容自行判断；所有判定必须严格依据检索到的制度原文，"
    "不要编造条款。最终回复使用中文。"
)


# ---------- 编排入口 ----------
class LeaveAgent:
    """真正的 Agent：模型自主决定调用哪些工具、顺序与参数；
    run() 返回每一步中间结果 + 工具调用轨迹 trace，方便界面可视化。"""

    def __init__(self):
        build_index()
        self.application = None
        self.clauses = []
        self.judgement = None
        self.trace = []
        self._raw_text = ""

    def _dispatch(self, name: str, args: dict):
        """执行模型选定的工具，并把结果记入 self，供后续工具/判定复用。"""
        if name == "extract_application":
            text = args.get("text") or self._raw_text
            self.application = extract_application(text)
            return self.application
        if name == "retrieve_policy":
            found = retrieve_policy(args.get("query", ""))
            self.clauses.extend(found)
            return {"retrieved_count": len(found), "clauses": found}
        if name == "judge_compliance":
            self.judgement = judge_compliance(self.application or {}, self.clauses)
            return self.judgement
        return {"error": f"未知工具: {name}"}

    def run(self, application_text: str) -> dict:
        self.application = None
        self.clauses = []
        self.judgement = None
        self.trace = []
        self._raw_text = application_text

        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"【员工提交的请假申请】\n{application_text}\n\n请按工作流处理。"},
        ]

        reply = ""
        # 工具调用循环：模型调用工具 → 本机执行 → 结果喂回 → 直到模型不再调用工具
        for _ in range(8):
            msg = _chat_tools(messages, tools=TOOLS)
            messages.append(_msg_to_dict(msg))
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    result = self._dispatch(name, args)
                    self.trace.append({"name": name, "args": args, "result": result})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
            else:
                reply = msg.content or ""
                break

        # 兜底：极少见情况下模型没走工具（如直接回复），退回写死流水线，保证界面有数据
        if self.application is None:
            self.application = extract_application(application_text)
            lt = self.application.get("leave_type", "")
            self.clauses = retrieve_policy(f"{lt} 请假 规定 需要 证明 审批" if lt else "请假 规定")
            self.judgement = judge_compliance(self.application, self.clauses)
            self.trace = [
                {"name": "extract_application", "args": {"text": "（自动兜底）"}, "result": self.application},
                {"name": "retrieve_policy", "args": {"query": lt or "请假 规定"}, "result": {"retrieved_count": len(self.clauses)}},
                {"name": "judge_compliance", "args": {}, "result": self.judgement},
            ]

        if not reply.strip() and self.judgement:
            reply = compose_reply(self.judgement, self.application or {})

        return {
            "application": self.application or {},
            "clauses": self.clauses,
            "judgement": self.judgement or {},
            "reply": reply,
            "trace": self.trace,
        }


if __name__ == "__main__":
    a = LeaveAgent()
    demo = "我是张三，想请病假3天，从下周一（2026-08-17）到下周三，感冒发烧去医院看了，有病历。"
    out = a.run(demo)
    print(json.dumps(out, ensure_ascii=False, indent=2))
