"""
智能请假审批 Agent —— 项目2 核心
==================================
一个能"自己分步干活"的 Agent：收到一句请假申请后，它会
  第1步  解析申请  → 从自然语言抽出结构化字段（请假类型/起止/天数/是否有证明…）
  第2步  检索制度  → 从公司请假制度里检索相关条款
  第3步  合规判定  → 对照"申请 + 制度"，判断 批准 / 需补材料 / 驳回，并给出理由
  第4步  生成回复  → 输出给员工看的最终审批意见

技术点（对应你简历）：LLM 结构化输出 + RAG 检索 + 多步 Agent 编排 + 工具式检索。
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
    _collection.delete(ids=_collection.get()["ids"]) if _collection.count() else None
    with open(POLICY_DOC, encoding="utf-8") as f:
        text = f.read()
    chunks = split_text(text)
    _collection.add(
        ids=[f"c{i}" for i in range(len(chunks))],
        documents=chunks,
    )


# ---------- 第1步：解析申请 ----------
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


# ---------- 第2步：检索制度 ----------
def retrieve_policy(leave_type: str, top_k: int = 4) -> list:
    """根据请假类型检索相关制度条款（RAG 检索）。"""
    query = f"{leave_type} 请假 规定 需要 证明 审批" if leave_type else "请假 规定"
    res = _collection.query(query_texts=[query], n_results=top_k)
    return res["documents"][0]


# ---------- 第3步：合规判定（Agent 核心推理） ----------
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


# ---------- 第4步：生成回复 ----------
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


# ---------- 编排入口 ----------
class LeaveAgent:
    """把四步串成一个 Agent，run() 返回每一步的中间结果，方便界面可视化。"""

    def __init__(self):
        build_index()

    def run(self, application_text: str) -> dict:
        steps = {}
        application = extract_application(application_text)
        steps["application"] = application

        clauses = retrieve_policy(application.get("leave_type", ""))
        steps["clauses"] = clauses

        judgement = judge_compliance(application, clauses)
        steps["judgement"] = judgement

        reply = compose_reply(judgement, application)
        steps["reply"] = reply
        return steps


if __name__ == "__main__":
    a = LeaveAgent()
    demo = "我是张三，想请病假3天，从下周一（2026-08-17）到下周三，感冒发烧去医院看了，有病历。"
    out = a.run(demo)
    print(json.dumps(out, ensure_ascii=False, indent=2))
