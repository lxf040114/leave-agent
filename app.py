"""
智能请假审批 Agent —— Streamlit 界面
提交一句请假申请，看 Agent 四步执行过程与最终审批意见。
"""

import json
import os
import streamlit as st

# Streamlit Cloud 部署：从 Secrets 读取 API Key，兼容本地 .env/环境变量
if "DEEPSEEK_API_KEY" not in os.environ:
    try:
        _k = st.secrets.get("DEEPSEEK_API_KEY")
        if _k:
            os.environ["DEEPSEEK_API_KEY"] = _k
    except Exception:
        pass

from agent import LeaveAgent

st.set_page_config(page_title="智能请假审批 Agent", page_icon="🏢")
st.title("🏢 智能请假审批 Agent")
st.caption("提交请假申请 → Agent 通过 Function Calling 自主调度工具（解析 / 检索 / 判定）→ 生成审批意见")

EXAMPLES = {
    "合规·病假带证明": "我是张三，想请病假3天，从下周一（2026-08-17）到下周三，感冒发烧去医院看了，有病历。",
    "缺材料·病假无证明": "我是李四，明天开始请病假2天，身体不舒服。",
    "事假·说明事由": "我是王五，下周五（2026-08-21）想请事假1天，家里有点急事要处理。",
}

# 初始化 Agent（首次会建向量库）
@st.cache_resource
def get_agent():
    return LeaveAgent()

agent = get_agent()

with st.sidebar:
    st.header("📋 示例申请")
    for label, txt in EXAMPLES.items():
        if st.button(label):
            st.session_state["text"] = txt
    st.divider()
    st.markdown("这是项目2：一个会自己分步干活的 Agent，区别于项目1 的文档问答。")

text = st.text_area(
    "✍️ 输入请假申请（自然语言）",
    value=st.session_state.get("text", ""),
    height=120,
    placeholder="例如：我是张三，想请病假3天，从下周一到医院看了有病历。",
)

if st.button("🚀 提交审批", type="primary"):
    if not text.strip():
        st.warning("请先输入请假申请。")
    else:
        with st.spinner("Agent 正在处理…"):
            try:
                result = agent.run(text)
                st.session_state["result"] = result
            except Exception as e:
                st.error(f"执行出错：{e}")

result = st.session_state.get("result")
if result:
    app = result.get("application", {})
    clauses = result.get("clauses", [])
    judge = result.get("judgement", {})
    reply = result.get("reply", "")

    # —— 新增：展示 Agent 自主 Function Calling 的工具调用轨迹 ——
    trace = result.get("trace", [])
    if trace:
        with st.expander("🛠️ Agent 自主调用的工具（Function Calling 轨迹）", expanded=True):
            for i, t in enumerate(trace, 1):
                args = t.get("args", {})
                args_disp = "，".join(f"{k}=“{v}”" for k, v in args.items()) if args else "（无参数）"
                st.markdown(f"{i}. 调用 **`{t['name']}`**  →  {args_disp}")
        st.caption("上面的工具由大模型自己决定调用：它根据申请内容自主判断要检索什么、查几次，"
                   "而非写死的流水线。")

    # 第1步 解析
    with st.expander("① 解析申请（结构化字段）", expanded=True):
        st.json(app)

    # 第2步 检索
    with st.expander("② 检索到的相关制度条款", expanded=True):
        for i, c in enumerate(clauses, 1):
            st.markdown(f"{i}. {c}")

    # 第3步 判定
    with st.expander("③ 合规判定", expanded=True):
        decision = judge.get("decision")
        color = {"approve": "🟢", "request_info": "🟡", "reject": "🔴"}.get(decision, "⚪")
        st.markdown(f"**决定：{color} {decision}**")
        st.markdown("**理由：**")
        for r in judge.get("reasons", []):
            st.markdown(f"- {r}")
        if judge.get("missing"):
            st.markdown("**缺失/需补充：**")
            for m in judge["missing"]:
                st.markdown(f"- {m}")
        if judge.get("citations"):
            st.markdown("**引用制度：**")
            for c in judge["citations"]:
                st.caption(c)

    # 第4步 回复
    st.success("④ 最终审批意见")
    st.markdown(f"```\n{reply}\n```")
