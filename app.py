"""
智能请假审批 Agent —— Streamlit 界面
提交一句请假申请，看 Agent 四步执行过程与最终审批意见。
"""

import json
import streamlit as st
from agent import LeaveAgent

st.set_page_config(page_title="智能请假审批 Agent", page_icon="🏢")
st.title("🏢 智能请假审批 Agent")
st.caption("提交请假申请 → Agent 自动 解析 → 检索制度 → 合规判定 → 生成审批意见")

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
