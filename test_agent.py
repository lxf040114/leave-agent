"""端到端验证 Agent：三个典型用例。"""

from agent import LeaveAgent

CASES = [
    ("合规·病假带证明", "我是张三，想请病假3天，从下周一（2026-08-17）到下周三，感冒发烧去医院看了，有病历。"),
    ("缺材料·病假无证明", "我是李四，明天开始请病假2天，身体不舒服。"),
    ("事假·说明事由", "我是王五，下周五（2026-08-21）想请事假1天，家里有点急事要处理。"),
]

if __name__ == "__main__":
    agent = LeaveAgent()
    for name, text in CASES:
        print("=" * 60)
        print(f"用例：{name}")
        print(f"申请：{text}")
        out = agent.run(text)
        app = out["application"]
        judge = out["judgement"]
        print(f"  解析 → 类型={app.get('leave_type')} 天数={app.get('days')} 有证明={app.get('has_medical_proof')}")
        print(f"  检索到 {len(out['clauses'])} 条制度条款")
        print(f"  判定 → decision={judge.get('decision')} reasons={judge.get('reasons')} missing={judge.get('missing')}")
        print(f"  回复 → {out['reply']}")
    print("=" * 60)
    print("ALL_DONE")
