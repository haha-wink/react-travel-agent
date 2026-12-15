"""
benchmark.py - 对旅行助手 Agent 进行批量城市测试，产出量化指标。
用法：先配置下方 CONFIG 或环境变量，然后 `python benchmark.py`。
"""
import os, sys, re, time, json, statistics
from datetime import datetime

# ============================================================
# 配置区（二选一：直接改这里，或用环境变量覆盖）
# ============================================================
CONFIG = {
    "LLM_API_KEY":     os.getenv("LLM_API_KEY", ""),
    "LLM_BASE_URL":    os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
    "LLM_MODEL_ID":    os.getenv("LLM_MODEL_ID", "deepseek-chat"),
    "TAVILY_API_KEY":  os.getenv("TAVILY_API_KEY", ""),
    "MAX_STEPS":       5,
    "STEP_TIMEOUT":    30,
}

# ------------------------------------------------------------
# 50 个测试城市（覆盖亚洲/欧洲/美洲/大洋洲，中英文混合）
# ------------------------------------------------------------
CITIES = [
    # 中国 20
    "北京", "上海", "广州", "深圳", "成都", "杭州", "南京", "西安",
    "重庆", "武汉", "苏州", "长沙", "青岛", "厦门", "昆明", "三亚",
    "哈尔滨", "乌鲁木齐", "拉萨", "香港",
    # 亚洲 10
    "Tokyo", "Seoul", "Singapore", "Bangkok", "Dubai",
    "Mumbai", "Kyoto", "Osaka", "Taipei", "Hanoi",
    # 欧洲 10
    "Paris", "London", "Berlin", "Rome", "Madrid",
    "Amsterdam", "Vienna", "Prague", "Barcelona", "Istanbul",
    # 美洲 7
    "New York", "Los Angeles", "Chicago", "Toronto", "Mexico City",
    "Rio de Janeiro", "Buenos Aires",
    # 大洋洲 3
    "Sydney", "Melbourne", "Auckland",
]

# ------------------------------------------------------------
# 复制原 Agent 的核心组件（保持一致，不引入框架）
# ------------------------------------------------------------
AGENT_SYSTEM_PROMPT = """
你是严格遵守固定流程的旅行助手，输出格式绝对不能出错，禁止多余文字。
强制执行三步，禁止跳步、颠倒顺序：
1. 用户需求：查询城市天气+推荐景点
   第一步：必须调用 get_weather(city="城市名称")
2. 拿到Observation天气结果后
   第二步：调用 get_attraction(city="城市", weather="只提取天气核心文字，不带城市、多余标点")
3. 获取景点Observation结果后
   第三步：整合全部信息，使用 Action: Finish[完整自然语言总结回答]

# 固定输出模板，每次只输出这两行：
Thought: 简短说明下一步要执行什么工具
Action: 函数名(参数="双引号包裹内容") 或 Finish[最终回答]

硬性规则：
1. Action独占一行，所有参数值必须用英文双引号包裹；
2. 每次仅输出一组Thought+Action，不要多轮、不要解释；
3. weather参数只保留天气描述，不要复制整段Observation；
4. 不输出任何无关文字、注释、换行、说明。
"""

import requests
from tavily import TavilyClient
from openai import OpenAI

def get_weather(city: str) -> str:
    url = f"https://wttr.in/{city}?format=j1"
    try:
        response = requests.get(url, timeout=15)
        response.encoding = "utf-8"
        response.raise_for_status()
        data = response.json()
        cc = data['current_condition'][0]
        w_desc = cc['weatherDesc'][0]['value']
        temp_c = cc['temp_C']
        return f"{city}当前天气：{w_desc}，气温{temp_c}摄氏度"
    except requests.exceptions.RequestException as e:
        return f"[weather-error] 网络问题 - {e}"
    except (KeyError, IndexError) as e:
        return f"[weather-error] 数据解析失败 - {e}"

def get_attraction(city: str, weather: str) -> str:
    api_key = CONFIG["TAVILY_API_KEY"]
    if not api_key:
        return "[attraction-error] 未配置 TAVILY_API_KEY"
    tavily = TavilyClient(api_key=api_key)
    query = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐及理由"
    try:
        response = tavily.search(query=query, search_depth="basic", include_answer=True)
        if response.get("answer"):
            return response["answer"]
        formatted = [f"- {r['title']}: {r['content']}" for r in response.get("results", [])]
        return ("根据搜索：\n" + "\n".join(formatted)) if formatted else "未找到景点"
    except Exception as e:
        return f"[attraction-error] {e}"

available_tools = {
    "get_weather": get_weather,
    "get_attraction": get_attraction,
}

class OpenAICompatibleClient:
    def __init__(self, model, api_key, base_url):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)
    def generate(self, prompt, system_prompt):
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0.1, stream=False, max_tokens=512, timeout=CONFIG["STEP_TIMEOUT"],
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"[llm-error] {e}"

def parse_action(action_str: str):
    tool_match = re.search(r"(\w+)\(", action_str)
    tool_name = tool_match.group(1) if tool_match else None
    args_match = re.search(r"\((.*?)\)", action_str)
    args_str = args_match.group(1) if args_match else ""
    kwargs = dict(re.findall(r'(\w+)="([^"]+?)"', args_str))
    return tool_name, kwargs

# ------------------------------------------------------------
# 单次城市运行
# ------------------------------------------------------------
def run_one_city(city: str, llm: OpenAICompatibleClient) -> dict:
    result = {
        "city": city,
        "success": False,
        "total_time_s": 0.0,
        "num_steps": 0,
        "had_format_truncation": False,  # 是否发生正则截断
        "format_compliant": True,       # 全程格式是否合规
        "errors": [],
        "final_answer": "",
    }
    t_start = time.time()
    prompt_history = [f"用户请求: 请帮我查询一下今天{city}的天气，然后根据天气推荐一个合适的旅游景点。"]

    for i in range(CONFIG["MAX_STEPS"]):
        step_start = time.time()
        result["num_steps"] += 1

        full_prompt = "\n".join(prompt_history)
        llm_output = llm.generate(full_prompt, system_prompt=AGENT_SYSTEM_PROMPT)

        if llm_output.startswith("[llm-error]"):
            result["errors"].append(llm_output)
            result["format_compliant"] = False
            break

        # 格式截断检测
        match = re.search(r'(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)', llm_output, re.DOTALL)
        if match:
            truncated = match.group(1).strip()
            if truncated != llm_output.strip():
                result["had_format_truncation"] = True
                llm_output = truncated
        else:
            result["format_compliant"] = False

        prompt_history.append(llm_output)

        action_match = re.search(r"Action: (.*)", llm_output, re.DOTALL)
        if not action_match:
            result["errors"].append(f"step{i+1}: 未解析到 Action 字段")
            result["format_compliant"] = False
            observation_str = "Observation: [error] Action 缺失"
            prompt_history.append(observation_str)
            continue

        action_str = action_match.group(1).strip()

        if action_str.startswith("Finish"):
            fm = re.match(r"Finish\[(.*)\]", action_str, re.DOTALL)
            if fm:
                result["final_answer"] = fm.group(1).strip()
                result["success"] = True
            break

        tool_name, kwargs = parse_action(action_str)
        if tool_name is None or tool_name not in available_tools:
            result["errors"].append(f"step{i+1}: 未定义工具 '{tool_name}'")
            observation_str = f"Observation: [error] 未定义工具 '{tool_name}'"
            prompt_history.append(observation_str)
            continue

        obs = available_tools[tool_name](**kwargs)
        observation_str = f"Observation: {obs}"
        prompt_history.append(observation_str)

    result["total_time_s"] = round(time.time() - t_start, 2)
    return result

# ------------------------------------------------------------
# 主入口
# ------------------------------------------------------------
def main():
    # 预检配置
    missing = [k for k in ["LLM_API_KEY","LLM_BASE_URL","LLM_MODEL_ID","TAVILY_API_KEY"] if not CONFIG[k]]
    if missing:
        print(f"❌ 缺少配置: {missing}")
        print("请设置环境变量或修改脚本顶部 CONFIG 块。")
        sys.exit(1)

    llm = OpenAICompatibleClient(
        model=CONFIG["LLM_MODEL_ID"],
        api_key=CONFIG["LLM_API_KEY"],
        base_url=CONFIG["LLM_BASE_URL"],
    )

    print(f"🧪 开始测试 {len(CITIES)} 个城市 @ {datetime.now().isoformat(timespec='seconds')}")
    print("-" * 60)

    runs = []
    for idx, city in enumerate(CITIES, 1):
        print(f"[{idx:02d}/{len(CITIES)}] {city} ... ", end="", flush=True)
        r = run_one_city(city, llm)
        status = "✅" if r["success"] else "❌"
        print(f"{status} {r['num_steps']}步 / {r['total_time_s']}s / 截断={'是' if r['had_format_truncation'] else '否'}")
        runs.append(r)
        # 实时写 JSONL 进度文件
        jsonl_path = os.path.join(os.path.dirname(__file__), "_progress.jsonl")
        with open(jsonl_path, "a", encoding="utf-8") as pf:
            pf.write(json.dumps(r, ensure_ascii=False) + "\n")
        time.sleep(0.5)  # 轻微节流，避免触发限流

    # ------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------
    succ = [r for r in runs if r["success"]]
    fails = [r for r in runs if not r["success"]]
    times = [r["total_time_s"] for r in runs]
    succ_times = [r["total_time_s"] for r in succ]
    steps_all = [r["num_steps"] for r in succ]
    format_compliant = [r for r in runs if r["format_compliant"] and not r["had_format_truncation"]]
    truncated = [r for r in runs if r["had_format_truncation"]]

    def pct(val, total):
        return round(val / total * 100, 1) if total else 0

    summary = {
        "test_time": datetime.now().isoformat(timespec='seconds'),
        "total_cities": len(CITIES),
        "success_count": len(succ),
        "success_rate_pct": pct(len(succ), len(CITIES)),
        "fail_count": len(fails),
        "avg_total_time_s": round(statistics.mean(times), 2) if times else 0,
        "avg_success_time_s": round(statistics.mean(succ_times), 2) if succ_times else 0,
        "p50_time_s": round(statistics.median(times), 2) if times else 0,
        "p95_time_s": round(sorted(times)[int(len(times)*0.95)-1], 2) if len(times) >= 20 else round(max(times), 2),
        "avg_steps_on_success": round(statistics.mean(steps_all), 2) if steps_all else 0,
        "format_compliant_count": len(format_compliant),
        "format_compliant_rate_pct": pct(len(format_compliant), len(CITIES)),
        "had_truncation_count": len(truncated),
        "had_truncation_rate_pct": pct(len(truncated), len(CITIES)),
        "fail_details": [{"city": r["city"], "errors": r["errors"], "steps": r["num_steps"]} for r in fails],
        "all_runs": runs,
    }

    # 打印摘要
    print("\n" + "=" * 60)
    print("📊 测试结果汇总")
    print("=" * 60)
    print(f"  总城市数:         {summary['total_cities']}")
    print(f"  成功数:           {summary['success_count']} / {summary['total_cities']}")
    print(f"  ✅ 成功率:         {summary['success_rate_pct']}%")
    print(f"  平均总耗时:       {summary['avg_total_time_s']}s")
    print(f"  成功样本平均耗时: {summary['avg_success_time_s']}s")
    print(f"  P50 / P95 耗时:   {summary['p50_time_s']}s / {summary['p95_time_s']}s")
    print(f"  成功样本平均步数: {summary['avg_steps_on_success']}")
    print(f"  全程格式合规率:   {summary['format_compliant_rate_pct']}%")
    print(f"  发生截断的比例:   {summary['had_truncation_rate_pct']}%")

    if fails:
        print(f"\n  ❌ 失败明细 ({len(fails)} 个):")
        for d in summary["fail_details"]:
            print(f"    - {d['city']}: {'; '.join(d['errors'][:2])}")

    # 写入 JSON
    out_path = os.path.join(os.path.dirname(__file__), "benchmark_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n📄 完整结果已写入: {out_path}")

    # 额外写一份简历友好的 markdown
    resume_lines = [
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 端到端任务成功率 | **{summary['success_rate_pct']}%** ({summary['success_count']}/{summary['total_cities']} 城市) |",
        f"| 平均响应时间 | **{summary['avg_total_time_s']}s** |",
        f"| P95 响应时间 | **{summary['p95_time_s']}s** |",
        f"| 成功样本平均迭代步数 | **{summary['avg_steps_on_success']} 步** |",
        f"| 全程格式合规率 | **{summary['format_compliant_rate_pct']}%** |",
        f"| 正则截断发生比例 | {summary['had_truncation_rate_pct']}% |",
    ]
    md_path = os.path.join(os.path.dirname(__file__), "benchmark_result.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(resume_lines))
    print(f"📄 简历友好摘要: {md_path}")

if __name__ == "__main__":
    main()
