"""
夜市頭家：七夜創業記 (Night Market Boss)
Lab 2.2 — An LLM-driven business & economic simulation game.

Each night:
  1. The player reads 阿財's three free directions and may pay a consultant
     for concrete options.                                                    [consultant]
  2. The player types one strategy in natural language.
     LLM turns it into JSON and picks economic models; the player confirms.    [parse_decision]
  3. Python validates / clamps every number and applies it.
  4. Python runs the chosen economic models (nested logit demand, elasticity,
     advertising response, cost function, profit maximisation, competition).
  5. Python Monte-Carlo simulates every passer-by (weather, noise, stock-outs, add-ons).
  6. LLM writes customer reviews; LLM scores its own reviews -> reputation.    [reviews, sentiment]
  7. Python samples tomorrow's weather; LLM writes an event; the rival reacts;
     Python clamps both.                                                       [event, competitor]
  8. 阿財 reads the Python ledger, tomorrow's preview, his own directions from
     yesterday and the consultant's advice, then summarises the night and
     gives three new directions.                                               [report]
After the last night the LLM digests the whole run into a blog column.          [final_review]
"""
import os
import re
import csv
import sys
import json
import math
import time
import random
import logging
import argparse

import openai

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(funcName)s() - %(message)s",
    datefmt="%Y/%m/%d %H:%M:%S",
    level=logging.INFO,
)

AREAS = ["價格", "備料", "廣告", "品質", "新品", "特殊行動"]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def read_txt(file):
    with open(file, "r", encoding="utf8") as f:
        return f.read()


def write_txt(file, text):
    with open(file, "w", encoding="utf8") as f:
        f.write(text)


def append_txt(file, text):
    with open(file, "a", encoding="utf8") as f:
        f.write(text)


def read_json(file):
    with open(file, "r", encoding="utf8") as f:
        return json.load(f)


def write_json(file, data, indent=None):
    with open(file, "w", encoding="utf8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def extract_json(text):
    """Find the first JSON object in an LLM output (tolerates code fences, extra words and trailing commas)."""
    if not text:
        return None
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if match:
        text = match.group(1)
    start = text.find("{")
    if start == -1:
        return None
    text = text[start:]
    decoder = json.JSONDecoder()
    for candidate in (text, re.sub(r",\s*([}\]])", r"\1", text)):
        try:
            data, _ = decoder.raw_decode(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def fill(template, **kwargs):
    for key, value in kwargs.items():
        template = template.replace(f"<<{key}>>", str(value))
    return template


def to_num(value, default=None):
    try:
        if isinstance(value, bool):
            return default
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return default
        return number
    except (TypeError, ValueError):
        return default


def to_bool(value):
    return value if isinstance(value, bool) else None


def clamp(value, low, high):
    return max(low, min(high, value))


def money(value):
    return f"{int(round(value)):,} 元"


def ask(prompt, valid=None, min_len=0):
    while True:
        try:
            text = input(prompt).strip()
        except EOFError:
            print("\n(輸入結束)")
            raise SystemExit(0)
        if valid is not None and text.lower() not in valid:
            continue
        if len(text) < min_len:
            print(f"請至少輸入 {min_len} 個字。")
            continue
        return text.lower() if valid is not None else text


def pause(text=""):
    ask(f"{text}\n(按換行繼續)... ")


def ascii_bar(value, scale, width=30):
    if scale <= 0:
        return ""
    n = int(round(abs(value) / scale * width))
    return ("█" if value >= 0 else "░") * min(n, width)


def weighted_pick(rng, indices, weights):
    return rng.choices(indices, weights=[weights[i] for i in indices])[0]


# ----------------------------------------------------------------------------
# Config and LLM
# ----------------------------------------------------------------------------
class Config:
    def __init__(self, config_file):
        data = read_json(config_file)
        self.model = data["model"]
        self.static_dir = os.path.join(*data["static_dir"])
        self.state_dir = os.path.join(*data["state_dir"])
        self.output_dir = os.path.join(*data["output_dir"])
        self.mock = bool(data.get("mock", False))
        os.makedirs(self.state_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)


class GPT:
    def __init__(self, model):
        self.model = model
        self.json_mode = True   # ask the API to return valid JSON (all our tasks expect JSON)
        self.last_error = ""

    def run_gpt(self, text_in, out_tokens, task=""):
        logger.info(f"[{task}] I'm alive! Please wait awhile >< ...")
        self.last_error = ""
        extra_args = {}
        if self.model.startswith("gpt-5"):
            extra_args["reasoning_effort"] = "minimal"

        for attempt in range(3):
            args = dict(extra_args)
            if self.json_mode:
                args["response_format"] = {"type": "json_object"}
            try:
                completion = openai.ChatCompletion.create(
                    model=self.model,
                    n=1,
                    max_completion_tokens=out_tokens,
                    messages=[{"role": "user", "content": text_in}],
                    **args,
                )
            except Exception as e:  # network / rate limit / server errors
                message = str(e)
                if self.json_mode and "response_format" in message:
                    self.json_mode = False
                    logger.info("This model does not support JSON mode; using normal mode instead")
                    continue
                self.last_error = f"API 呼叫失敗：{message[:200]}"
                logger.info(f"API error: {message} (retry {attempt + 1}/3)")
                time.sleep(2 * (attempt + 1))
                continue
            choice = completion.choices[0]
            text_out = (getattr(choice.message, "content", None) or "").strip()
            if not text_out:
                reason = getattr(choice, "finish_reason", "")
                self.last_error = f"LLM 回覆是空的（finish_reason={reason}）"
                logger.info(f"[{task}] empty output, finish_reason={reason}")
            return text_out
        return ""


class MockGPT(GPT):
    """Offline stand-in for testing the game loop without an API key (config: "mock": true)."""

    def __init__(self, model):
        super().__init__(model)
        self.rng = random.Random(7)
        self.sentiment_calls = 0
        self.report_calls = 0
        self.last_error = ""

    def run_gpt(self, text_in, out_tokens, task=""):
        handler = getattr(self, f"mock_{task}", None)
        data = handler(text_in) if handler else {}
        if isinstance(data, str):
            return data
        return "```json\n" + json.dumps(data, ensure_ascii=False) + "\n```"

    def mock_init_world(self, text_in):
        return {
            "stall_name": "阿明炸雞排",
            "product": {"name": "雞排", "ref_price": 85, "unit_cost": 35, "quality": 6,
                        "description": "現炸大雞排，外酥內嫩"},
            "rival": {"stall_name": "豪大大雞排", "owner": "大頭哥", "personality": "愛面子又好勝",
                      "product": "巨無霸雞排", "price": 90, "quality": 6},
        }

    def mock_new_product(self, text_in):
        name = re.search(r"【新商品】\s*(\S+)", text_in).group(1)
        return {"name": name, "ref_price": 40, "unit_cost": 15, "quality": 6, "description": f"香甜的{name}"}

    def mock_parse_decision(self, text_in):
        decision = text_in.split("【玩家的決策】")[1].split("規則：")[0].strip()
        product_match = re.search(r"商品「(.+?)」售價 (\d+) 元", text_in)
        product, price = product_match.group(1), int(product_match.group(2))
        data = {"intent_summary": decision[:30], "price_changes": [], "prep_changes": [], "ad_budget": None,
                "quality_changes": [], "new_product": None, "remove_product": None, "custom_effect": None,
                "models": ["consumer_utility"], "assumptions": "假設其他條件不變。"}
        m = re.search(r"降價\s*(\d+)\s*%", decision)
        if m:
            data["price_changes"].append({"product": product, "new_price": round(price * (1 - int(m.group(1)) / 100))})
            data["models"] = ["price_elasticity", "market_competition"]
        m = re.search(r"(?:價格|定價|賣|降到)\D{0,4}(\d+)\s*元", decision)
        if m:
            data["price_changes"].append({"product": product, "new_price": int(m.group(1))})
            data["models"] = ["price_elasticity", "profit_maximization"]
        m = re.search(r"(?:備料|準備)\D{0,4}(\d+)", decision)
        if m:
            data["prep_changes"].append({"product": product, "quantity": int(m.group(1))})
            data["models"].append("cost_function")
        m = re.search(r"廣告\D{0,4}(\d+)", decision)
        if m:
            data["ad_budget"] = int(m.group(1))
            data["models"].append("advertising_response")
        m = re.search(r"推出([^，。,\s]+)", decision)
        if m:
            data["new_product"] = m.group(1)
        if "升級" in decision:
            data["quality_changes"].append({"product": product, "delta": 1})
        if "玩偶" in decision or "表演" in decision:
            data["custom_effect"] = {"description": "穿玩偶裝在攤位前叫賣吸引路人", "target": "attraction",
                                     "magnitude": 1.6, "duration": 5, "extra_cost": 800}
        return data

    def mock_event(self, text_in):
        events = [
            {"title": "網紅來排隊", "description": "一位美食網紅在附近開直播，觀光客湧入。", "traffic_mult": 1.25,
             "cost_mult": 1.0, "segment_shift": {"觀光客": 0.1, "學生": -0.05}},
            {"title": "期末考週", "description": "大學期末考，學生少了很多。", "traffic_mult": 0.9,
             "cost_mult": 1.0, "segment_shift": {"學生": -0.12}},
            {"title": "雞肉漲價", "description": "冷氣團讓雞肉批發價上漲。", "traffic_mult": 1.0,
             "cost_mult": 1.6, "segment_shift": {"不存在的客群": 0.3}},
        ]
        return self.rng.choice(events)

    def mock_competitor(self, text_in):
        price = int(re.search(r"目前售價 (\d+) 元", text_in).group(1))
        losing = "對手賣得比你多" not in text_in
        aggressive = "積極好鬥" in text_in
        drop = 20 if aggressive else 8
        return {"reasoning": "被搶客人了，先降價", "price": price - drop if losing else price + 3, "promo": losing,
                "promo_desc": "加購飲料半價" if losing else "", "advertise": aggressive and losing,
                "quality_delta": 1 if aggressive else 0,
                "comment": "新來的，別太囂張！" if losing else "就這點本事？"}

    def mock_reviews(self, text_in):
        soldout = re.search(r"買不到 [1-9]", text_in) is not None
        return {"reviews": [
            {"reviewer": "小美", "segment": "學生", "text": "價格還可以，份量很夠，會再來。"},
            {"reviewer": "陳先生", "segment": "上班族",
             "text": "排了好久結果賣完了，很失望。" if soldout else "炸得很酥，下班來一份剛好。"},
            {"reviewer": "Tokyo_Ken", "segment": "觀光客", "text": "很好吃！台灣夜市必吃。"},
            {"reviewer": "三寶媽", "segment": "家庭客", "text": "有點貴，小孩愛吃就是了。"},
        ]}

    def mock_sentiment(self, text_in):
        self.sentiment_calls += 1
        if self.sentiment_calls == 1:
            return "這些評論大致是正面的。"  # deliberately malformed, to exercise the retry path
        scores = []
        for i, line in enumerate(re.findall(r"^\(\d+\).*$", text_in, re.MULTILINE)):
            score = -0.7 if ("失望" in line or "貴" in line) else 0.6
            scores.append({"index": i, "score": score, "aspect": "其他"})
        return {"scores": scores}

    def mock_first_directions(self, text_in):
        return {"greeting": "第一天開張，先穩穩做，觀察客人反應。",
                "directions": [{"area": "備料", "hint": "第一晚不知道客人多少，備料寧可保守一點"},
                               {"area": "價格", "hint": "對手價格比你高，可以想想要不要用價格搶客人"},
                               {"area": "廣告", "hint": "新攤位沒人認識，打點廣告讓路人注意到你"}]}

    def mock_report(self, text_in):
        self.report_calls += 1
        last = re.search(r"【明晚預告】\s*最後一晚已結束", text_in) is not None
        hint2 = "對手可能降價，價格可以降個 5 元" if self.report_calls == 2 else "對手動作很多，留意價格差距"
        return {"summary": "今晚人流普通，你的價格比對手便宜，搶到不少學生。不過備料抓得不準，有一些浪費。",
                "directions_followed": 2, "consultant_adopted": True if "具體操作" in text_in else None,
                "consultant_helpful": True if "具體操作" in text_in else None,
                "consultant_comment": "顧問的保守方案你有採用，效果還可以。" if "具體操作" in text_in else "",
                "directions": [] if last else [
                    {"area": "備料", "hint": "照今晚實際賣出的量重新抓備料"},
                    {"area": "價格", "hint": hint2},
                    {"area": "品質", "hint": "觀光客變多，品質好一點口碑會更好"}]}

    def mock_consultant(self, text_in):
        return {"overview": "今晚情勢普通，重點是抓準備料並回應對手。",
                "plans": [{"direction": "備料", "options": [
                              {"label": "保守", "action": "備料維持 180 份", "why": "避免浪費", "risk": "可能缺貨"},
                              {"label": "積極", "action": "備料加到 240 份", "why": "搶下對手客人", "risk": "賣不完會浪費"}]},
                          {"direction": "價格", "options": [
                              {"label": "保守", "action": "價格維持不變", "why": "保住毛利", "risk": "對手促銷搶客"},
                              {"label": "積極", "action": "降到 75 元", "why": "吸引學生", "risk": "毛利變薄"}]}]}

    def mock_final_review(self, text_in):
        return {"column_title": "冬夜裡的一盞油鍋", "column": "（離線測試模式的專欄內容）這位頭家七個晚上起起伏伏……",
                "title": "寒流中的雞排戰神", "stars": 4, "one_line": "有潛力，但備料要再精準。"}


# ----------------------------------------------------------------------------
# Game state
# ----------------------------------------------------------------------------
class State:
    def __init__(self, save_file=""):
        self.save_file = save_file
        self.difficulty = "basic"
        self.day = 1
        self.cash = 0.0
        self.reputation = 50.0
        self.stall_name = ""
        self.products = []          # {name, ref_price, price, unit_cost, quality, prep, description}
        self.ad_budget = 0          # per night, persists until changed
        self.rival = {}
        self.effects = []           # active special actions {description, target, magnitude, remaining}
        self.weather = {}
        self.event = {}
        self.directions = []        # 阿財's three directions for tonight
        self.greeting = ""
        self.consult = None         # consultant's advice tonight (paid)
        self.consult_fee = 0        # consultant fee paid tonight
        self.history = []           # one record per night
        self.reviews_all = []
        self.rival_comments = []
        self.rival_plan = {}        # the rival's reasoning and words for tonight
        self.seed = random.randrange(10 ** 9)
        self.ended = False
        self.stats = {"calls": {}, "json_retry": 0, "json_fail": 0, "python_clamps": 0,
                      "directions_with_digits": 0, "consult_count": 0}

    def save(self):
        data = {k: v for k, v in self.__dict__.items() if k != "save_file"}
        write_json(self.save_file, data, indent=2)

    def load(self):
        data = read_json(self.save_file)
        for key, value in data.items():
            setattr(self, key, value)


# ----------------------------------------------------------------------------
# Game
# ----------------------------------------------------------------------------
class Game:
    def __init__(self, config):
        self.config = config
        self.static_dir = config.static_dir
        self.state_dir = config.state_dir
        self.output_dir = config.output_dir
        self.gpt = MockGPT(config.model) if config.mock else GPT(config.model)
        self.world = read_json(os.path.join(self.static_dir, "world.json"))
        self.bounds = self.world["bounds"]
        self.prompts = self.load_dir("prompt")
        self.user_prompts = self.load_dir("user_prompt")
        self.max_saves = 4
        self.state = State()
        self.save_id = ""
        self.trace_file = ""
        self.summary_file = ""
        self.note_buffer = None
        self.last_llm_error = ""

    def load_dir(self, name):
        folder = os.path.join(self.static_dir, name)
        return {f[:-4]: read_txt(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith(".txt")}

    @property
    def diff(self):
        return self.world["difficulty"][self.state.difficulty]

    # ------------------------------------------------------------------ LLM
    def ask_llm(self, task, prompt, out_tokens):
        stats = self.state.stats
        stats["calls"][task] = stats["calls"].get(task, 0) + 1
        out_tokens = max(int(out_tokens * 2.5), 1500)  # generous: a cut-off answer is broken JSON
        self.last_llm_error = ""
        text = self.gpt.run_gpt(prompt, out_tokens, task)
        data = extract_json(text)
        if data is None:
            stats["json_retry"] += 1
            logger.info(f"[{task}] output is not valid JSON, asking again")
            text = self.gpt.run_gpt(prompt + "\n\n注意：你上一次的輸出無法被解析。請只輸出一個合法的 JSON 物件。", out_tokens, task)
            data = extract_json(text)
            if data is None:
                stats["json_fail"] += 1
                self.last_llm_error = self.gpt.last_error or "LLM 的回覆不是正確的 JSON 格式"
                logger.info(f"[{task}] failed: {self.last_llm_error}")
        trace = {"day": self.state.day, "task": task, "prompt": prompt, "output": text, "parsed": data is not None,
                 "error": self.last_llm_error}
        append_txt(self.trace_file, json.dumps(trace, ensure_ascii=False) + "\n")
        return data

    def note(self, text):
        """Report a Python-side validation adjustment (printed now, or buffered for later)."""
        self.state.stats["python_clamps"] += 1
        line = f"  ⚠ Python 驗證：{text}"
        if self.note_buffer is not None:
            self.note_buffer.append(line)
        else:
            print(line)

    # ------------------------------------------------------------------ start
    def run_start(self):
        text_in = ask(self.user_prompts["start"], valid={"1", "2"})
        start_type = "new" if text_in == "1" else "load"

        save_list_text = "\n存檔列表：\n"
        exists = {}
        for i in range(self.max_saves):
            save_id = str(i + 1)
            exists[save_id] = os.path.exists(os.path.join(self.state_dir, f"save_{save_id}.json"))
            save_list_text += f"({save_id}) {'舊有存檔' if exists[save_id] else '空白存檔'}\n"
        valid = set(exists) if start_type == "new" else {k for k, v in exists.items() if v}
        if not valid:
            print("沒有可以讀取的存檔。")
            return
        self.save_id = ask(f"{save_list_text}\n使用存檔欄位： ", valid=valid)

        self.summary_file = os.path.join(self.output_dir, f"summary_{self.save_id}.txt")
        self.trace_file = os.path.join(self.output_dir, f"llm_trace_{self.save_id}.jsonl")
        self.state = State(os.path.join(self.state_dir, f"save_{self.save_id}.json"))
        if start_type == "new":
            write_txt(self.trace_file, "")
            self.new_game()
        else:
            self.state.load()
        self.run_loop()

    def new_game(self):
        s, g = self.state, self.world["goal"]
        s.cash = float(self.world["start_cash"])
        s.reputation = float(self.world["start_reputation"])
        print(self.user_prompts["opening"])

        share = self.world["challenge_win_share"]
        choice = ask("選擇難度：\n"
                     f"(1) 基礎級：七晚後現金達到 {g['cash']:,} 元，口碑至少 {g['reputation']} 分\n"
                     f"(2) 挑戰級：同樣的目標，而且要打敗對手（七晚累計市占率 {share:.0%} 以上，口碑高於對手）。\n"
                     "           對手會更強、更積極，還會模仿你成功的策略\n\n難度： ", valid={"1", "2"})
        s.difficulty = "basic" if choice == "1" else "challenge"
        pause(self.user_prompts["strategy_guide"])

        desc = ask("\n描述你的攤位（賣什麼、攤名、特色，例如：賣現炸雞排的「阿明炸雞排」，主打大份量）：\n> ", min_len=4)
        data = self.ask_llm("init_world", fill(self.prompts["init_world"], description=desc), 600) or {}
        product = self.validate_product(data.get("product") or {"name": desc[:6]})
        s.stall_name = str(data.get("stall_name") or "無名小攤")[:20]
        s.products = [product]

        rival = data.get("rival") or {}
        ref = product["ref_price"]
        lo, hi = self.bounds["rival_price_ratio"]
        rival_quality = to_num(rival.get("quality"), 6)
        rival_quality = clamp(rival_quality, *self.bounds["init_quality"]) + self.diff["rival_quality_bonus"]
        s.rival = {
            "stall_name": str(rival.get("stall_name") or "老王小吃"),
            "owner": str(rival.get("owner") or "老王"),
            "personality": str(rival.get("personality") or "精明的老江湖"),
            "product": str(rival.get("product") or product["name"]),
            "ref_price": ref,
            "price": int(round(clamp(to_num(rival.get("price"), ref), ref * lo, ref * hi))),
            "quality": int(clamp(rival_quality, *self.bounds["quality"])),
            "promo": False,
            "promo_desc": "",
            "advertise": False,
            "reputation": float(self.diff["rival_reputation"]),
        }
        s.rival["quality_cap"] = min(s.rival["quality"] + self.bounds["rival_quality_max_gain"], self.bounds["quality"][1])
        s.rival_plan = {"reasoning": "開張第一晚，照原本的價格和品質營業", "comment": ""}

        # tonight's weather and event first, then the default prep from the forecast
        self.prepare_night(first=True)
        product["prep"] = int(math.ceil(self.forecast()["demand"][0] * 1.1 / 10) * 10)

        fd = self.ask_llm("first_directions", fill(self.prompts["first_directions"], status=self.status_text(),
                                                   segments=self.segments_text()), 500) or {}
        s.greeting = str(fd.get("greeting") or "第一天開張，加油！")[:80]
        s.directions = self.validate_directions(fd.get("directions"))

        print(f"\n你的攤位「{s.stall_name}」開張了！（{self.diff['name']}）")
        print(f"主打：{product['name']}（{product['description']}）")
        print(f"  行情價 {product['ref_price']} 元、單位成本 {product['unit_cost']} 元、品質 {product['quality']}/10，"
              f"預設售價 {product['price']} 元、備料 {product['prep']} 份")
        print(f"隔壁的對手：「{s.rival['stall_name']}」{s.rival['owner']}（{s.rival['personality']}），"
              f"賣{s.rival['product']}，{s.rival['price']} 元")
        print(f"\n阿財：「{s.greeting}」")
        s.save()
        pause()

    # ------------------------------------------------------------------ main loop
    def run_loop(self):
        s = self.state
        while not s.ended:
            print(self.header())
            consult_label = "再看一次顧問的建議" if s.consult else f"請顧問給具體建議（{money(self.world['consult_fee'])}，一晚一次）"
            choice = ask(f"(1) 輸入今晚的策略並開市\n(2) {consult_label}\n(3) 查看帳本\n(4) 市場情報\n"
                         "(5) 策略說明\n(6) 昨晚的詳細分析\n(7) 存檔離開\n\n頭家的選擇： ",
                         valid={"1", "2", "3", "4", "5", "6", "7"})
            if choice == "1":
                decision, d = self.input_decision()
                self.play_night(decision, d)
                s.save()
            elif choice == "2":
                self.consult()
                s.save()
            elif choice == "3":
                self.show_ledger()
            elif choice == "4":
                self.show_market()
            elif choice == "5":
                pause(self.user_prompts["strategy_guide"])
            elif choice == "6":
                self.show_detail()
            else:
                s.save()
                print(f"已存檔到 {s.save_file}，下次見！")
                return
        print(f"\n這一局已經結束，回顧請見 {self.summary_file}")

    def header(self):
        s = self.state
        lines = ["", "=" * 56,
                 f"第 {s.day}/{self.world['days']} 晚｜{self.diff['name']}｜天氣：{s.weather['name']}｜"
                 f"現金：{money(s.cash)}｜口碑：{s.reputation:.0f}（對手 {s.rival['reputation']:.0f}）",
                 f"今晚事件【{s.event['title']}】{s.event['description']}",
                 "-" * 56, "你的攤位："]
        for p in s.products:
            lines.append(f"  {p['name']}：售價 {p['price']} 元（行情 {p['ref_price']}）｜今晚成本約 "
                         f"{self.effective_unit_cost(p):.0f} 元｜品質 {p['quality']}/10｜備料 {p['prep']} 份")
        lines.append(f"  廣告：每晚 {money(s.ad_budget)}（會持續，直到你改掉）")
        for e in s.effects:
            lines.append(f"  特殊行動：{e['description']}（剩 {e['remaining']} 晚）")
        r = s.rival
        extra = (f"｜促銷：{r['promo_desc']}" if r["promo"] else "") + ("｜有打廣告" if r["advertise"] else "")
        lines.append(f"對手「{r['stall_name']}」：{r['product']} {r['price']} 元｜品質 {r['quality']}/10{extra}")
        if s.history:
            last = s.history[-1]
            lines.append(f"累計市占率：{self.cumulative_share():.0%}（昨晚 {last['share']:.0%}）")
        lines.append("-" * 56)
        lines.append("💡 阿財建議的方向：")
        for i, d in enumerate(s.directions):
            lines.append(f"  {'①②③'[i]} [{d['area']}] {d['hint']}")
        if s.consult:
            lines.append("（今晚已經請過顧問，選 2 可以再看一次）")
        lines.append("=" * 56)
        return "\n".join(lines)

    # ------------------------------------------------------------------ consultant (paid)
    def consult(self):
        s = self.state
        fee = self.world["consult_fee"]
        if s.consult:
            self.show_consult(s.consult)
            pause()
            return
        if s.cash < fee:
            pause(f"\n現金不夠付顧問費（{money(fee)}）。")
            return
        ok = ask(f"\n請顧問要花 {money(fee)}，建議不保證有用，付了不退費。確定要請嗎？(y/n) ", valid={"y", "n"})
        if ok != "y":
            return
        s.cash -= fee
        s.consult_fee = fee
        directions = "\n".join(f"{i + 1}. [{d['area']}] {d['hint']}" for i, d in enumerate(s.directions))
        data = self.ask_llm("consultant", fill(self.prompts["consultant"], fee=fee, status=self.status_text(),
                                               segments=self.segments_text(), history=self.history_text(),
                                               directions=directions), 1200)
        plans = []
        for plan in (data or {}).get("plans", [])[:3]:
            if not isinstance(plan, dict):
                continue
            options = [o for o in plan.get("options", []) if isinstance(o, dict) and o.get("action")][:2]
            if options:
                plans.append({"direction": str(plan.get("direction", "")), "options": options})
        if not plans:
            s.cash += fee
            s.consult_fee = 0
            pause("\n顧問今天聯絡不上，費用已退還。")
            return
        s.consult = {"overview": str((data or {}).get("overview", "")), "plans": plans}
        s.stats["consult_count"] += 1
        self.show_consult(s.consult)
        pause()

    def show_consult(self, c):
        print(f"\n── 顧問的建議（已付費，不保證有用） ──\n  {c['overview']}")
        for i, plan in enumerate(c["plans"]):
            print(f"\n  {'ABC'[i]}. {plan['direction']}")
            for j, o in enumerate(plan["options"]):
                print(f"    {'ABC'[i]}{j + 1}（{o.get('label', '')}）{o['action']}")
                print(f"        理由：{o.get('why', '')}｜風險：{o.get('risk', '')}")
        print("\n  可以挑有用的部分，再加上自己的想法，寫進今晚的策略。")

    def consult_text(self):
        c = self.state.consult
        if not c:
            return "（玩家今晚沒有請顧問）"
        lines = [c["overview"]]
        for plan in c["plans"]:
            for o in plan["options"]:
                lines.append(f"[{plan['direction']}／{o.get('label', '')}] 具體操作：{o['action']}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ decision input
    def input_decision(self):
        s = self.state
        model_library = "\n".join(f"- {k}：{v}" for k, v in self.world["models"].items())
        while True:
            text = ask("\n寫下今晚的策略，可以一次寫很多項（直接按換行＝維持昨天的設定）：\n> ")
            if not text:
                return "維持昨天的設定，不做任何改變。", {}
            d = self.ask_llm("parse_decision", fill(self.prompts["parse_decision"], status=self.status_text(),
                                                    model_library=model_library, decision=text), 800)
            if d is None:
                print(f"\n  ⚠ 系統沒有拿到 LLM 的有效回覆：{self.last_llm_error}")
                print(f"    詳細內容記錄在 {self.trace_file}。請再輸入一次；如果一直失敗，請檢查網路或 API 額度。")
                continue
            print("\n系統的理解：")
            for line in self.describe_decision(d):
                print("  ・" + line)
            ok = ask("\n(y) 沒錯，開市　(n) 不對，重新輸入： ", valid={"y", "n"})
            if ok == "y":
                return text, d

    def describe_decision(self, d):
        lines = []
        for c in d.get("price_changes") or []:
            lines.append(f"價格：{c.get('product')} 改成 {c.get('new_price')} 元")
        for c in d.get("prep_changes") or []:
            lines.append(f"備料：{c.get('product')} 準備 {c.get('quantity')} 份")
        if d.get("ad_budget") is not None:
            lines.append(f"廣告：每晚 {d['ad_budget']} 元")
        for c in d.get("quality_changes") or []:
            lines.append(f"品質：{c.get('product')} {to_num(c.get('delta'), 0):+.0f} 級")
        if d.get("new_product") and str(d["new_product"]).lower() != "null":
            lines.append(f"推出新品：{d['new_product']}")
        if d.get("remove_product") and str(d["remove_product"]).lower() != "null":
            lines.append(f"下架：{d['remove_product']}")
        e = d.get("custom_effect")
        if isinstance(e, dict) and e.get("target"):
            lines.append(f"特殊行動：{e.get('description', '')}（花費 {e.get('extra_cost', 0)} 元，持續 {e.get('duration', 1)} 晚）")
        if not lines:
            lines.append("沒有具體變動，維持昨天的設定")
        if d.get("intent_summary"):
            lines.insert(0, f"想法：{d['intent_summary']}")
        return lines

    # ------------------------------------------------------------------ validation (Python)
    def validate_product(self, raw):
        b = self.bounds
        name = str(raw.get("name") or "神秘小吃")[:12]
        ref = to_num(raw.get("ref_price"), 60)
        if not b["ref_price"][0] <= ref <= b["ref_price"][1]:
            self.note(f"{name} 的行情價 {ref:.0f} 不合理，調整到範圍內")
            ref = clamp(ref, *b["ref_price"])
        ref = int(round(ref))
        cost = to_num(raw.get("unit_cost"), ref * 0.4)
        lo, hi = b["unit_cost_ratio"]
        if not ref * lo <= cost <= ref * hi:
            self.note(f"{name} 的單位成本 {cost:.0f} 元不合理（應為行情的 {lo:.0%}～{hi:.0%}），已調整")
            cost = clamp(cost, ref * lo, ref * hi)
        quality = int(clamp(to_num(raw.get("quality"), 6), *b["init_quality"]))
        return {"name": name, "ref_price": ref, "price": ref, "unit_cost": round(cost, 1), "quality": quality,
                "prep": 100, "description": str(raw.get("description") or "")[:40]}

    def validate_directions(self, raw, fallback_from=None):
        """Keep at most three directions from different areas; fill gaps with rule-based ones."""
        out, used = [], set()
        for d in raw if isinstance(raw, list) else []:
            if not isinstance(d, dict):
                continue
            area, hint = str(d.get("area", "")).strip(), str(d.get("hint", "")).strip()
            if area not in AREAS or area in used or not hint:
                continue
            if re.search(r"\d", hint):
                self.state.stats["directions_with_digits"] += 1
            out.append({"area": area, "hint": hint[:60]})
            used.add(area)
            if len(out) == 3:
                return out
        for area, hint in self.rule_directions(fallback_from):
            if len(out) == 3:
                break
            if area not in used:
                out.append({"area": area, "hint": hint})
                used.add(area)
        return out

    def rule_directions(self, h):
        s = self.state
        rules = []
        if h:
            if sum(h["turned_away"].values()) > 10:
                rules.append(("備料", "昨晚有不少客人買不到，備料可以再想想"))
            elif sum(h["prep"].values()) - sum(h["sold"].values()) > 30:
                rules.append(("備料", "昨晚剩下不少料，備料可能抓太多了"))
            if h["share"] < 0.5:
                rules.append(("價格", "對手搶走比較多客人，價格策略可以重新評估"))
        if s.rival.get("promo"):
            rules.append(("價格", "對手正在促銷，要不要回應可以想一想"))
        rules += [("廣告", "讓更多路人注意到你的攤位，可以考慮廣告"),
                  ("品質", "品質提升能讓口碑更好，但成本也會增加"),
                  ("特殊行動", "想想有什麼特別的活動能吸引人潮")]
        return rules

    def match_product(self, name):
        products = self.state.products
        name = str(name or "").strip()
        for i, p in enumerate(products):
            if p["name"] == name:
                return i
        for i, p in enumerate(products):
            if name and (name in p["name"] or p["name"] in name):
                return i
        if len(products) == 1:
            return 0
        return None

    def apply_decision(self, d):
        """Python checks every field the LLM produced before it touches the game state."""
        s, b = self.state, self.bounds

        if d.get("remove_product") and str(d["remove_product"]).lower() != "null":
            i = self.match_product(d["remove_product"])
            if i is not None and len(s.products) > 1:
                s.products.pop(i)
            else:
                self.note("無法下架（找不到商品，或只剩一項商品）")

        new_name = d.get("new_product")
        if new_name and str(new_name).lower() != "null":
            if len(s.products) >= self.world["max_products"]:
                self.note(f"攤位最多只能賣 {self.world['max_products']} 種商品，無法推出 {new_name}")
            elif any(new_name == p["name"] for p in s.products):
                self.note(f"{new_name} 已經在菜單上")
            else:
                raw = self.ask_llm("new_product", fill(self.prompts["new_product"], status=self.status_text(),
                                                       name=new_name), 400) or {"name": new_name}
                product = self.validate_product(raw)
                demand = self.forecast(extra_product=product)["demand"][-1]
                product["prep"] = int(math.ceil(demand / 10) * 10)
                s.products.append(product)
                print(f"  新商品上架：{product['name']}（行情 {product['ref_price']} 元、成本 {product['unit_cost']} 元、"
                      f"品質 {product['quality']}/10），先以行情價販售，預設備料 {product['prep']} 份")

        for change in d.get("price_changes") or []:
            i = self.match_product(change.get("product"))
            price = to_num(change.get("new_price"))
            if i is None or price is None:
                self.note(f"看不懂的價格調整：{change}")
                continue
            p = s.products[i]
            lo, hi = b["price_ratio"]
            if not p["ref_price"] * lo <= price <= p["ref_price"] * hi:
                self.note(f"{p['name']} 的價格 {price:.0f} 元超出合理範圍（行情的 {lo:.0%}～{hi:.0%}），已調整")
                price = clamp(price, p["ref_price"] * lo, p["ref_price"] * hi)
            p["price"] = int(round(price))

        for change in d.get("prep_changes") or []:
            i = self.match_product(change.get("product"))
            qty = to_num(change.get("quantity"))
            if i is None or qty is None:
                self.note(f"看不懂的備料調整：{change}")
                continue
            if not b["prep"][0] <= qty <= b["prep"][1]:
                self.note(f"備料量 {qty:.0f} 超出範圍 {b['prep'][0]}～{b['prep'][1]}，已調整")
            s.products[i]["prep"] = int(clamp(qty, *b["prep"]))

        for change in d.get("quality_changes") or []:
            i = self.match_product(change.get("product"))
            if i is None:
                continue
            delta = int(clamp(to_num(change.get("delta"), 0), -2, 2))
            p = s.products[i]
            new_quality = int(clamp(p["quality"] + delta, *b["quality"]))
            delta = new_quality - p["quality"]
            if delta:
                p["unit_cost"] = round(p["unit_cost"] * (1 + b["quality_cost_step"]) ** delta, 1)
                p["quality"] = new_quality

        ad = to_num(d.get("ad_budget"))
        if ad is not None:
            max_ad = self.world["ad"]["max_budget"]
            if not 0 <= ad <= max_ad:
                self.note(f"廣告預算 {ad:.0f} 超出範圍 0～{max_ad}，已調整")
            s.ad_budget = int(clamp(ad, 0, max_ad))

        extra_cost = 0
        effect = d.get("custom_effect")
        if isinstance(effect, dict) and effect.get("target"):
            target = effect.get("target")
            if target not in b["custom"]:
                self.note(f"特殊行動的效果類型 {target} 不在允許清單，忽略")
            else:
                neutral = 1.0 if target in ("attraction", "unit_cost") else 0.0
                magnitude = to_num(effect.get("magnitude"), neutral)
                lo, hi = b["custom"][target]
                if not lo <= magnitude <= hi:
                    self.note(f"特殊行動的強度 {magnitude} 超出 {lo}～{hi}，已調整")
                    magnitude = clamp(magnitude, lo, hi)
                duration = to_num(effect.get("duration"), 1)
                if not 1 <= duration <= b["custom_max_duration"]:
                    self.note(f"特殊行動最多持續 {b['custom_max_duration']} 晚，已調整")
                duration = int(clamp(duration, 1, b["custom_max_duration"]))
                extra_cost = int(clamp(to_num(effect.get("extra_cost"), 0), 0, b["custom_max_cost"]))
                desc = str(effect.get("description") or target)[:40]
                if target == "reputation":
                    s.reputation = clamp(s.reputation + magnitude, 0, 100)
                else:
                    s.effects.append({"description": desc, "target": target, "magnitude": magnitude,
                                      "remaining": duration})

        models = [m for m in (d.get("models") or []) if m in self.world["models"]][:3]
        if not models:
            models = ["consumer_utility", "cost_function"]
        return models, extra_cost

    def afford(self, extra_cost):
        """Make sure the upfront cost fits in the cash box: cut ad first, then special action, then prep."""
        s = self.state

        def upfront():
            return (self.fixed_cost() + s.ad_budget + extra_cost
                    + sum(p["prep"] * self.effective_unit_cost(p) for p in s.products))

        if upfront() > s.cash and s.ad_budget > 0:
            s.ad_budget = int(max(0, s.ad_budget - (upfront() - s.cash)))
            self.note(f"現金不夠，廣告預算縮減為 {money(s.ad_budget)}")
        if upfront() > s.cash and extra_cost > 0:
            extra_cost = int(max(0, extra_cost - (upfront() - s.cash)))
            self.note(f"現金不夠，特殊行動的花費縮減為 {money(extra_cost)}")
        if upfront() > s.cash:
            budget = s.cash - self.fixed_cost() - s.ad_budget - extra_cost
            total = sum(p["prep"] * self.effective_unit_cost(p) for p in s.products)
            ratio = max(0.0, budget / total) if total else 0.0
            for p in s.products:
                p["prep"] = int(p["prep"] * ratio)
            self.note(f"現金不夠買那麼多料，備料縮減為原本的 {ratio:.0%}")
        return extra_cost

    # ------------------------------------------------------------------ economic models (Python)
    def fixed_cost(self):
        return self.world["rent"] + self.world["extra_product_fee"] * (len(self.state.products) - 1)

    def effect_mult(self, target):
        m = 1.0
        for e in self.state.effects:
            if e["target"] == target:
                m *= e["magnitude"]
        return m

    def effect_sum(self, target):
        return sum(e["magnitude"] for e in self.state.effects if e["target"] == target)

    def effective_unit_cost(self, p):
        return p["unit_cost"] * self.state.event.get("cost_mult", 1.0) * self.effect_mult("unit_cost")

    def ad_lift(self, budget):
        a = self.world["ad"]
        return a["max_lift"] * (1 - math.exp(-budget / a["half_budget"]))

    def expected_traffic(self, ad=None):
        """Passers-by in the whole night market. Your ad only spills over a little to the whole street."""
        s = self.state
        ad = s.ad_budget if ad is None else ad
        return (self.world["base_traffic"] * s.weather.get("mult", 1.0) * s.event.get("traffic_mult", 1.0)
                * (1 + self.world["ad"]["traffic_spillover"] * self.ad_lift(ad)))

    def segment_shares(self):
        shift = self.state.event.get("segment_shift", {})
        shares = [max(0.02, seg["share"] + shift.get(seg["name"], 0.0)) for seg in self.world["segments"]]
        total = sum(shares)
        return [x / total for x in shares]

    def choice_structure(self, seg, products, price_override=None, ad=None):
        """
        Nested logit. Upper level: your stall / rival / buy nothing (utility 0).
        Lower level: which product on your stall. Returns (P_stall, P_rival, [P(product | stall)]).
        """
        s, w = self.state, self.world
        lam = w["nest_lambda"]
        ad = s.ad_budget if ad is None else ad
        values = []
        for i, p in enumerate(products):
            price = price_override[1] if price_override and price_override[0] == i else p["price"]
            values.append(seg["base"] + seg["quality_w"] * p["quality"] - seg["price_w"] * price / p["ref_price"])
        top = max(values)
        exps = [math.exp((v - top) / lam) for v in values]
        within = [e / sum(exps) for e in exps]
        inclusive = top + lam * math.log(sum(exps))
        attraction = (1 + self.ad_lift(ad)) * self.effect_mult("attraction")
        u_stall = (inclusive + seg["rep_w"] * (s.reputation - 50) / 50 + self.effect_sum("utility")
                   + math.log(attraction))
        r = s.rival
        u_rival = (seg["base"] + seg["quality_w"] * r["quality"] - seg["price_w"] * r["price"] / r["ref_price"]
                   + seg["rep_w"] * (r["reputation"] - 50) / 50
                   + (w["promo_bonus"] if r["promo"] else 0.0) + (w["rival_ad_bonus"] if r["advertise"] else 0.0))
        e_stall, e_rival = math.exp(u_stall), math.exp(u_rival)
        denom = 1.0 + e_stall + e_rival
        return e_stall / denom, e_rival / denom, within

    def forecast(self, price_override=None, ad=None, extra_product=None):
        products = self.state.products + ([extra_product] if extra_product else [])
        n = len(products)
        addon = self.world["addon_rate"] if n > 1 else 0.0
        traffic = self.expected_traffic(ad)
        demand = [0.0] * n
        stall_customers = rival_customers = 0.0
        for seg, share in zip(self.world["segments"], self.segment_shares()):
            ps, pr, within = self.choice_structure(seg, products, price_override, ad)
            customers = traffic * share * ps
            stall_customers += customers
            rival_customers += traffic * share * pr
            for j in range(n):
                demand[j] += customers * within[j]
                if addon and within[j] < 1:
                    for k in range(n):
                        if k != j:
                            demand[k] += customers * within[j] * addon * within[k] / (1 - within[j])
        return {"traffic": traffic, "demand": demand, "stall_customers": stall_customers,
                "rival_customers": rival_customers}

    def expected_profit(self, fc, extra_cost=0):
        s = self.state
        profit = -self.fixed_cost() - s.ad_budget - extra_cost
        for p, q in zip(s.products, fc["demand"]):
            profit += p["price"] * min(q, p["prep"]) - self.effective_unit_cost(p) * p["prep"]
        return profit

    def run_models(self, models, extra_cost=0):
        """Run the economic models the LLM selected. Every number here is computed, not guessed."""
        s = self.state
        fc = self.forecast()
        share = fc["stall_customers"] / max(fc["stall_customers"] + fc["rival_customers"], 1)
        lines = [f"預估人流 {fc['traffic']:.0f} 人，預估來你攤位的客人 {fc['stall_customers']:.0f} 人"
                 f"（市占率 {share:.0%}），預估利潤 {money(self.expected_profit(fc, extra_cost + s.consult_fee))}"]
        for p, q in zip(s.products, fc["demand"]):
            note = ""
            if q > p["prep"]:
                note = "，可能缺貨"
            elif p["prep"] > 1.5 * q + 20:
                note = "，備料遠多於需求，可能大量浪費"
            lines.append(f"預估 {p['name']} 需求 {q:.0f} 份（備料 {p['prep']} 份{note}）")
        for m in models:
            if m == "price_elasticity":
                for i, p in enumerate(s.products):
                    q0 = fc["demand"][i]
                    q1 = self.forecast(price_override=(i, p["price"] * 1.01))["demand"][i]
                    elasticity = (q1 - q0) / q0 / 0.01 if q0 > 0 else 0
                    q_down = self.forecast(price_override=(i, p["price"] * 0.9))["demand"][i]
                    kind = "富有彈性（降價可能增加營收）" if elasticity < -1 else "缺乏彈性（漲價可能增加營收）"
                    lines.append(f"[價格彈性] {p['name']} 的需求價格彈性 {elasticity:.2f}，{kind}；"
                                 f"若降價 10%，需求 {q0:.0f} → {q_down:.0f} 份")
            elif m == "advertising_response":
                more = self.forecast(ad=s.ad_budget + 500)
                extra_customers = more["stall_customers"] - fc["stall_customers"]
                avg_margin = (sum((p["price"] - self.effective_unit_cost(p)) * q for p, q in zip(s.products, fc["demand"]))
                              / max(sum(fc["demand"]), 1))
                gain = (sum(more["demand"]) - sum(fc["demand"])) * avg_margin
                lines.append(f"[廣告反應] 目前廣告讓攤位吸引力增加 {self.ad_lift(s.ad_budget):.0%}；再多花 500 元預估多 "
                             f"{extra_customers:.0f} 位客人、多賺毛利約 {money(gain)}（{'值得' if gain > 500 else '不划算'}）")
            elif m == "consumer_utility":
                for seg, sh in zip(self.world["segments"], self.segment_shares()):
                    ps, pr, _ = self.choice_structure(seg, s.products)
                    lines.append(f"[消費者效用] {seg['name']}（占 {sh:.0%}）：選你 {ps:.0%}、選對手 {pr:.0%}、"
                                 f"都不買 {1 - ps - pr:.0%}")
            elif m == "cost_function":
                fixed = self.fixed_cost() + s.ad_budget + extra_cost + s.consult_fee
                lines.append(f"[成本函數] 固定支出 {money(fixed)}（攤位與設備費、廣告、特殊行動、顧問費）")
                for p in s.products:
                    unit_margin = p["price"] - self.effective_unit_cost(p)
                    text = f"{fixed / unit_margin:.0f} 份" if unit_margin > 0 else "不存在（售價低於成本）"
                    lines.append(f"[成本函數] {p['name']} 每份邊際貢獻 {unit_margin:.0f} 元，單靠它的損益兩平銷量 {text}")
            elif m == "profit_maximization":
                for i, p in enumerate(s.products):
                    cost = self.effective_unit_cost(p)
                    best_price, best_profit = p["price"], -1e18
                    for k in range(50, 201, 2):
                        price = p["ref_price"] * k / 100
                        q = self.forecast(price_override=(i, price))["demand"][i]
                        if (price - cost) * q > best_profit:
                            best_price, best_profit = price, (price - cost) * q
                    now = (p["price"] - cost) * fc["demand"][i]
                    lines.append(f"[利潤最大化] {p['name']} 在這晚情境下的最適價格約 {best_price:.0f} 元"
                                 f"（毛利 {money(best_profit)}；實際定價的毛利 {money(now)}，假設備料充足、對手不變）")
            elif m == "market_competition":
                r = s.rival
                lines.append(f"[市場競爭] 預估客人數 你 {fc['stall_customers']:.0f} : 對手 {fc['rival_customers']:.0f}"
                             f"（市占率 {share:.0%}）；對手售價 {r['price']} 元"
                             + (f"，促銷：{r['promo_desc']}" if r["promo"] else "") + ("，有打廣告" if r["advertise"] else ""))
        return lines, fc

    # ------------------------------------------------------------------ simulation (Python)
    def simulate_night(self):
        s = self.state
        rng = random.Random(s.seed + s.day)
        expected = self.expected_traffic()
        traffic = max(0, int(rng.gauss(expected, expected * self.world["traffic_noise"])))
        noise = self.world["ingredient_noise"]
        unit_costs = [self.effective_unit_cost(p) * math.exp(rng.gauss(0, noise)) for p in s.products]

        n = len(s.products)
        segments = self.world["segments"]
        shares = self.segment_shares()
        structure = [self.choice_structure(seg, s.products) for seg in segments]
        addon = self.world["addon_rate"] if n > 1 else 0.0
        stock = [p["prep"] for p in s.products]
        sold, turned_away = [0] * n, [0] * n
        by_segment = {seg["name"]: 0 for seg in segments}
        stall_customers = rival_customers = addon_sold = 0

        for _ in range(traffic):
            k = rng.choices(range(len(segments)), weights=shares)[0]
            ps, pr, within = structure[k]
            r = rng.random()
            if r < ps:
                j = weighted_pick(rng, list(range(n)), within)
                if stock[j] == 0:
                    turned_away[j] += 1
                    available = [i for i in range(n) if stock[i] > 0]
                    if not available:
                        # everything sold out: go to the rival or leave
                        if rng.random() < pr / max(1 - ps, 1e-9):
                            rival_customers += 1
                        continue
                    j = weighted_pick(rng, available, within)
                stock[j] -= 1
                sold[j] += 1
                stall_customers += 1
                by_segment[segments[k]["name"]] += 1
                if addon and rng.random() < addon:
                    others = [i for i in range(n) if i != j and stock[i] > 0]
                    if others:
                        a = weighted_pick(rng, others, within)
                        stock[a] -= 1
                        sold[a] += 1
                        addon_sold += 1
            elif r < ps + pr:
                rival_customers += 1

        revenue = sum(p["price"] * q for p, q in zip(s.products, sold))
        ingredient = sum(p["prep"] * c for p, c in zip(s.products, unit_costs))
        return {"traffic": traffic, "sold": sold, "turned_away": turned_away, "by_segment": by_segment,
                "stall_customers": stall_customers, "rival_customers": rival_customers, "addon_sold": addon_sold,
                "unit_costs": unit_costs, "revenue": revenue, "ingredient": ingredient}

    # ------------------------------------------------------------------ text for prompts
    def status_text(self):
        s = self.state
        lines = [f"第 {s.day} 晚，現金 {s.cash:.0f} 元，口碑 {s.reputation:.0f}/100，廣告預算每晚 {s.ad_budget} 元"]
        for p in s.products:
            lines.append(f"商品「{p['name']}」售價 {p['price']} 元（行情 {p['ref_price']} 元）、今晚單位成本約 "
                         f"{self.effective_unit_cost(p):.0f} 元、品質 {p['quality']}/10、備料 {p['prep']} 份")
        r = s.rival
        lines.append(f"對手「{r['stall_name']}」賣{r['product']}，售價 {r['price']} 元，品質 {r['quality']}/10，"
                     f"口碑 {r['reputation']:.0f}" + (f"，促銷中：{r['promo_desc']}" if r["promo"] else "")
                     + ("，有打廣告" if r["advertise"] else ""))
        lines.append(f"天氣：{s.weather.get('name')}；事件：{s.event.get('title')}－{s.event.get('description')}")
        for e in s.effects:
            lines.append(f"持續中的特殊行動：{e['description']}（剩 {e['remaining']} 晚）")
        return "\n".join(lines)

    def segments_text(self):
        return "\n".join(f"- {seg['name']}（今晚約占 {sh:.0%}）：{seg['desc']}"
                         for seg, sh in zip(self.world["segments"], self.segment_shares()))

    def history_text(self, last=3):
        s = self.state
        if not s.history:
            return "（還沒有營業紀錄）"
        lines = []
        for h in s.history[-last:]:
            items = "、".join(f"{n} {h['prices'][n]} 元賣出 {h['sold'][n]}/{h['prep'][n]} 份（買不到 {h['turned_away'][n]} 人）"
                             for n in h["prices"])
            winner = "你賣得比對手多" if h["stall_customers"] > h["rival_customers"] else "對手賣得比你多"
            lines.append(f"第 {h['day']} 晚（{h['weather']}，{h['event']}）：玩家 {items}，廣告 {h['ad_budget']} 元；"
                         f"對手 {h['rival_price']} 元，客人 {h['rival_customers']} 人；{winner}（玩家市占率 {h['share']:.0%}）；"
                         f"玩家淨利 {h['profit']:.0f} 元，口碑 {h['reputation']:.0f}")
        return "\n".join(lines)

    def cumulative_share(self):
        mine = sum(h["stall_customers"] for h in self.state.history)
        theirs = sum(h["rival_customers"] for h in self.state.history)
        return mine / max(mine + theirs, 1)

    # ------------------------------------------------------------------ one night
    def play_night(self, decision, d):
        s = self.state
        status_before = self.status_text()
        directions_given = list(s.directions)

        # Python: validate and apply, then forecast with the chosen models
        models, extra_cost = self.apply_decision(d)
        extra_cost = self.afford(extra_cost)
        analysis, fc = self.run_models(models, extra_cost)
        forecast_profit = self.expected_profit(fc, extra_cost + s.consult_fee)

        # Python: simulate the night
        result = self.simulate_night()
        costs = {"原料": result["ingredient"], "攤位與設備費": self.fixed_cost(), "廣告": s.ad_budget,
                 "特殊行動": extra_cost, "顧問費": s.consult_fee}
        total_cost = sum(costs.values())
        profit = result["revenue"] - total_cost
        s.cash += profit + s.consult_fee  # the consultant fee was already paid when asked
        share = result["stall_customers"] / max(result["stall_customers"] + result["rival_customers"], 1)

        print(f"\n── 第 {s.day} 晚營業結果 ──")
        result_lines = [f"天氣 {s.weather['name']}，事件「{s.event['title']}」，夜市人流 {result['traffic']} 人，"
                        f"來你攤位的客人 {result['stall_customers']} 人，對手 {result['rival_customers']} 人（市占率 {share:.0%}）"]
        for p, q, t in zip(s.products, result["sold"], result["turned_away"]):
            ratio = p["price"] / p["ref_price"]
            result_lines.append(f"{p['name']}：{p['price']} 元（行情的 {ratio:.0%}），賣出 {q}/{p['prep']} 份，"
                                f"剩 {p['prep'] - q} 份，買不到 {t} 人")
        if result["addon_sold"]:
            result_lines.append(f"其中順便加購 {result['addon_sold']} 份")
        r = s.rival
        result_lines.append(f"對手 {r['product']} {r['price']} 元，賣出 {result['rival_customers']} 份"
                            + (f"（促銷：{r['promo_desc']}）" if r["promo"] else ""))
        for line in result_lines:
            print("  " + line)

        # LLM: customer reviews  ->  LLM: sentiment of its own reviews  ->  Python: reputation
        context = status_before + "\n" + "\n".join(f"特殊行動：{e['description']}" for e in s.effects)
        rv = self.ask_llm("reviews", fill(self.prompts["reviews"], context=context, results="\n".join(result_lines)), 900)
        reviews = [x for x in (rv or {}).get("reviews", []) if isinstance(x, dict) and x.get("text")][:6]
        sentiment_text, mean_score = "（沒有評論）", 0.0
        if reviews:
            review_text = "\n".join(f"({i}) [{x.get('segment', '')}] {x['text']}" for i, x in enumerate(reviews))
            st = self.ask_llm("sentiment", fill(self.prompts["sentiment"], reviews=review_text), 400) or {}
            scores = {}
            for item in st.get("scores", []):
                idx, score = to_num(item.get("index")), to_num(item.get("score"))
                if idx is not None and score is not None and 0 <= idx < len(reviews):
                    scores[int(idx)] = (clamp(score, -1, 1), str(item.get("aspect", "其他")))
            print("\n── 顧客評論 ──")
            for i, x in enumerate(reviews):
                score, aspect = scores.get(i, (0.0, "未判斷"))
                x.update({"score": score, "aspect": aspect, "day": s.day})
                face = "😀" if score > 0.3 else ("😠" if score < -0.3 else "😐")
                print(f"  {face} {x.get('reviewer', '路人')}（{x.get('segment', '')}）：{x['text']}")
            mean_score = sum(v[0] for v in scores.values()) / len(scores) if scores else 0.0
            sentiment_text = f"平均情緒分數 {mean_score:+.2f}；" + "、".join(f"{x['aspect']} {x['score']:+.1f}" for x in reviews)
            s.reviews_all.extend(reviews)
        old_rep = s.reputation
        s.reputation = clamp(s.reputation + 10 * mean_score, 0, 100)
        old_rival_rep = r["reputation"]
        if self.diff["rival_dynamic_reputation"]:
            rival_share = 1 - share
            r["reputation"] = clamp(r["reputation"] + 10 * (rival_share - 0.5) + (1 if r["quality"] >= 8 else 0),
                                    *self.bounds["rival_reputation"])
        pause()

        # record the night, then move to tomorrow (so the event / rival / 阿財 can see tonight)
        names = [p["name"] for p in s.products]
        record = {
            "day": s.day, "weather": s.weather["name"], "event": s.event["title"], "decision": decision,
            "intent": d.get("intent_summary", ""), "models": models,
            "prices": {p["name"]: p["price"] for p in s.products},
            "prep": {p["name"]: p["prep"] for p in s.products},
            "sold": dict(zip(names, result["sold"])), "turned_away": dict(zip(names, result["turned_away"])),
            "addon_sold": result["addon_sold"], "ad_budget": s.ad_budget, "traffic": result["traffic"],
            "stall_customers": result["stall_customers"], "rival_customers": result["rival_customers"],
            "products": [{"name": p["name"], "price": p["price"], "prep": p["prep"], "quality": p["quality"]}
                         for p in s.products],
            "effects": [e["description"] for e in s.effects],
            "share": round(share, 3), "rival_price": r["price"], "rival_promo": r["promo"],
            "rival_promo_desc": r["promo_desc"], "rival_advertise": r["advertise"], "rival_quality": r["quality"],
            "rival_reasoning": s.rival_plan.get("reasoning", ""), "rival_comment": s.rival_plan.get("comment", ""),
            "rival_reputation": round(r["reputation"], 1),
            "revenue": round(result["revenue"]), "costs": {k: round(v) for k, v in costs.items()},
            "cost": round(total_cost), "profit": round(profit), "forecast_profit": round(forecast_profit),
            "cash": round(s.cash), "reputation": round(s.reputation, 1), "sentiment": round(mean_score, 2),
            "consulted": s.consult is not None, "directions_given": directions_given,
            "analysis": analysis, "results": result_lines,
        }
        s.history.append(record)

        for e in s.effects:
            e["remaining"] -= 1
        s.effects = [e for e in s.effects if e["remaining"] > 0]
        consult_text = self.consult_text()
        s.consult, s.consult_fee = None, 0
        s.day += 1

        last_night = s.day > self.world["days"]
        bankrupt = not last_night and s.cash < self.world["rent"]
        preview = []
        if last_night:
            tomorrow = "最後一晚已結束。"
        elif bankrupt:
            tomorrow = "最後一晚已結束：現金付不起明天的攤位費，攤位收掉了。"
        else:
            self.note_buffer = []
            preview = self.prepare_night()
            tomorrow = "\n".join(preview)

        # Python ledger, then 阿財 digests everything (including his own directions from yesterday)
        ledger = [f"營收 {money(result['revenue'])}"]
        ledger += [f"{k} {money(v)}" for k, v in costs.items() if v]
        ledger += [f"本晚淨利 {money(profit)}（開市前預估 {money(forecast_profit)}）", f"現金 {money(s.cash)}",
                   f"口碑 {old_rep:.0f} → {s.reputation:.0f}（對手 {old_rival_rep:.0f} → {r['reputation']:.0f}）",
                   f"本晚市占率 {share:.0%}｜累計市占率 {self.cumulative_share():.0%}"]
        last_directions = "\n".join(f"[{x['area']}] {x['hint']}" for x in directions_given) or "（無）"
        rp = self.ask_llm("report", fill(self.prompts["report"], decision=decision, last_directions=last_directions,
                                         consultant=consult_text, ledger="\n".join(ledger),
                                         results="\n".join(result_lines), analysis="\n".join(analysis),
                                         sentiment=sentiment_text, tomorrow=tomorrow), 900) or {}

        print("\n┌──────────── 阿財的簡易財報 ────────────")
        for line in ledger:
            print(f"│ {line}")
        print("└────────────────────────────────────────")
        print(f"\n阿財：{rp.get('summary', '今晚的帳我看過了，數字都在上面。')}")
        if record["consulted"] and rp.get("consultant_comment"):
            print(f"阿財談顧問：{rp['consultant_comment']}")

        record.update({
            "summary": str(rp.get("summary", "")),
            "directions_followed": int(clamp(to_num(rp.get("directions_followed"), 0), 0, 3)),
            "consult_adopted": to_bool(rp.get("consultant_adopted")) if record["consulted"] else None,
            "consult_helpful": to_bool(rp.get("consultant_helpful")) if record["consulted"] else None,
        })

        if preview:
            print("\n── 明晚預告 ──")
            for line in preview:
                print("  " + line)
            for line in self.note_buffer:
                print(line)
            self.note_buffer = None
            s.directions = self.validate_directions(rp.get("directions"), fallback_from=record)
            print("\n💡 阿財：明天可以從這三個方向想想看：")
            for i, x in enumerate(s.directions):
                print(f"  {'①②③'[i]} [{x['area']}] {x['hint']}")
        pause()

        if last_night or bankrupt:
            self.end_game()

    def prepare_night(self, first=False):
        """Python samples the weather; LLM writes an event and the rival reacts; Python clamps both."""
        s, b = self.state, self.bounds
        rng = random.Random(s.seed * 7 + s.day)
        weather = self.world["weather"]
        s.weather = rng.choices(weather, weights=[w["prob"] for w in weather])[0]

        segments = "\n".join(f"- {seg['name']}（{seg['desc']}）" for seg in self.world["segments"])
        last_event = f"{s.event.get('title')}：{s.event.get('description')}" if s.event else "（無）"
        ev = self.ask_llm("event", fill(self.prompts["event"], day=s.day, days=self.world["days"],
                                        weather=s.weather["name"], segments=segments,
                                        history=self.history_text(), last_event=last_event), 500) or {}
        tm = to_num(ev.get("traffic_mult"), 1.0)
        cm = to_num(ev.get("cost_mult"), 1.0)
        if not b["event_traffic_mult"][0] <= tm <= b["event_traffic_mult"][1]:
            self.note(f"事件的人流倍率 {tm} 超出範圍，已調整")
        if not b["event_cost_mult"][0] <= cm <= b["event_cost_mult"][1]:
            self.note(f"事件的成本倍率 {cm} 超出範圍，已調整")
        names = {seg["name"] for seg in self.world["segments"]}
        shift = {}
        for k, v in (ev.get("segment_shift") or {}).items():
            v = to_num(v)
            if k in names and v is not None:
                shift[k] = clamp(v, -b["event_segment_shift"], b["event_segment_shift"])
            else:
                self.note(f"事件裡的客群「{k}」不存在，忽略")
        s.event = {"title": str(ev.get("title") or "平凡的一晚")[:15],
                   "description": str(ev.get("description") or "夜市一如往常地熱鬧。")[:120],
                   "traffic_mult": clamp(tm, *b["event_traffic_mult"]),
                   "cost_mult": clamp(cm, *b["event_cost_mult"]), "segment_shift": shift}

        preview = [f"天氣：{s.weather['name']}", f"事件【{s.event['title']}】{s.event['description']}"]
        if not first:
            preview += self.rival_turn()
        return preview

    def rival_turn(self):
        s, b = self.state, self.bounds
        r = s.rival
        h = s.history[-1]
        player_last = (f"{h['decision']}（淨利 {h['profit']} 元，市占率 {h['share']:.0%}，廣告 {h['ad_budget']} 元，"
                       f"品質 " + "、".join(f"{p['name']} {p['quality']}/10" for p in s.products) + "）")
        last_comment = s.rival_comments[-1] if s.rival_comments else "（還沒說過話）"
        rv = self.ask_llm("competitor", fill(self.prompts["competitor"], rival_stall=r["stall_name"],
                                             rival_owner=r["owner"], rival_personality=r["personality"],
                                             rival_product=r["product"], rival_price=r["price"],
                                             rival_quality=r["quality"], ref_price=r["ref_price"],
                                             style=self.diff["rival_style"], history=self.history_text(),
                                             player_last=player_last, last_comment=last_comment), 400) or {}
        price = to_num(rv.get("price"), r["price"])
        step = self.diff["rival_max_step"]
        lo, hi = b["rival_price_ratio"]
        step_price = clamp(price, r["price"] * (1 - step), r["price"] * (1 + step))
        new_price = clamp(step_price, r["ref_price"] * lo, r["ref_price"] * hi)
        if abs(new_price - price) > 0.5:
            reasons = []
            if abs(step_price - price) > 0.5:
                reasons.append(f"一晚最多只能調整 {step:.0%}")
            if abs(new_price - step_price) > 0.5:
                reasons.append(f"價格必須在行情 {r['ref_price']} 元的 {lo:.0%}～{hi:.0%} 之間")
            self.note(f"對手想把價格改成 {price:.0f} 元，但{'，且'.join(reasons)}，改為 {new_price:.0f} 元")
        old_price = r["price"]
        r["price"] = int(round(new_price))
        r["promo"] = rv.get("promo") is True
        r["promo_desc"] = str(rv.get("promo_desc") or "")[:30] if r["promo"] else ""
        r["advertise"] = rv.get("advertise") is True
        quality = int(r["quality"] + clamp(to_num(rv.get("quality_delta"), 0), -1, 1))
        cap = r.get("quality_cap", b["quality"][1])
        if quality > cap:
            self.note(f"對手的品質已經升到上限 {cap}/10，無法再提升")
        r["quality"] = int(clamp(quality, b["quality"][0], cap))
        comment = str(rv.get("comment") or "……").strip()[:60]
        s.rival_comments.append(comment)
        s.rival_plan = {"reasoning": str(rv.get("reasoning") or "").strip()[:60], "comment": comment}

        change = f"{old_price} → {r['price']} 元" if old_price != r["price"] else f"維持 {r['price']} 元"
        moves = [f"價格 {change}"]
        if r["promo"]:
            moves.append(f"促銷：{r['promo_desc']}")
        if r["advertise"]:
            moves.append("打廣告")
        moves.append(f"品質 {r['quality']}/10")
        return [f"{r['owner']}：「{comment}」", f"{r['stall_name']}：" + "，".join(moves)]

    # ------------------------------------------------------------------ views
    def show_ledger(self):
        s = self.state
        if not s.history:
            pause("\n還沒有營業紀錄。")
            return
        print("\n晚 | 天氣     | 你的客人 | 對手客人 | 市占 | 營收     | 支出     | 淨利     | 現金     | 口碑")
        for h in s.history:
            print(f"{h['day']:>2} | {h['weather']:<6} | {h['stall_customers']:>8} | {h['rival_customers']:>8} | "
                  f"{h['share']:>4.0%} | {h['revenue']:>8,} | {h['cost']:>8,} | {h['profit']:>8,} | "
                  f"{h['cash']:>8,} | {h['reputation']:>4.0f}")
        print(f"累計市占率：{self.cumulative_share():.0%}")
        pause()

    def show_market(self):
        """Only facts a vendor could observe: no model output here (that is what the consultant is for)."""
        s = self.state
        r = s.rival
        print(f"\n天氣：{s.weather['name']}｜事件：{s.event['title']}－{s.event['description']}")
        print("\n今晚的客群：")
        for seg, share in zip(self.world["segments"], self.segment_shares()):
            print(f"  {seg['name']}：約占 {share:.0%}，{seg['desc']}")
        print(f"\n對手「{r['stall_name']}」：{r['product']} {r['price']} 元，品質 {r['quality']}/10，口碑 {r['reputation']:.0f}"
              + (f"，促銷：{r['promo_desc']}" if r["promo"] else "") + ("，有打廣告" if r["advertise"] else ""))
        print(f"你的口碑：{s.reputation:.0f}")
        pause()

    def show_detail(self):
        s = self.state
        if not s.history:
            pause("\n還沒有營業紀錄。")
            return
        h = s.history[-1]
        print(f"\n── 第 {h['day']} 晚的詳細分析（Python 經濟模型） ──")
        print(f"  策略：{h['decision']}")
        print(f"  選用模型：{', '.join(h['models'])}")
        for line in h["analysis"]:
            print("  " + line)
        print("\n  實際結果：")
        for line in h["results"]:
            print("  " + line)
        print(f"  支出明細：" + "、".join(f"{k} {v:,}" for k, v in h["costs"].items() if v))
        pause()

    # ------------------------------------------------------------------ ending
    def end_game(self):
        s = self.state
        g = self.world["goal"]
        start = self.world["start_cash"]
        total_profit = s.cash - start
        bankrupt = s.day <= self.world["days"]
        cum_share = self.cumulative_share()
        reached = s.cash >= g["cash"] and s.reputation >= g["reputation"]
        beat_rival = cum_share >= self.world["challenge_win_share"] and s.reputation > s.rival["reputation"]
        if bankrupt:
            tier = "黯然收攤（現金不夠付攤位費）"
        elif reached and s.difficulty == "challenge" and beat_rival:
            tier = "👑 夜市霸主"
        elif reached:
            tier = "夜市傳奇"
        elif s.cash >= g["cash"] or s.reputation >= g["reputation"]:
            tier = "人氣頭家"
        elif total_profit > 0:
            tier = "苦撐小販"
        else:
            tier = "賠本學經驗"
        final = (f"{self.diff['name']}，營業 {len(s.history)} 晚，最終現金 {s.cash:.0f} 元（起始 {start} 元，"
                 f"總利潤 {total_profit:.0f} 元），口碑 {s.reputation:.0f}/100（對手 {s.rival['reputation']:.0f}），"
                 f"累計市占率 {cum_share:.0%}，結局：{tier}")

        consulted = [h for h in s.history if h.get("consulted")]
        adopted = [h for h in consulted if h.get("consult_adopted")]
        helpful = [h for h in adopted if h.get("consult_helpful")]
        followed = [h.get("directions_followed", 0) for h in s.history]
        advisors = (f"請顧問 {len(consulted)} 次（花了 {money(len(consulted) * self.world['consult_fee'])}），"
                    f"採用 {len(adopted)} 次，其中有幫助 {len(helpful)} 次；"
                    f"阿財每晚的三個方向，平均採用 {sum(followed) / max(len(followed), 1):.1f} 個")

        history = []
        for h in s.history:
            history.append(f"第 {h['day']} 晚｜{h['weather']}｜事件：{h['event']}｜策略：{h['decision']}｜"
                           f"客人 {h['stall_customers']} 人（市占率 {h['share']:.0%}）｜淨利 {h['profit']} 元｜"
                           f"口碑 {h['reputation']:.0f}｜{'有請顧問' if h.get('consulted') else '沒請顧問'}｜"
                           f"阿財：{h.get('summary', '')}")
        picked = sorted(s.reviews_all, key=lambda x: x.get("score", 0))
        picked = (picked[:2] + picked[-2:]) if len(picked) > 4 else picked
        reviews = "\n".join(f"第 {x['day']} 晚 {x.get('reviewer', '')}：{x['text']}" for x in picked)
        stall = f"「{s.stall_name}」，賣" + "、".join(p["name"] for p in s.products) + f"；難度：{self.diff['name']}"
        fr = self.ask_llm("final_review", fill(self.prompts["final_review"], days=len(s.history), stall=stall,
                                               history="\n".join(history), reviews=reviews or "（無）",
                                               rival_comments="\n".join(s.rival_comments) or "（無）",
                                               advisors=advisors, final=final), 2000) or {}
        stars = int(clamp(to_num(fr.get("stars"), 3), 1, 5))

        lines = ["=" * 60, f"夜市頭家：七夜創業記　｜　{s.stall_name}　｜　{self.diff['name']}", "=" * 60, "",
                 f"《{fr.get('column_title', '夜市回顧')}》", "", str(fr.get("column", "（部落客臨時有事，沒寫專欄。）")), "",
                 f"稱號：{fr.get('title', '無名頭家')}", f"評價：{'★' * stars}{'☆' * (5 - stars)}",
                 f"一句話：{fr.get('one_line', '')}", "", "-" * 60, f"結局：{tier}", final]
        if s.difficulty == "challenge":
            lines.append(f"打敗對手的條件：累計市占率 {cum_share:.0%}（需 {self.world['challenge_win_share']:.0%} 以上）、"
                         f"口碑 {s.reputation:.0f} vs 對手 {s.rival['reputation']:.0f} → {'達成' if beat_rival else '未達成'}")
        lines += ["", "每晚淨利（█ 賺 ░ 賠）："]
        scale = max([abs(h["profit"]) for h in s.history] + [1])
        for h in s.history:
            lines.append(f"  第 {h['day']} 晚 {h['profit']:>8,} 元 {ascii_bar(h['profit'], scale)}")
        lines.append(f"\n現金累積（目標 {g['cash']:,} 元，以 ┃ 標示）：")
        cash_points = [("開張", start)] + [(f"第 {h['day']} 晚", h["cash"]) for h in s.history]
        cash_scale = max([abs(c) for _, c in cash_points] + [g["cash"]])
        goal_pos = int(round(g["cash"] / cash_scale * 30))
        for label, cash in cash_points:
            bar = ascii_bar(cash, cash_scale).ljust(30)
            bar = bar[:goal_pos] + "┃" + bar[goal_pos + 1:] if goal_pos < 30 else bar + "┃"
            lines.append(f"  {label:<5} {cash:>8,} 元 {bar}")
        lines += ["", "每晚雙方的決策："]
        for h in s.history:
            lines += self.decision_lines(h)
        lines.append("\n開市前預估 vs 實際淨利（Python 模型的準確度）：")
        for h in s.history:
            lines.append(f"  第 {h['day']} 晚：預估 {h['forecast_profit']:>8,}　實際 {h['profit']:>8,}　"
                         f"市占率 {h['share']:.0%}　天氣 {h['weather']}　事件 {h['event']}")
        lines += ["", "顧問與阿財：", "  " + advisors, "", "對手說過的話："]
        lines += [f"  第 {i + 2} 晚前：「{c}」" for i, c in enumerate(s.rival_comments)]
        st = s.stats
        lines += ["", "LLM 使用統計（寫報告用）：",
                  "  呼叫次數：" + "、".join(f"{k} {v}" for k, v in st["calls"].items()),
                  f"  JSON 解析失敗後重問：{st['json_retry']} 次；重問仍失敗：{st['json_fail']} 次",
                  f"  Python 修正 LLM 數值或決策：{st['python_clamps']} 次",
                  f"  阿財的方向違規出現數字：{st['directions_with_digits']} 次", ""]
        summary = "\n".join(lines)
        write_txt(self.summary_file, summary)
        print("\n" + summary)
        s.ended = True
        s.save()

        log_file = os.path.join(self.output_dir, f"daily_log_{self.save_id}.csv")
        curve_file = os.path.join(self.output_dir, f"profit_curve_{self.save_id}.svg")
        self.write_daily_log(log_file)
        write_txt(curve_file, self.profit_curve_svg(tier))
        print("\n這一局的輸出資料都在 " + self.output_dir + " 資料夾：")
        print(f"  {self.summary_file}：回顧（專欄、結局、雙方決策、統計）")
        print(f"  {log_file}：每晚雙方決策與盈虧（可用 Excel 開啟）")
        print(f"  {curve_file}：盈利曲線圖（可用瀏覽器開啟）")
        print(f"  {s.save_file}：最終遊戲狀態")
        print(f"  {self.trace_file}：每次呼叫 LLM 的紀錄")
        pause()

    # ------------------------------------------------------------------ output files
    @staticmethod
    def player_text(h):
        items = "、".join(f"{p['name']} {p['price']} 元／備料 {p['prep']}／品質 {p['quality']}"
                         for p in h.get("products", []))
        extra = [f"廣告每晚 {h['ad_budget']:,} 元"]
        if h.get("effects"):
            extra.append("特殊行動：" + "、".join(h["effects"]))
        if h.get("consulted"):
            extra.append("有請顧問")
        return items, "，".join(extra)

    @staticmethod
    def rival_text(h):
        parts = [f"{h['rival_price']} 元", f"品質 {h.get('rival_quality', '-')}"]
        parts.append(f"促銷：{h['rival_promo_desc']}" if h.get("rival_promo") else "無促銷")
        parts.append("有打廣告" if h.get("rival_advertise") else "沒打廣告")
        return "，".join(parts)

    def decision_lines(self, h):
        items, extra = self.player_text(h)
        lines = [f"  第 {h['day']} 晚（{h['weather']}｜{h['event']}）",
                 f"    你　：{h['decision']}",
                 f"          → {items}；{extra}",
                 f"    對手：{self.rival_text(h)}"]
        if h.get("rival_reasoning"):
            lines.append(f"          盤算：{h['rival_reasoning']}")
        if h.get("rival_comment"):
            lines.append(f"          嗆聲：「{h['rival_comment']}」")
        lines.append(f"    結果：你的客人 {h['stall_customers']} 人 vs 對手 {h['rival_customers']} 人"
                     f"（市占率 {h['share']:.0%}），淨利 {h['profit']:,} 元，現金 {h['cash']:,} 元")
        return lines

    def write_daily_log(self, file):
        header = ["晚", "天氣", "事件", "玩家策略（原文）", "玩家商品（價格／備料／品質）", "玩家廣告", "特殊行動",
                  "請顧問", "對手價格", "對手品質", "對手促銷", "對手廣告", "對手盤算", "對手發言", "夜市人流",
                  "你的客人", "對手客人", "市占率", "營收", "支出", "淨利", "開市前預估淨利", "現金", "口碑",
                  "對手口碑", "阿財總結"]
        with open(file, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for h in self.state.history:
                items, _ = self.player_text(h)
                writer.writerow([
                    h["day"], h["weather"], h["event"], h["decision"], items, h["ad_budget"],
                    "、".join(h.get("effects", [])), "是" if h.get("consulted") else "否",
                    h["rival_price"], h.get("rival_quality", ""), h.get("rival_promo_desc", "") if h.get("rival_promo") else "",
                    "是" if h.get("rival_advertise") else "否", h.get("rival_reasoning", ""), h.get("rival_comment", ""),
                    h["traffic"], h["stall_customers"], h["rival_customers"], f"{h['share']:.1%}", h["revenue"],
                    h["cost"], h["profit"], h["forecast_profit"], h["cash"], h["reputation"],
                    h.get("rival_reputation", ""), h.get("summary", ""),
                ])

    def profit_curve_svg(self, tier):
        """A dependency-free SVG with three panels: nightly profit, cash, and market share."""
        s, g = self.state, self.world["goal"]
        hist = s.history
        days = [f"第{h['day']}晚" for h in hist]
        width, left, right, panel_h, top_pad = 880, 90, 40, 230, 90
        plot_w = width - left - right
        font = "font-family='PingFang TC, Microsoft JhengHei, Noto Sans CJK TC, sans-serif'"

        def esc(text):
            return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        def panel(y0, title, labels, values, color, refs=(), percent=False, color_neg=None):
            out = [f"<text x='{left}' y='{y0 - 12}' font-size='16' font-weight='bold' fill='#222' {font}>{esc(title)}</text>"]
            plot_h = panel_h - 70
            raw_lo = min(list(values) + [r[0] for r in refs] + [0])
            raw_hi = max(list(values) + [r[0] for r in refs] + [0])
            span = (raw_hi - raw_lo) or 1
            magnitude = 10 ** math.floor(math.log10(span / 4))
            step = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= span / 4)
            lo = math.floor(raw_lo / step) * step
            hi = math.ceil(raw_hi / step) * step
            if raw_hi > hi - step * 0.3:
                hi += step  # room for the value labels above the highest point
            if raw_lo < 0 and raw_lo < lo + step * 0.3:
                lo -= step  # room for labels below the lowest negative point
            n = len(values)

            def x(i):
                return left + (plot_w * (i + 0.5) / n if n else 0)

            def y(v):
                return y0 + plot_h * (1 - (v - lo) / (hi - lo))

            out.append(f"<rect x='{left}' y='{y0}' width='{plot_w}' height='{plot_h}' fill='#fafafa' stroke='#ddd'/>")
            for k in range(int(round((hi - lo) / step)) + 1):
                v = lo + step * k
                text = f"{v:.0%}" if percent else f"{v:,.0f}"
                out.append(f"<line x1='{left}' x2='{left + plot_w}' y1='{y(v):.1f}' y2='{y(v):.1f}' stroke='#eee'/>")
                out.append(f"<text x='{left - 8}' y='{y(v) + 4:.1f}' font-size='11' text-anchor='end' fill='#888' {font}>{text}</text>")
            if lo < 0 < hi:
                out.append(f"<line x1='{left}' x2='{left + plot_w}' y1='{y(0):.1f}' y2='{y(0):.1f}' stroke='#999'/>")
            for value, label, ref_color in refs:
                out.append(f"<line x1='{left}' x2='{left + plot_w}' y1='{y(value):.1f}' y2='{y(value):.1f}' "
                           f"stroke='{ref_color}' stroke-dasharray='6,4'/>")
                out.append(f"<text x='{left + 6}' y='{y(value) - 5:.1f}' font-size='11' text-anchor='start' "
                           f"fill='{ref_color}' {font}>{esc(label)}</text>")
            points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
            if n > 1:
                out.append(f"<polyline points='{points}' fill='none' stroke='{color}' stroke-width='2.5'/>")
            for i, v in enumerate(values):
                c = color_neg if (color_neg and v < 0) else color
                text = f"{v:.0%}" if percent else f"{v:,.0f}"
                out.append(f"<circle cx='{x(i):.1f}' cy='{y(v):.1f}' r='4.5' fill='{c}'/>")
                label_y = y(v) + 18 if v < 0 else y(v) - 10
                out.append(f"<text x='{x(i):.1f}' y='{label_y:.1f}' font-size='11' text-anchor='middle' fill='{c}' {font}>{text}</text>")
            for i, label in enumerate(labels):
                out.append(f"<text x='{x(i):.1f}' y='{y0 + plot_h + 18}' font-size='12' text-anchor='middle' fill='#555' {font}>{esc(label)}</text>")
            return out

        share_refs = [(0.5, "50%", "#999")]
        if s.difficulty == "challenge":
            share_refs.append((self.world["challenge_win_share"], f"挑戰級目標 {self.world['challenge_win_share']:.0%}", "#EF6C00"))
        panels = [
            ("每晚淨利（元）", days, [h["profit"] for h in hist], "#2E7D32", (), False, "#C62828"),
            ("現金累積（元）", ["開張"] + days, [self.world["start_cash"]] + [h["cash"] for h in hist], "#1565C0",
             [(g["cash"], f"目標 {g['cash']:,} 元", "#EF6C00")], False, None),
            ("你的市占率（以客人數計算）", days, [h["share"] for h in hist], "#6A1B9A", share_refs, True, None),
        ]
        height = top_pad + panel_h * len(panels) + 20
        body = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
                f"<rect width='{width}' height='{height}' fill='white'/>",
                f"<text x='{left}' y='34' font-size='22' font-weight='bold' fill='#222' {font}>"
                f"夜市頭家：{esc(s.stall_name)} 的七夜盈利曲線</text>",
                f"<text x='{left}' y='60' font-size='13' fill='#555' {font}>{esc(self.diff['name'])}｜結局：{esc(tier)}｜"
                f"最終現金 {s.cash:,.0f} 元｜口碑 {s.reputation:.0f}｜累計市占率 {self.cumulative_share():.0%}</text>"]
        for i, (title, labels, values, color, refs, percent, neg) in enumerate(panels):
            body += panel(top_pad + 20 + i * panel_h, title, labels, values, color, refs, percent, neg)
        body.append("</svg>")
        return "\n".join(body)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, default="lab2_2_config.json")
    arg = parser.parse_args()

    config = Config(arg.config_file)
    if not config.mock:
        openai.api_key = os.environ.get("OPENAI_API_KEY") or input("OpenAI API Key: ").strip()

    game = Game(config)
    game.run_start()


if __name__ == "__main__":
    main()
    sys.exit()
