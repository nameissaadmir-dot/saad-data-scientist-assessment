"""Rule-based reference solver for the four tasks.

The data is generated from a small set of templates, so a deterministic parser
can recompute the expected answer from the instruction alone. We use it ONLY as
a data-quality checker: if a training row's response disagrees with the parser,
the row is flagged. The rules were written by reading raw_train.jsonl; test.jsonl
was not used to build them (we only report the checker's agreement on test once,
at the end, as a sanity check).
"""
import json
import re
from datetime import date

INTENTS = ["order_status", "cancel_order", "refund_request", "change_address",
           "product_question", "technical_issue", "billing_issue", "speak_to_agent"]

PRODUCTS = {  # surface form (lowercase, singular or plural) -> canonical
    "desk lamp": "desk lamp", "desk lamps": "desk lamp",
    "webcam": "webcam", "webcams": "webcam",
    "office chair": "office chair", "office chairs": "office chair",
    "wireless mouse": "wireless mouse", "wireless mice": "wireless mouse",
    "docking station": "docking station", "docking stations": "docking station",
    "external ssd": "external SSD", "external ssds": "external SSD",
    "standing desk": "standing desk", "standing desks": "standing desk",
    "headset": "headset", "headsets": "headset",
    "mechanical keyboard": "mechanical keyboard", "mechanical keyboards": "mechanical keyboard",
    "laptop stand": "laptop stand", "laptop stands": "laptop stand",
    "usb-c cable": "USB-C cable", "usb-c cables": "USB-C cable",
    "monitor arm": "monitor arm", "monitor arms": "monitor arm",
}
CITIES = ["Abu Dhabi", "Riyadh", "Toronto", "Singapore", "Dubai", "London", "Karachi",
          "Sylhet", "Chittagong", "Lahore", "Islamabad", "Manila", "Cebu", "Doha",
          "Jeddah", "Dhaka"]
NUMWORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}
CURRENCIES = {
    "usd": "USD", "us dollars": "USD", "us dollar": "USD", "dollars": "USD",
    "eur": "EUR", "euros": "EUR", "euro": "EUR",
    "gbp": "GBP", "british pounds": "GBP", "pounds": "GBP",
    "sar": "SAR", "saudi riyals": "SAR",
    "php": "PHP", "philippine pesos": "PHP",
    "cad": "CAD", "canadian dollars": "CAD",
    "pkr": "PKR", "pakistani rupees": "PKR",
    "aed": "AED", "uae dirhams": "AED", "emirati dirhams": "AED", "dirhams": "AED",
    "bdt": "BDT", "bangladeshi taka": "BDT", "taka": "BDT",
    "inr": "INR", "indian rupees": "INR",
    "sgd": "SGD", "singapore dollars": "SGD",
    "qar": "QAR", "qatari riyals": "QAR",
    "jpy": "JPY", "japanese yen": "JPY", "yen": "JPY",
}


def body(instruction: str) -> str:
    """The part of the instruction after the fixed task header."""
    part = re.sub(r"\s+", " ", instruction.split("\n\n", 1)[1]).strip()
    return part.split(": ", 1)[1] if ": " in part[:12] else part


# ---------------------------------------------------------------- dates / times
def parse_date(text: str):
    t = text.lower()
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        y, mo, d = map(int, m.groups())
        return date(y, mo, d).isoformat()
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", t)  # dd/mm/yyyy (all such rows have day first)
    if m:
        d, mo, y = map(int, m.groups())
        return date(y, mo, d).isoformat()
    mn = "|".join(MONTHS)
    m = re.search(rf"\b({mn}) (\d{{1,2}}),? (\d{{4}})", t)
    if m:
        return date(int(m.group(3)), MONTHS[m.group(1)], int(m.group(2))).isoformat()
    m = re.search(rf"\b(\d{{1,2}}) ({mn}),? (\d{{4}})", t)
    if m:
        return date(int(m.group(3)), MONTHS[m.group(2)], int(m.group(1))).isoformat()
    return None


def parse_time(text: str):
    t = text.lower()
    m = re.search(r"\b(\d{1,2}):(\d{2})\s*(am|pm)\b", t)
    if m:
        h, mi, ap = int(m.group(1)), int(m.group(2)), m.group(3)
        if ap == "pm" and h != 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        return f"{h:02d}:{mi:02d}"
    m = re.search(r"\b(?:at|,)\s*(\d{1,2}):(\d{2})\b", t)
    if m:
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    return None


def find_city(text: str):
    for c in CITIES:
        if c.lower() in text.lower():
            return c
    return None


def find_product(text: str):
    t = text.lower()
    for k in sorted(PRODUCTS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(k)}\b", t):
            return PRODUCTS[k]
    return None


# ---------------------------------------------------------------- task solvers
INTENT_RULES = [  # order matters: first match wins
    ("speak_to_agent", r"real person|human agent|customer service representative|support staff|phone number where i can talk"),
    ("change_address", r"wrong street|shipping address|delivery address|to my office in|instead of my home address"),
    ("cancel_order", r"\bcancel\b|stop order|by mistake"),
    ("refund_request", r"refund|money back"),
    ("billing_issue", r"charged|charge i don't recognise|extra fee|discount code|unpaid|invoice"),
    ("technical_issue", r"app crashes|can't log in|driver won't install|won't connect|keeps disconnecting"),
    ("order_status", r"status of order|where is my order|tracking|shipped yet|be delivered to"),
    ("product_question", r"in stock|warranty|difference between|work with a mac|available in|how heavy"),
]


def solve_intent(instruction: str):
    t = body(instruction).lower()
    for label, pat in INTENT_RULES:
        if re.search(pat, t):
            return label
    return None


def solve_extraction(instruction: str):
    t = body(instruction)
    tl = t.lower()
    qty = None
    m = re.search(r"quantity (\d+)|(\d+) x |\b(?:ship|send|order|deliver|needs|need) (\d+)\b", tl)
    if m:
        qty = int(next(g for g in m.groups() if g))
    else:
        m = re.search(r"\b(?:need|needs) (" + "|".join(NUMWORDS) + r")\b", tl)
        if m:
            qty = NUMWORDS[m.group(1)]
    out = {"product": find_product(t), "quantity": qty, "city": find_city(t),
           "delivery_date": parse_date(t)}
    return out if all(v is not None for v in out.values()) else None


def solve_tool_call(instruction: str):
    t = body(instruction)
    tl = t.lower()
    if re.search(r"weather|rain|umbrella|forecast", tl):
        c, d = find_city(t), parse_date(t)
        return {"tool": "get_weather", "arguments": {"city": c, "date": d}} if c and d else None
    if re.search(r"meeting|call with|time with", tl):
        m = re.search(r"(?:with) ([A-Z][a-z]+ [A-Z][a-z]+)", t)
        d, tm = parse_date(t), parse_time(t)
        if m and d and tm:
            return {"tool": "book_meeting", "arguments": {"person": m.group(1), "date": d, "time": tm}}
        return None
    if re.search(r"order", tl):
        m = re.search(r"#?\b([A-Za-z]\d{5})\b", t)
        return {"tool": "get_order_status", "arguments": {"order_id": m.group(1).upper()}} if m else None
    # currency
    names = "|".join(sorted(CURRENCIES, key=len, reverse=True))
    m = re.search(rf"(\d+(?:\.\d+)?) ({names})\b.*?\b(?:in|to|many) ({names})\b", tl)
    if m:
        amt = float(m.group(1))
        amt = int(amt) if amt.is_integer() else amt
        return {"tool": "convert_currency",
                "arguments": {"amount": amt, "from": CURRENCIES[m.group(2)], "to": CURRENCIES[m.group(3)]}}
    return None


def r2(x):
    return round(x + 1e-9, 2)


def solve_math(instruction: str):
    t = body(instruction).lower()
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)]
    if "requests per minute" in t:
        return r2(nums[0] * 60 * nums[1])
    if "tip and split" in t:
        return r2(nums[0] * (1 + nums[1] / 100) / nums[2])
    if "average number of chats" in t:
        return r2(sum(nums[:3]) / 3)
    if "by what percentage" in t:
        a, b = nums[0], nums[1]
        return r2(abs(b - a) / a * 100)
    if "delivery fee" in t:
        return r2(nums[0] * nums[1] + nums[2])
    if "discount code" in t:
        return r2(nums[0] * nums[1] * (1 - nums[2] / 100))
    return None


def solve(task: str, instruction: str):
    return {"intent": solve_intent, "extraction": solve_extraction,
            "tool_call": solve_tool_call, "math": solve_math}[task](instruction)


# ---------------------------------------------------------------- answer parsing / scoring
def parse_math_answer(text: str):
    m = re.findall(r"^\s*Answer:\s*(-?[\d,]*\.?\d+)\s*%?\s*$", text, flags=re.M)
    if not m:
        return None
    return float(m[-1].replace(",", ""))


def parse_json(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def norm_json(obj):
    """Canonical form for comparing JSON answers: numbers as float, strings stripped."""
    if isinstance(obj, dict):
        return {str(k).strip(): norm_json(v) for k, v in obj.items()}
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float)):
        return float(obj)
    if isinstance(obj, str):
        s = obj.strip()
        try:
            return float(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else s
        except ValueError:
            return s
    return obj


def is_correct(task: str, output: str, reference: str) -> bool:
    """Exact-match scoring used for evaluation (strict about content, lenient about whitespace)."""
    if task == "intent":
        return output.strip().strip(".").strip().lower() == reference.strip().lower()
    if task == "math":
        a, b = parse_math_answer(output), parse_math_answer(reference)
        return a is not None and b is not None and abs(a - b) <= 0.01
    a, b = parse_json(output), parse_json(reference)
    return a is not None and norm_json(a) == norm_json(b)
