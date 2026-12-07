"""Shared data-quality rules used by analyze.py and clean.py."""
import json
import re

from gold import INTENTS, norm_json, parse_math_answer, solve

EXTRACTION_KEYS = ["product", "quantity", "city", "delivery_date"]
REFUSAL = re.compile(r"as an ai language model|i'm sorry, but i cannot|i am unable to provide|i cannot assist", re.I)
FOREIGN_MATH = re.compile(r"^(La réponse est|La respuesta es|Die Antwort ist)", re.M)

# Translated intent labels -> English label (one-to-one, nothing is lost)
LABEL_FIX = {
    "bestellstatus": "order_status", "estado_del_pedido": "order_status", "statut_commande": "order_status",
    "produktfrage": "product_question", "question_produit": "product_question", "pregunta_producto": "product_question",
    "cancelar_pedido": "cancel_order",
    "solicitud_reembolso": "refund_request", "rueckerstattung": "refund_request",
    "parler_a_un_agent": "speak_to_agent",
    "problema_tecnico": "technical_issue", "probleme_technique": "technical_issue",
    "rechnungsproblem": "billing_issue",
}
# Translated extraction keys (French / Spanish / German) -> English key
KEY_FIX = {
    "produit": "product", "producto": "product", "produkt": "product",
    "quantite": "quantity", "cantidad": "quantity", "menge": "quantity",
    "ville": "city", "ciudad": "city", "stadt": "city",
    "date_livraison": "delivery_date", "fecha_entrega": "delivery_date", "lieferdatum": "delivery_date",
}

# Personal data in customer messages
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}(?:\.[A-Za-z]{2,})*")
PHONE = re.compile(r"\+\d[\d\s()-]{7,}\d")
NAME = re.compile(r"(This is |Contact: )([A-Z][a-z]+ [A-Z][a-z]+)")


def message(instruction: str) -> str:
    return instruction.split("\n\n", 1)[1]


def has_pii(text: str) -> bool:
    return bool(EMAIL.search(text) or PHONE.search(text) or NAME.search(text))


def mask_pii(text: str) -> str:
    text = EMAIL.sub("[EMAIL]", text)
    text = PHONE.sub("[PHONE]", text)
    text = NAME.sub(lambda m: m.group(1) + "[NAME]", text)
    return text


def norm_text(instruction: str) -> str:
    """Normalised message for duplicate and test-overlap matching:
    lowercase, no greeting / sign-off / contact details / punctuation."""
    s = message(instruction)
    s = re.sub(r"(Please email me at|My email is|My number is|or call|This is|Contact:).*$", "", s)
    s = s.lower()
    s = re.sub(r"^(message|request|problem): ", "", s)
    s = re.sub(r"^(?:(?:hi there|hi|hello|hey|there|good morning),? )+", "", s)   # greetings can be stacked
    s = re.sub(r"[^\w# ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"( (thanks|thank you|please help|pls help|cheers))+$", "", s)
    return s


def compact(obj) -> str:
    """Same JSON style as the clean rows: no spaces."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def classify(r: dict) -> str:
    """One problem category per row ('ok' when the response is correct)."""
    task, resp = r["task"], r["response"]
    if not resp.strip():
        return "empty"
    if REFUSAL.search(resp):
        return "refusal"
    gold = solve(task, r["instruction"])
    if task == "intent":
        if resp not in INTENTS:
            return "translated_label" if resp in LABEL_FIX else "invalid_label"
        return "ok" if resp == gold else "wrong_label"
    if task == "math":
        if FOREIGN_MATH.search(resp):
            return "foreign_math"
        ans = parse_math_answer(resp)
        if ans is None:
            return "truncated"
        return "ok" if abs(ans - gold) <= 0.01 else "wrong_math"
    try:
        obj = json.loads(resp)
    except json.JSONDecodeError:
        return "truncated"
    if task == "extraction" and set(obj) != set(EXTRACTION_KEYS):
        return "translated_keys" if set(obj) <= set(KEY_FIX) else "invalid_keys"
    return "ok" if norm_json(obj) == norm_json(gold) else "wrong_value"


def wrong_detail(r: dict) -> str:
    """Human-readable reason for a row whose answer disagrees with the checker."""
    task, gold = r["task"], solve(r["task"], r["instruction"])
    if task == "intent":
        return f"wrong intent label: '{r['response']}', message is {gold}"
    if task == "math":
        return f"wrong final answer: {parse_math_answer(r['response'])}, correct is {gold}"
    obj = json.loads(r["response"])
    if task == "tool_call":
        if obj["tool"] != gold["tool"]:
            return f"wrong tool: {obj['tool']}, request needs {gold['tool']}"
        diffs = [f"{k}={obj['arguments'].get(k)!r} (should be {v!r})"
                 for k, v in gold["arguments"].items() if norm_json(obj["arguments"].get(k)) != norm_json(v)]
        return "wrong tool arguments: " + ", ".join(diffs)
    diffs = [f"{k}={obj.get(k)!r} (should be {v!r})" for k, v in gold.items()
             if norm_json(obj.get(k)) != norm_json(v)]
    return "wrong extracted value: " + ", ".join(diffs)
