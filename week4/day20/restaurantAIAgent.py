"""Restaurant AI agent: LangGraph + Groq. Run: python restaurant_agent.py"""
import json
import os
import random
import sqlite3
import uuid
from typing import TypedDict

from dotenv import load_dotenv
from groq import Groq, GroqError
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

# ---------------- Config ----------------
load_dotenv()
MODEL = "qwen/qwen3.8-27b"
DB_FILE = "restaurant.db"
MAX_TURNS = 4            # customer messages allowed while ordering
MAX_SERVE_TRIES = 3
MANAGER_LIMIT = 1000     # bills above this need manager approval
GST = 0.05
KITCHEN_FAIL_RATE = 0.10  # simulated problems
SERVE_FAIL_RATE = 0.15

MENU_SEED = [  # name, price, stock
    ("Margherita Pizza", 250, 5), ("Veg Burger", 120, 8),
    ("Paneer Tikka", 220, 3), ("Masala Dosa", 150, 4), ("Cold Coffee", 90, 10),
]


# ---------------- Database ----------------
def db():
    return sqlite3.connect(DB_FILE)


def init_db():
    with db() as con:
        con.execute("CREATE TABLE IF NOT EXISTS menu(name TEXT PRIMARY KEY, price INT, stock INT)")
        con.execute("CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY, items TEXT, total REAL, status TEXT)")
        con.executemany("INSERT OR IGNORE INTO menu VALUES(?,?,?)", MENU_SEED)


def get_menu() -> dict:
    with db() as con:
        return {n: {"price": p, "stock": s} for n, p, s in con.execute("SELECT * FROM menu")}


def reserve_stock(cart: dict) -> bool:
    """All items are reserved, or none. Safe if two customers order together."""
    con = db()
    try:
        with con:
            for name, qty in cart.items():
                cur = con.execute("UPDATE menu SET stock=stock-? WHERE name=? AND stock>=?", (qty, name, qty))
                if cur.rowcount == 0:
                    raise ValueError(name)
        return True
    except ValueError:
        return False
    finally:
        con.close()


def release_stock(cart: dict):
    with db() as con:
        for name, qty in cart.items():
            con.execute("UPDATE menu SET stock=stock+? WHERE name=?", (qty, name))


def save_order(state, status: str):
    with db() as con:
        con.execute("INSERT OR REPLACE INTO orders VALUES(?,?,?,?)",
                    (state["order_id"], json.dumps(state["cart"]), state["total"], status))


# ---------------- LLM ----------------
def understand(text: str, cart: dict) -> dict:
    """LLM turns free text into JSON. It never decides price or stock."""
    system = f"""You are a restaurant waiter. Menu (with live stock): {json.dumps(get_menu())}
Customer's cart: {json.dumps(cart)}
Reply only with JSON:
{{"intent": "update" | "checkout" | "cancel" | "question",
  "changes": [{{"name": "exact menu name", "quantity": 2}}],
  "reply": "short friendly reply"}}
"changes" holds the NEW final quantity of each item the customer changed (0 removes it).
For "add one more", add to the cart quantity. If a dish is not on the menu, keep its name.
Use "checkout" when they say they are done. Never claim the order is placed."""
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=20, max_retries=2)
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
            response_format={"type": "json_object"},
            reasoning_effort="none",
        )
        data = json.loads(response.choices[0].message.content)
        changes = {c["name"]: int(c["quantity"]) for c in data.get("changes", [])}
        return {"intent": data["intent"], "changes": changes, "reply": str(data.get("reply", ""))}
    except (GroqError, ValueError, KeyError, TypeError) as error:
        print(f"[log] LLM error: {error}")
        return {"intent": "question", "changes": {}, "reply": "Sorry, I didn't get that. Please say it again."}


# ---------------- State ----------------
class State(TypedDict):
    order_id: str
    cart: dict
    total: float
    user_text: str
    message: str       # what the waiter says next
    turns: int
    serve_tries: int
    status: str        # used for routing


def bill(cart: dict) -> float:
    menu = get_menu()
    return round(sum(menu[n]["price"] * q for n, q in cart.items()) * (1 + GST), 2)


# ---------------- Nodes ----------------
# interrupt() pauses the graph to wait for a human. On resume the node runs
# again from the top, so keep LLM calls and DB writes out of these nodes
# (or place them after the interrupt).

def take_order(state: State):
    menu = "\n".join(f"  {n}: Rs {d['price']} ({d['stock']} left)" for n, d in get_menu().items())
    text = interrupt(f"{state['message']}\n\nMENU\n{menu}\nCart: {state['cart'] or 'empty'}"
                     "\nTell me what you want ('done' to checkout, 'cancel' to leave)")
    return {"user_text": text, "turns": state["turns"] + 1}


def update_cart(state: State):
    result = understand(state["user_text"], state["cart"])
    cart, menu, problems = dict(state["cart"]), get_menu(), []

    for name, qty in result["changes"].items():
        if name not in menu:
            problems.append(f"{name} is not on our menu.")
        elif qty > menu[name]["stock"]:
            problems.append(f"Only {menu[name]['stock']} {name} available.")
        elif qty <= 0:
            cart.pop(name, None)
        else:
            cart[name] = qty

    message = " ".join(problems) or result["reply"]
    out_of_turns = state["turns"] >= MAX_TURNS

    if result["intent"] == "cancel":
        status = "cancel"
    elif cart and not problems and (result["intent"] == "checkout" or out_of_turns):
        status = "checkout"
    elif out_of_turns:
        status = "cancel"
        message = "Order limit reached."
    else:
        status = "more"
    return {"cart": cart, "message": message, "status": status}


def confirm(state: State):
    total = bill(state["cart"])
    answer = interrupt(f"Your order: {state['cart']}\nTotal with GST: Rs {total}\nConfirm? (yes/no)")
    if answer.strip().lower() not in ("yes", "y"):
        status = "more" if state["turns"] < MAX_TURNS else "cancel"
        return {"status": status, "message": "Okay, what would you like to change?"}
    return {"total": total, "status": "approval" if total > MANAGER_LIMIT else "reserve"}


def manager_approval(state: State):
    answer = interrupt(f"[MANAGER] Large order {state['order_id']}: Rs {state['total']}. Approve? (yes/no)")
    if answer.strip().lower() in ("yes", "y"):
        return {"status": "reserve"}
    return {"status": "cancel", "message": "The manager could not approve this order."}


def reserve(state: State):
    if reserve_stock(state["cart"]):
        save_order(state, "confirmed")
        return {"status": "cook"}
    return {"status": "more", "cart": {}, "message": "Sorry, some items just sold out. Please order again."}


def cook(state: State):
    print(f"[kitchen] Cooking {state['cart']}...")
    if random.random() < KITCHEN_FAIL_RATE:
        release_stock(state["cart"])
        save_order(state, "kitchen_failed")
        return {"status": "more", "cart": {}, "turns": 0,
                "message": "Sorry, the kitchen could not make your order. You have not been charged."}
    save_order(state, "cooked")
    return {"status": "serve"}


def serve(state: State):
    tries = state["serve_tries"] + 1
    if random.random() < SERVE_FAIL_RATE:
        print("[floor] Serving failed (plate fell / food undercooked).")
        # a replacement dish uses fresh ingredients
        if tries < MAX_SERVE_TRIES and reserve_stock(state["cart"]):
            return {"serve_tries": tries, "status": "cook"}
        save_order(state, "failed")
        return {"serve_tries": tries, "status": "cancel",
                "message": "We could not serve your order. You will not be charged."}
    save_order(state, "served")
    return {"status": "done", "message": f"Order served! Please pay Rs {state['total']}. Enjoy your meal."}


def finish(state: State):
    print(f"\nWaiter: {state['message'] or 'Order cancelled. Visit again!'}")
    return {}


# ---------------- Graph ----------------
def build_graph():
    g = StateGraph(State)
    for node in (take_order, update_cart, confirm, manager_approval, reserve, cook, serve, finish):
        g.add_node(node.__name__, node)

    def route(mapping):
        return lambda state: mapping[state["status"]]

    def connect(source, mapping):
        g.add_conditional_edges(source, route(mapping), list(mapping.values()))

    g.add_edge(START, "take_order")
    g.add_edge("take_order", "update_cart")
    connect("update_cart", {"more": "take_order", "checkout": "confirm", "cancel": "finish"})
    connect("confirm", {"more": "take_order", "approval": "manager_approval",
                        "reserve": "reserve", "cancel": "finish"})
    connect("manager_approval", {"reserve": "reserve", "cancel": "finish"})
    connect("reserve", {"cook": "cook", "more": "take_order"})
    connect("cook", {"serve": "serve", "more": "take_order"})
    connect("serve", {"cook": "cook", "done": "finish", "cancel": "finish"})
    g.add_edge("finish", END)
    return g.compile(checkpointer=InMemorySaver())


def main():
    init_db()
    graph = build_graph()
    order_id = "ORD-" + uuid.uuid4().hex[:6]
    config = {"configurable": {"thread_id": order_id}, "recursion_limit": 60}
    result = graph.invoke({"order_id": order_id, "cart": {}, "total": 0, "user_text": "",
                           "message": "Welcome!", "turns": 0, "serve_tries": 0, "status": ""}, config)
    while "__interrupt__" in result:  # graph is waiting for a human
        print("\n" + result["__interrupt__"][0].value)
        result = graph.invoke(Command(resume=input("> ")), config)


if __name__ == "__main__":
    main()