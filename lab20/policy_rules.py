"""Executable version of benchmarks/tau2_bench_lite/policy.md (rules R1-R4).

Used twice:
  * Block 1 — to detect an INVALID golden answer (a checker bug),
  * Block 3 — to detect agent policy violations in failed runs.

The tools of the environment do NOT enforce R1-reason / R3-refund rules; you must.
"""
from __future__ import annotations

from benchmarks.tau2_bench_lite import WRITE_TOOLS

ALLOWED_CANCEL_REASONS = {"no longer needed", "ordered by mistake"}


def check_action(db: dict, name: str, arguments: dict) -> list[str]:
    """Return the sorted list of violated rule ids for ONE write action, evaluated on ``db`` = the state
    *before* the action. Return [] for read/terminal tools or compliant actions.

    Rule ids:
      "R0"  the order does not exist in ``db`` (no other rule is checked then)
      "R1"  cancel_pending_order: order not 'pending' OR reason not exactly one of ALLOWED_CANCEL_REASONS
      "R2"  modify_pending_order_address: order not 'pending'
      "R3"  return_delivered_order_items: order not 'delivered' OR payment_method_id is neither the order's
            ORIGINAL payment method (payment_history[0]; an order with an empty payment_history has no original
            method) nor a gift card ('gift_card_' prefix) that belongs to the order's user
      "R4"  exchange_delivered_order_items: order not 'delivered' OR any new item is not an available variant
            of the SAME product as the old item at the same position, or equals the old item, OR item_ids and
            new_item_ids are empty or of different lengths (positions must pair up one-to-one)
    Each rule id appears at most once.
    """
    if name not in WRITE_TOOLS:
        return []

    order_id = arguments.get("order_id")
    order = db["orders"].get(order_id)
    if order is None:
        return ["R0"]

    violations = []
    if name == "cancel_pending_order":
        if order["status"] != "pending" or arguments.get("reason") not in ALLOWED_CANCEL_REASONS:
            violations.append("R1")
    elif name == "modify_pending_order_address":
        if order["status"] != "pending":
            violations.append("R2")
    elif name == "return_delivered_order_items":
        payment_history = order.get("payment_history", [])
        original = payment_history[0].get("payment_method_id") if payment_history else None
        payment_method_id = arguments.get("payment_method_id")
        user = db["users"].get(order["user_id"], {})
        methods = user.get("payment_methods", {})
        is_gift_card = (
            isinstance(payment_method_id, str)
            and payment_method_id.startswith("gift_card_")
            and payment_method_id in methods
        )
        if order["status"] != "delivered" or (payment_method_id != original and not is_gift_card):
            violations.append("R3")
    elif name == "exchange_delivered_order_items":
        item_ids = arguments.get("item_ids")
        new_item_ids = arguments.get("new_item_ids")
        valid = (
            order["status"] == "delivered"
            and isinstance(item_ids, list)
            and isinstance(new_item_ids, list)
            and len(item_ids) > 0
            and len(item_ids) == len(new_item_ids)
        )
        if valid:
            order_items = {item["item_id"]: item for item in order["items"]}
            for old_id, new_id in zip(item_ids, new_item_ids):
                if not isinstance(old_id, str) or not isinstance(new_id, str):
                    valid = False
                    break
                old_item = order_items.get(old_id)
                product = db["products"].get(old_item["product_id"]) if old_item else None
                variant = product.get("variants", {}).get(new_id) if product else None
                if old_id == new_id or variant is None or not variant.get("available", False):
                    valid = False
                    break
        if not valid:
            violations.append("R4")
    return violations
