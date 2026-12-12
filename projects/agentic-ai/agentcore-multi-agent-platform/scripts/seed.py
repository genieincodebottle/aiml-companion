"""Reset demo data: overwrite the 5 seed orders and delete their refunds.

Writes to DynamoDB in YOUR account, so you run it (`make seed`). Touches only the
two mas-demo tables named in .mas-outputs.json.
"""
from __future__ import annotations

import json
import pathlib
import sys
from decimal import Decimal

import boto3

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "client"))
from mas_client import outputs  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> None:
    o = outputs()
    ddb = boto3.resource("dynamodb", region_name=o["Region"])
    orders, refunds = ddb.Table(o["OrdersTableName"]), ddb.Table(o["RefundsTableName"])
    seed = json.loads((ROOT / "data" / "seed" / "orders.json").read_text(), parse_float=Decimal)
    with orders.batch_writer() as w:
        for item in seed:
            w.put_item(Item=item)
    ids = {i["order_id"] for i in seed}
    scan = refunds.scan(ProjectionExpression="idempotency_key, order_id")
    with refunds.batch_writer() as w:
        for r in scan.get("Items", []):
            if r.get("order_id") in ids:
                w.delete_item(Key={"idempotency_key": r["idempotency_key"]})
    print(f"seeded {len(seed)} orders into {o['OrdersTableName']}, cleared their refunds")


if __name__ == "__main__":
    main()
