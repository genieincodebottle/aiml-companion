# Exchange rules

Written before the code. `shop/exchange.py` must follow every rule.

1. A customer can exchange only an item from their own order.
2. The rules for returns also decide whether an item can be exchanged. Use `return_problem` in `shop/guards.py`. Don't write the rules a second time.
3. An item that was already refunded, even in part, can't be exchanged.
4. The new item must be in stock.
5. If the new item costs more, the customer pays the difference. If it costs less, the shop refunds the difference.
6. The delivery fee is never part of the amount.
7. The function only decides. It doesn't move money, and it doesn't change orders or stock.
8. If the shop refunds a difference and the old item cost more than `APPROVAL_ABOVE`, a person approves it first. The result says so with a fifth key, `needs_approval`, true or false. It is always there, and it is false when the exchange isn't allowed.

## The function

```python
check_exchange(orders, payments, stock, customer, order_id, item_id, new_item_id)
```

It returns a dictionary with five keys.

- `allowed`, true or false
- `reason`, a short sentence for the customer
- `customer_pays`, dollars, 0 if nothing
- `refund`, dollars, 0 if nothing
- `needs_approval`, true or false
