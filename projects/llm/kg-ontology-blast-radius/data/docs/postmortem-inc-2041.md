# INC-2041 postmortem

On 3 December, ordersdb-prod ran out of connections for 40 minutes.

Payments-service could not record refunds, because it writes every refund to the orders database. Checkout returned errors to customers. Ravi, on call for Payments, restarted the connection pooler.

The legacy-billing job also failed, since it reads the same database.

Follow-up: the Payments team will add a connection limit per service.
