# Public API guide

The base address is api.kestrel.example/v3. Requests use a bearer token created in the developer console. Tokens expire after 180 days and can be revoked at any time.

Rate limits depend on the plan. Starter allows 60 requests per minute, Growth allows 600 requests per minute, and Enterprise allows 5,000 requests per minute. A request over the limit returns status 429 with a Retry-After header.

List endpoints return 50 items per page by default and at most 200. Use the cursor field to fetch the next page. Offset pagination was removed in version 3.

Webhooks are signed with HMAC SHA-256. A failed delivery is retried 5 times over 24 hours. Version 2 of the API stops working on 30 June 2027.

Error code KC-4012 means that the token lacks the required scope. Error code KC-4290 means that the daily export quota has been used.
