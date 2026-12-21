# Rate Limits
Standard tier allows 60 requests per minute per API key.
When the limit is exceeded, the gateway returns HTTP 429 with a Retry-After header in seconds.
Clients should retry with exponential backoff starting at 1 second, capped at 30 seconds.