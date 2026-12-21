# Authentication
All API requests require a Bearer token in the Authorization header.
Tokens expire after 60 minutes. Clients must call POST /auth/refresh using their refresh token before expiry.
Never log raw tokens or API keys in application stdout or error responses.