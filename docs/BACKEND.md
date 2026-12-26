# OMNIA AI backend (scaffold)

This directory contains the first server-side chat API scaffold. It is separate from the static mobile interface.

## Endpoints

- `GET /health`: service status and booleans indicating whether required configuration exists. It never returns secret values.
- `POST /v1/chat`: sends a bounded conversation history to the configured OpenAI model through the Responses API. Requires an HTTP Bearer access token.

## Required environment variables

- `OPENAI_API_KEY`: provider key, stored only in the server environment.
- `OMNIA_ACCESS_TOKEN`: long random server access token.
- `OPENAI_MODEL`: model name; defaults to `gpt-6-luna`.
- `OMNIA_ALLOWED_ORIGINS`: comma-separated exact browser origins. Leave unset only when browser CORS access is not needed.

Never put provider keys or the server access token in `app.js`, HTML, the manifest, or any other public client file. Do not commit a real `.env`.

## Local run

From the `backend` directory:

```sh
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
# Set the environment variables in your shell.
uvicorn main:app --host 127.0.0.1 --port 8000
```

OpenAPI documentation is available at `/docs` while the server is running.

## Security and integration status

This is a starting API, not a production-ready public service. Before connecting the phone UI, implement real user authentication/session issuance, rate limiting, usage limits, request logging without secrets, and deployment-specific CORS. A shared static Bearer token must not be embedded in the mobile website. The mobile interface is deliberately not wired to this endpoint yet.

No provider key, account credential, or deployment secret is included in this repository. No service is deployed by this commit.
