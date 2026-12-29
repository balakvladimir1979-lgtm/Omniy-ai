# OMNIA AI backend

## Runtime

- FastAPI application: `backend/main.py`.
- Default cloud model: `gpt-6-luna` (override with `OPENAI_MODEL`).
- Database: PostgreSQL through `DATABASE_URL`.
- Static PWA files are served from `/app/public` in the Docker image.
- Production URL: https://omnia-ai-mobile-production.up.railway.app

## Required protected variables

- `OPENAI_API_KEY`: OpenAI API key; server-side only.
- `OMNIA_LOGIN_PASSWORD`: private installation password, minimum 12 characters.
- `OMNIA_SESSION_SECRET`: signing secret, minimum 32 bytes.
- `DATABASE_URL`: PostgreSQL connection string; currently supplied through the Railway service reference.

Additional configured features:
- `VAPID_PUBLIC_KEY`, `VAPID_PRIVATE_KEY`, `VAPID_SUBJECT`: Web Push signing. The private key must remain secret.
- `TELEGRAM_WEBHOOK_SECRET`: Telegram webhook header secret; already generated and stored in Railway.
- `TELEGRAM_BOT_TOKEN` and `TELEGRAM_ALLOWED_USER_IDS`: still required before Telegram can be activated.
- `OPENAI_MODEL`: optional model override.
- `OMNIA_SESSION_MAX_AGE`: session lifetime in seconds, default 604800.
- `OMNIA_MAX_OUTPUT_TOKENS`: output cap, default 1200.

Never place these values in HTML, JavaScript, the manifest, or Git. Do not send secrets in chat.

## API routes

| Route | Purpose | Authentication |
|---|---|---|
| `GET /health` | Service, database CRUD probe, push and scheduler readiness | No |
| `POST /v1/session` | Create a signed bearer session | Password |
| `POST /v1/chat` | Cloud chat with creator context and device memory | Bearer |
| `GET/POST/DELETE /v1/memory` | PostgreSQL-backed long-term notes | Bearer / creator for deletion |
| `GET /v1/memory/search` | Lexical memory retrieval (`simple` + Russian full-text search and keyword ranking) | Bearer |
| `POST /v1/memory/{memory_id}/relations` | Add an explicit creator-supplied memory relation | Creator bearer |
| `GET /v1/memory/{memory_id}/relations` | Read explicit memory relations | Creator bearer |
| `DELETE /v1/memory/relations/{relation_id}` | Remove an explicit memory relation | Creator bearer |
| `POST /v1/memory/{memory_id}/evidence` | Submit an HTTPS evidence reference; does not verify the claim | Creator bearer |
| `GET /v1/memory/{memory_id}/evidence` | List submitted evidence | Creator bearer |
| `GET /v1/memory/{memory_id}/evidence/{evidence_id}/inspect` | Safely read a source page; content remains untrusted and status is unchanged | Creator bearer |
| `POST /v1/memory/verifier/session` | Create a separate memory-verifier session | Verifier password |
| `POST /v1/memory/{memory_id}/verification` | Record a human verifier decision and immutable audit event | Dedicated verifier bearer |
| `GET /v1/memory/{memory_id}/verification-events` | Read the verification audit trail | Creator bearer |
| `DELETE /v1/memory/{memory_id}` | Delete unverified memory only; verified/audited items are protected | Creator bearer |
| `GET/DELETE /v1/history` | Persistent chat history | Bearer |
| `GET /v1/export` | Export notes, history and reminders as a backup | Bearer |
| `POST /v1/agents` | One specialist agent | Bearer |
| `POST /v1/team/run` | Coordinator → researcher → analyst | Bearer |
| `POST /v1/analyze-image` | Image understanding | Bearer |
| `GET /v1/tools` | Live module readiness | Bearer |
| `POST /v1/diagnostics/model` | Small cloud-model connectivity test | Bearer |
| `POST /v1/diagnostics/creator` | Verify creator context in the cloud model | Bearer |
| `POST /v1/diagnostics/vision` | Small vision capability test | Bearer |
| `GET /v1/push/public-key` | Public VAPID key | Bearer |
| `GET /v1/push/status` | Device push subscription status | Bearer |
| `POST/DELETE /v1/push/subscribe` | Save/remove device push subscription | Bearer |
| `POST /v1/push/test` | Send a test notification | Bearer |
| `GET/POST/DELETE /v1/reminders` | Persistent reminders | Bearer |
| `GET /v1/telegram/status` | Telegram configuration status | Bearer |
| `POST /v1/telegram/configure` | Register Telegram webhook | Bearer |
| `POST /v1/telegram/webhook` | Receive Telegram updates | Telegram secret header |

## Security and limits

- Password login uses a signed, expiring bearer session.
- The app does not send the OpenAI key to the phone.
- Rate limits for login, chat, agents, team runs, image analysis and model diagnostics use an atomic PostgreSQL fixed-window counter when `DATABASE_URL` is configured. The counter is shared across application replicas and survives process restarts.
- Without `DATABASE_URL`, the in-memory limiter is retained only for local development/tests. Production requests fail closed if the shared PostgreSQL limiter is unavailable.
- Team runs are limited to 3 per 10 minutes by default because each run makes multiple model calls.
- Telegram updates are restricted to configured numeric user IDs.
- Web Push subscriptions are stored in PostgreSQL; expired subscriptions (HTTP 404/410) are removed.
- The background reminder worker sends due reminders when at least one push subscription exists. Delivery still depends on browser/OS permission, network availability and push provider acceptance.

## Memory evidence and verification

- Evidence submission stores a creator-supplied HTTPS URL and summary; it does not establish that the claim is true.
- The evidence inspection route reads a page through the bounded DNS-pinned fetcher, blocks HTTPS-to-HTTP redirect downgrades, and labels returned page content as untrusted external data. It never changes the memory verification status.
- A separate verifier signs in through `POST /v1/memory/verifier/session`. Only that verifier role can record `corroborated` or `verified` decisions. Distinct URLs or hostnames alone do not prove source independence; the verifier remains responsible for evaluating the sources and rationale.
- Configure `OMNIA_MEMORY_VERIFIER_ID` and `OMNIA_MEMORY_VERIFIER_PASSWORD` before the verifier flow can be used.

## Known limitations

- No local on-device language model is implemented.
- Specialist agents are separate cloud-model roles, not autonomous tool-using agents.
- Image analysis and model inference require API access and may incur OpenAI API charges.
- The health check performs temporary insert/read/delete probes for notes, chat history and reminders, and verifies the push-subscription table; it does not prove that a specific user's authenticated UI workflow works.
- Server-side chat history is capped at 500 messages; memory notes are capped at 200; sent reminders older than 30 days are pruned.
- A separate one-shot Railway cron backup service is described in `backup/README.md`. It creates a PostgreSQL custom-format `pg_dump`, validates the archive, uploads it to the S3-compatible object bucket, and checks the uploaded size and SHA-256 metadata. The daily schedule is documented as `17 2 * * *` UTC; old objects are not automatically deleted. A successful upload/checksum does not prove recoverability: restoring an actual production backup object into a separate disposable database is still a required restore drill. Railway managed PITR is not enabled on the current tariff. The authenticated `/v1/export` endpoint is a user-level JSON export, not a full PostgreSQL backup.
- Push readiness on the server does not mean a phone has subscribed. The user must grant notification permission in the PWA.
