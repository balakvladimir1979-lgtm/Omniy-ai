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
| `GET/POST/DELETE /v1/memory` | PostgreSQL-backed long-term notes | Bearer |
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

## Known limitations

- No local on-device language model is implemented.
- Specialist agents are separate cloud-model roles, not autonomous tool-using agents.
- Image analysis and model inference require API access and may incur OpenAI API charges.
- The health check performs temporary insert/read/delete probes for notes, chat history and reminders, and verifies the push-subscription table; it does not prove that a specific user's authenticated UI workflow works.
- Server-side chat history is capped at 500 messages; memory notes are capped at 200; sent reminders older than 30 days are pruned.
- Automated Railway database backups/PITR are not configured. Use the authenticated `/v1/export` endpoint for manual user-held backups until a backup plan is approved.
- Push readiness on the server does not mean a phone has subscribed. The user must grant notification permission in the PWA.
