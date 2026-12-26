# OMNIA AI backend

## Required server secrets
- `OPENAI_API_KEY`: provider key; server-side only.
- `OMNIA_LOGIN_PASSWORD`: password used by the mobile app to request a session (at least 12 characters).
- `OMNIA_SESSION_SECRET`: random secret used to sign expiring sessions (at least 32 bytes; shorter values are rejected).
- `OPENAI_MODEL`: model name available to your API project.
- `OMNIA_ALLOWED_ORIGINS`: comma-separated exact HTTPS origins. Configure this after the mobile site has its final URL.

Never put any of these values in `app.js`, HTML, the manifest, or a public repository. Use your hosting provider's secret-variable panel. Use HTTPS in production. Do not expose the backend publicly until secrets, allowed origins, usage limits and monitoring are configured.

## API
- `GET /health`: reports service and configuration booleans; never returns secrets.
- `POST /v1/session`: accepts `{"password":"..."}`, returns a signed bearer session. Sessions expire after `OMNIA_SESSION_MAX_AGE` seconds (default 7 days).
- `POST /v1/chat`: requires that session in the Authorization header and accepts up to 20 user/assistant messages, each up to 8,000 characters, with a combined request limit of 32,000 characters.

The mobile app stores its session on the device. Anyone with access to an unlocked device may be able to use it; sign out or clear app data on shared devices. The single-password login is a first-launch private deployment arrangement, not multi-user identity management. The API applies per-process IP limits (5 sign-in attempts per 10 minutes and 30 chat requests per minute by default) and caps generated output at 1,200 tokens. These in-memory limits reset on restart and are not shared across replicas; use a shared limiter such as Redis before scaling. Add per-account identity, account-level quotas and persistent server-side conversation storage before broader release.


## Unified mobile deployment
The repository root `Dockerfile` serves both the FastAPI endpoints and the mobile PWA on one HTTPS origin. The mobile app can then use its own site address automatically; CORS configuration is not needed for same-origin requests. Railway or another Docker-capable host can build from the repository root. Set the secrets above in the host dashboard before enabling login.
