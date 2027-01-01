# OMNIA ECONOMY — architecture foundation

## Mission

OMNIA ECONOMY is a separately governed subsystem intended to help cover OMNIA's
legitimate operating and development costs. Revenue is an objective, never a
guarantee. OMNIA is not itself a legal person: contracts, tax obligations and
receipts must belong to the owner or a properly registered business, as local
law requires.

## Operating principles

1. Prefer open-source, local and free components. No critical capability may
   require a paid API, subscription or mandatory balance top-up.
2. Evaluate each opportunity before accepting it: expected revenue, direct
   costs, compute costs, overhead, payment fees, uncertainty buffer and an
   explicit tax reserve must be considered in a consistent currency.
3. Reject or reprice work that does not meet the configured minimum profit and
   margin. Estimates are not guarantees and must be labelled as estimates.
4. Keep transparent, auditable records of actual income, costs, refunds and
   liabilities. Never present forecasts as realized cash.
5. The owner must approve work execution that creates external commitments,
   legally binding contracts, invoice issuance, spending, payouts and use of
   personal funds.
6. No fraud, spam, deceptive deliverables, unlawful activity, financial
   trading, or attempts to bypass platform rules.
7. Do not store payment credentials in prompts, source code, logs or model
   context.

## Initial implementation boundary

`backend/omnia_economy.py` provides deterministic, offline-first primitives:
- exact-decimal opportunity arithmetic;
- explicit caller-supplied cost and tax-reserve inputs;
- minimum-profit and minimum-margin screening;
- fail-closed classification of economic actions.

This is a calculation and policy foundation only. It does not discover jobs,
contact customers, execute work, issue invoices, accept contracts, create a
persistent ledger, process payments or move funds. Those capabilities require
separate adapters, durable audit records, security review, and owner approval.
The current implementation never authorizes execution.

## Next engineering stages

1. Integrate economic action classification with the central JARVIS action
   registry and the owner-bound, single-use approval lifecycle.
2. Add a durable append-only accounting ledger with reconciliation and
   explicit separation of estimated, invoiced, received, refunded and spent
   amounts.
3. Add offline opportunity templates and a transparent cost estimator.
4. Add optional service adapters only where free/open alternatives exist;
   isolate credentials and require owner approval for all external commitments.
5. Test the full lifecycle in a disposable environment before any activation.

## Validation

Unit tests cover exact decimal calculations, cost inclusion, invalid amounts,
currency validation, profitability thresholds, approval classification and
hard-denied money-movement/legal actions. Passing these tests does not prove
commercial viability or guarantee income.

## Append-only accounting ledger foundation

The follow-up ledger adapter stores owner-scoped economic events in PostgreSQL.
The database rejects UPDATE, DELETE and TRUNCATE at the trigger boundary.
Each event has an idempotency key and a canonical SHA-256 payload fingerprint:
an identical retry returns the original event, while reuse of the key for a
different owner or payload is rejected.

Event types distinguish estimates, completed work, issued invoices, received
payments, recorded expenses, refunds and recorded payouts. A recorded event is
an audit assertion, not proof that a bank or payment provider actually settled
the transaction. In particular, a caller must independently verify receipts
before recording payment events.

The adapter does not open its own connection, commit transactions, expose an
HTTP route, or move funds. The caller must provide an authenticated owner
context, a transaction, and verified evidence. API integration and real
PostgreSQL trigger tests remain separate required stages.

Schema creation is an explicit startup/migration operation via `ensure_economy_ledger_schema(conn)`; ledger writes do not run DDL or take schema locks per event. The caller owns schema lifecycle and the transaction boundary.
