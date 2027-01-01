# OMNIA ECONOMY — integrated core

## Mission and governance

OMNIA ECONOMY is a separately governed subsystem intended to help cover
legitimate operating and development costs. Revenue is an objective, never a
guarantee. OMNIA is not itself a legal person: contracts, tax obligations and
receipts belong to the owner or a properly registered business, as local law
requires.

The subsystem follows these rules:

1. Prefer open-source, local and free components. No critical capability may
   require a paid API, subscription or mandatory balance top-up.
2. Evaluate opportunities using gross revenue, direct costs, compute costs,
   overhead, payment fees, uncertainty reserves and an explicit tax reserve,
   all in one stated currency.
3. Reject or reprice work that misses configured minimum profit or margin.
   Forecasts are estimates, not guaranteed income.
4. Keep an auditable distinction between estimates, completed work, invoices,
   verified receipts, refunds, operating expenses and payout transfers.
5. Require fresh, action-bound owner approval before external commitments.
   Contract acceptance, spending, payouts and financial trading remain denied
   by the current policy.
6. Never use fraud, spam, deceptive deliverables, unlawful activity or
   platform-rule circumvention. Never put payment credentials in prompts,
   source code, logs or model context.

## Implemented core

- `backend/omnia_economy.py`: offline-first exact-decimal opportunity
  calculations and fail-closed economic action classification.
- `backend/omnia_action_governance.py`: central JARVIS action allowlist,
  canonical action/argument fingerprints and validation of owner-bound,
  expiring approvals. Economy discovery/evaluation are read-only; external
  work and invoice/payment-request actions require approval; legal acceptance
  and money-movement actions are denied.
- `backend/omnia_economy_order_lifecycle.py`: explicit order-state transition
  contract with owner/revision checks and settlement evidence requirement.
- `backend/omnia_economy_order_service.py` and
  `backend/omnia_economy_order_store.py`: transactional persistence boundary,
  row locking, compare-and-swap revisions, approval-verifier callback and
  atomic order/history/ledger writes.
- `backend/omnia_economy_ledger.py`: append-only PostgreSQL cash/event ledger,
  exact amounts, idempotency, owner-scoped reads and database mutation guards.
- `backend/omnia_economy_payment_ledger_bridge.py`: the only public write path
  for payment receipts; it records a receipt only after a trusted verifier
  accepts owner/order-bound settlement evidence. The general ledger writer
  rejects direct `payment_received` events.
- `backend/omnia_economy_reporting.py`: reports verified receipts, refunds,
  expenses and payouts separately by currency; estimates and unpaid invoices
  are not counted as realized revenue.
- PostgreSQL integration tests exercise atomic payment/order commits, rollback
  on rejected evidence, ledger immutability and duplicate-receipt rejection.

## Explicit limits — not production-ready payment automation

This is an integrated backend foundation, not an activated commercial service.
It does not discover or accept jobs from marketplaces, contact customers,
execute paid work, issue invoices, initiate transfers, or connect to a real
payment provider. The settlement verifier and payment-details resolver are
trusted application adapters supplied by the caller; tests use controlled
fixtures and do not prove a real provider integration.

The generic ledger writer refuses direct payment-receipt entries; only the
verified-payment bridge may append them after its trusted evidence callback.

The authorization module validates approval records but does not itself issue
or persist approvals or atomically consume them for arbitrary JARVIS tool
dispatch. A production dispatcher must connect it to trusted owner identity,
durable single-use approval storage and an atomic consume-before-dispatch
transaction. At this revision, the policy module is a tested contract and is not
wired into the live API tool-dispatch path. The order-store adapter exposes a verifier callback contract;
that callback must be implemented by the trusted application layer.

Database schema functions are explicit migration/startup operations and must
be run in a controlled migration transaction. CI integration tests use an
isolated disposable PostgreSQL schema. No production database, credentials,
deployment or live payment settings are changed by these modules.

## Validation

Unit tests cover decimal arithmetic, invalid inputs, policy classification,
approval binding, order transitions, stale revisions, evidence rejection,
ledger idempotency and cash reporting. PostgreSQL CI tests validate database
constraints and transaction rollback using a disposable database. Passing
these tests does not establish legal compliance, commercial viability,
provider integration or guaranteed revenue.
