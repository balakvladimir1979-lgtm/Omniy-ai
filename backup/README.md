# OMNIA PostgreSQL backup job

This one-shot Railway cron service creates a compressed PostgreSQL custom-format
logical dump and uploads it to the project's S3-compatible object bucket.

## Required service variables

Use Railway variable references; do not paste credentials into source code:

- `DATABASE_URL=${{Postgres.DATABASE_URL}}`
- `S3_ENDPOINT=${{omnia-db-backups.ENDPOINT}}`
- `S3_BUCKET=${{omnia-db-backups.BUCKET}}`
- `AWS_ACCESS_KEY_ID=${{omnia-db-backups.ACCESS_KEY_ID}}`
- `AWS_SECRET_ACCESS_KEY=${{omnia-db-backups.SECRET_ACCESS_KEY}}`
- `AWS_DEFAULT_REGION=${{omnia-db-backups.REGION}}`
- `S3_ADDRESSING_STYLE=virtual`

The bucket reference name must match the Railway bucket resource name exactly.
Keep this service private; it needs no public domain or inbound port.

## Schedule and retention

Configure the service as a cron job at `17 2 * * *` UTC (daily). The job does
not delete old backups. Storage retention must be selected deliberately after
observing actual backup size and storage cost.

Each run writes a dated `.dump` object and a JSON manifest. It verifies the
uploaded object size and SHA-256 metadata before reporting success. A successful
job means the upload was verified; a restore drill is still required to prove
recoverability.

## Restore drill

Download a selected `.dump` object to a separate, disposable PostgreSQL
database and run:

```sh
pg_restore --no-owner --no-acl --exit-on-error --dbname="$RESTORE_DATABASE_URL" ./omnia.dump
```

Never restore over the live production database as part of a routine test.
