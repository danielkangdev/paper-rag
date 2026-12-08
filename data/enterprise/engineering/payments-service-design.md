---
source_url: https://git.quillon.example/payments/docs/design.md
---
# Payments Service Design

## Architecture
The payments service is a Go service behind the API gateway. It writes every money movement to a double-entry ledger in Postgres and publishes events to Kafka for downstream settlement.

## Idempotency
Clients send an Idempotency-Key header with every payment request. The service stores the key with the response for 24 hours, so a retried request returns the original result instead of charging twice.

## Ledger
Each transfer creates one debit and one credit entry in the same database transaction. A nightly job verifies that the sum of all entries per currency is zero.

## Rate Limits
Each merchant is limited to 200 payment requests per second; bursts above the limit receive HTTP 429 with a Retry-After header.
