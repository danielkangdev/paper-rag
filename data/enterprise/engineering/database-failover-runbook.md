---
source_url: https://git.quillon.example/sre/runbooks/db-failover.md
---
# Postgres Failover Runbook

## Detection
The primary Postgres cluster is checked by the heartbeat monitor every ten seconds. Three missed heartbeats page the on-call engineer.

## Promotion
Confirm replication lag on the standby is below one second, then promote the standby with the orchestrator and repoint PgBouncer to the new primary.

## Verification
Run the read and write smoke tests, check that the ledger balance job succeeds, and watch error rates for fifteen minutes.

## Rollback
If promotion fails, restore traffic to the original primary and open a severity two incident.
