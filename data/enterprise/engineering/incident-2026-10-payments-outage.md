---
source_url: https://git.quillon.example/sre/postmortems/2026-10-22.md
---
# Postmortem: Payments Outage on 2026-10-22

## Summary
Card payments failed for 47 minutes, from 14:03 to 14:50 UTC. About 18,000 payment attempts were rejected and an estimated 2.1 million USD of payment volume was delayed.

## Root Cause
A configuration push lowered the connection pool size of the payments service from 200 to 20. Under peak traffic the pool was exhausted and requests timed out at the gateway.

## Action Items
Add validation that rejects pool sizes below 100, require a canary stage for configuration pushes, and add an alert on connection pool saturation above 80 percent.
