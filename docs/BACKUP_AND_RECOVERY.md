# Backup and Point-in-Time Recovery (PITR) Guide

This document describes the backup options, recovery objectives, and verification status for RouteWise AI's PostgreSQL storage (current Neon Free tier vs. planned AWS RDS PostgreSQL deployment).

---

## 1. Recovery Objectives

| Environment | Primary Database | Target RPO (Max Data Loss) | Target RTO (Time to Restore) | Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **Current Live Demo** | Neon Free PostgreSQL (`us-east-1`) | Minutes (within Neon Free 6-hour restore window) | ~15–30 minutes (manual Neon branch restore or `pg_restore`) | Neon instant branch restore (up to 6 hours on Free tier) + manual `pg_dump` logical backups |
| **Future Production (Neon Paid / AWS RDS)** | Neon Launch/Scale or AWS RDS Multi-AZ (`infra/terraform/`) | <= 5 minutes (WAL continuous archiving / PITR) | <= 30 minutes | Automated daily snapshots + WAL point-in-time recovery (7–35 day retention) |

---

## 2. Neon PostgreSQL Restore Procedure

1. **Point-in-Time Branch Restore (Fastest for accidental `DELETE`/`UPDATE`):**
   - Open **Neon Console -> `routewise-ai` -> Branches -> Restore**.
   - Choose a timestamp within the plan's history retention window (up to 6 hours on Neon Free; up to 7–30 days on paid plans).
   - Neon creates a restored branch (or restores `production` while preserving the previous state as a backup branch).
2. **Logical Backup & Restore (`pg_dump` / `pg_restore`):**
   ```bash
   # Export logical backup (never commit dump files to Git)
   pg_dump "$DATABASE_URL" --format=custom --no-owner --file=routewise_backup.dump

   # Restore into a fresh target branch/database
   pg_restore --dbname="$TARGET_DATABASE_URL" --clean --if-exists routewise_backup.dump
   ```

---

## 3. What Was Tested vs. Not Yet Tested

- **Tested locally ([scripts/verify_backup_restore.py](file:///c:/Users/Administrator/Downloads/ROUTEWISE/scripts/verify_backup_restore.py)):** Verified full online backup and clean-file restoration across `shipments`, `conversations`, `compliance_chunks`, and `semantic_cache` using SQLite's online backup API in an isolated temporary directory.
- **Not yet drill-tested on live Neon:** A destructive restore drill against the live Neon `production` branch has **not** been executed to avoid disrupting existing demo data; perform any future live drill against a separate temporary Neon branch first.
