"""Local-development user authentication & server-side session verification.

IMPORTANT SECURITY & SCOPE NOTICE:
- This module is strictly a **LOCAL-DEVELOPMENT DEMONSTRATION** mechanism so you
  can test multi-user login, logout, and backend-enforced conversation isolation
  across four fictional accounts (`user1`, `user2`, `user3`, `user4`).
- It is **NOT** a complete production authentication system. Production deployments
  should integrate an external Identity Provider (OIDC / OAuth2 / SSO), HTTPS-only
  HttpOnly cookies or short-lived signed JWTs, MFA, account lockout, and PostgreSQL
  Row-Level Security (RLS).
- Passwords are stored in the local database ONLY as per-user salted PBKDF2-HMAC-SHA256
  hashes (200,000 iterations) verified with `hmac.compare_digest` — never in plaintext.
- Session tokens are stored in `local_sessions` ONLY as SHA-256 hashes.
- The local convenience credentials file (`.routewise_local/LOCAL_DEV_TEST_CREDENTIALS.txt`)
  is strictly gitignored, generated only when `APP_ENV=local`, and must NEVER be
  committed to Git or enabled in a public deployment.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from routewise.config import Settings
from routewise.observability.logging_config import get_logger
from routewise.storage.database import DatabaseManager

logger = get_logger("routewise.auth.local_auth")

PBKDF2_ITERATIONS = 200_000

LOCAL_DEV_USER_SPECS: list[dict[str, str]] = [
    {
        "username": "user1",
        "display_name": "User 1 — Dairy Ops (Acme)",
        "tenant_id": "tenant-acme",
        "role": "ops",
    },
    {
        "username": "user2",
        "display_name": "User 2 — Cold-Chain QA (Acme)",
        "tenant_id": "tenant-acme",
        "role": "qa",
    },
    {
        "username": "user3",
        "display_name": "User 3 — Reefer Logistics (Acme)",
        "tenant_id": "tenant-acme",
        "role": "logistics",
    },
    {
        "username": "user4",
        "display_name": "User 4 — Trade Compliance (Globex)",
        "tenant_id": "tenant-globex",
        "role": "compliance",
    },
]


class InvalidCredentialsError(PermissionError):
    """Raised when username or password verification fails."""


class SessionAuthenticationError(PermissionError):
    """Raised when a session token is missing, invalid, revoked, or expired."""


@dataclass
class AuthSession:
    username: str
    display_name: str
    tenant_id: str
    expires_at: str


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PBKDF2_ITERATIONS,
    )
    return dk.hex()


def _generate_dev_password(username: str) -> str:
    """Generate a unique, easy-to-copy local-development test password (never a real password)."""
    suffix = secrets.token_hex(4)
    return f"DairyDev-{username}-{suffix}!"


class LocalAuthService:
    """Manages local-dev fictional users (salted PBKDF2 hashes) and server-side sessions."""

    def __init__(self, db: DatabaseManager, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.credentials_json_path: Path = settings.resolved_local_creds_json_path()
        self.credentials_txt_path: Path = settings.resolved_local_creds_txt_path()

    @property
    def is_local_dev_env(self) -> bool:
        return self.settings.app_env.lower() == "local"

    def ensure_local_dev_users(self) -> dict[str, str]:
        """Seed the 4 fictional local-dev test accounts when running in `APP_ENV=local`.

        Passwords are generated once per local environment, stored as salted PBKDF2 hashes
        in `local_users`, and written to gitignored `.routewise_local/LOCAL_DEV_TEST_CREDENTIALS.txt`
        so the developer can easily inspect and copy them locally.
        """
        if not self.is_local_dev_env:
            logger.info("Skipping local-dev test user seeding because APP_ENV=%s", self.settings.app_env)
            return {}

        # Load existing local-only dev passwords if present so restarts keep the same dev logins
        dev_passwords: dict[str, str] = {}
        if self.credentials_json_path.exists():
            try:
                loaded = json.loads(self.credentials_json_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    dev_passwords = {str(k): str(v) for k, v in loaded.items()}
            except Exception:
                dev_passwords = {}

        changed = False
        for spec in LOCAL_DEV_USER_SPECS:
            uname = spec["username"]
            if uname not in dev_passwords or not dev_passwords[uname]:
                dev_passwords[uname] = _generate_dev_password(uname)
                changed = True

        # Upsert salted PBKDF2 password hashes into the database
        now_iso = _now_utc().isoformat()
        with self.db.write_connection() as conn:
            for spec in LOCAL_DEV_USER_SPECS:
                uname = spec["username"]
                existing = self.db.execute_fetchone(
                    conn,
                    "SELECT username, password_salt, password_hash FROM local_users WHERE username = %s",
                    (uname,),
                )
                plain_pw = dev_passwords[uname]
                if existing:
                    # Verify stored hash matches current local-dev password; update only if out of sync
                    expected = _hash_password(plain_pw, existing["password_salt"])
                    if not hmac.compare_digest(expected, existing["password_hash"]):
                        salt_hex = secrets.token_hex(16)
                        pw_hash = _hash_password(plain_pw, salt_hex)
                        self.db.execute_write(
                            conn,
                            """
                            UPDATE local_users
                            SET display_name = %s, tenant_id = %s, password_salt = %s, password_hash = %s
                            WHERE username = %s
                            """,
                            (spec["display_name"], spec["tenant_id"], salt_hex, pw_hash, uname),
                        )
                else:
                    salt_hex = secrets.token_hex(16)
                    pw_hash = _hash_password(plain_pw, salt_hex)
                    self.db.execute_write(
                        conn,
                        """
                        INSERT INTO local_users (
                            username, display_name, tenant_id, password_salt, password_hash, created_at
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (uname, spec["display_name"], spec["tenant_id"], salt_hex, pw_hash, now_iso),
                    )
            conn.commit()

        # Persist gitignored local-only credential helper files (never committed)
        if changed or not self.credentials_json_path.exists() or not self.credentials_txt_path.exists():
            self._write_local_credentials_files(dev_passwords)

        return dev_passwords

    def _write_local_credentials_files(self, dev_passwords: dict[str, str]) -> None:
        self.credentials_json_path.parent.mkdir(parents=True, exist_ok=True)
        self.credentials_json_path.write_text(
            json.dumps(dev_passwords, indent=2), encoding="utf-8"
        )
        lines = [
            "=========================================================================",
            "ROUTEWISE AI — LOCAL DEVELOPMENT TEST CREDENTIALS ONLY",
            "DO NOT COMMIT THIS FILE TO GITHUB. DO NOT ENABLE IN PUBLIC DEPLOYMENTS.",
            "=========================================================================",
            "",
            "These four fictional accounts are strictly for local conversation-isolation",
            "testing. Passwords are stored in the local database as salted PBKDF2-SHA256",
            "hashes (200,000 iterations).",
            "",
        ]
        for spec in LOCAL_DEV_USER_SPECS:
            uname = spec["username"]
            lines.append(
                f"Username : {uname}\n"
                f"Password : {dev_passwords[uname]}\n"
                f"Account  : {spec['display_name']}\n"
                f"Tenant   : {spec['tenant_id']}\n"
                "-------------------------------------------------------------------------"
            )
        self.credentials_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def list_dev_accounts(self) -> list[dict[str, str]]:
        """Return non-sensitive user metadata (never passwords) for the local login selector."""
        if not self.is_local_dev_env:
            return []
        with self.db.write_connection() as conn:
            rows = self.db.execute_fetchall(
                conn,
                """
                SELECT username, display_name, tenant_id
                FROM local_users
                ORDER BY username ASC
                """,
            )
        return [
            {
                "username": r["username"],
                "display_name": r["display_name"],
                "tenant_id": r["tenant_id"],
            }
            for r in rows
        ]

    def login(self, username: str, password: str) -> tuple[str, AuthSession]:
        """Verify salted PBKDF2 password hash and create a server-side local session."""
        cleaned_user = (username or "").strip().lower()
        if not cleaned_user or not password:
            raise InvalidCredentialsError("Username and password are required.")

        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                """
                SELECT username, display_name, tenant_id, password_salt, password_hash
                FROM local_users
                WHERE username = %s
                """,
                (cleaned_user,),
            )
            if not row:
                raise InvalidCredentialsError("Invalid username or password.")

            computed = _hash_password(password, row["password_salt"])
            if not hmac.compare_digest(computed, row["password_hash"]):
                raise InvalidCredentialsError("Invalid username or password.")

            raw_token = secrets.token_urlsafe(32)
            token_hash = _hash_token(raw_token)
            now = _now_utc()
            expires = now + timedelta(hours=self.settings.local_session_ttl_hours)

            self.db.execute_write(
                conn,
                """
                INSERT INTO local_sessions (
                    session_token_hash, username, tenant_id, created_at, expires_at, revoked
                ) VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    token_hash,
                    row["username"],
                    row["tenant_id"],
                    now.isoformat(),
                    expires.isoformat(),
                    False if self.db.backend == "postgresql" else 0,
                ),
            )
            conn.commit()

        logger.info(
            "Local dev session created for user=%s tenant=%s",
            row["username"],
            row["tenant_id"],
            extra={"user_id": row["username"], "tenant_id": row["tenant_id"], "event": "local_login"},
        )
        return raw_token, AuthSession(
            username=row["username"],
            display_name=row["display_name"],
            tenant_id=row["tenant_id"],
            expires_at=expires.isoformat(),
        )

    def verify_session(self, raw_token: str | None) -> AuthSession:
        """Verify a session token against `local_sessions` (exists, unrevoked, unexpired)."""
        token = (raw_token or "").strip()
        if not token:
            raise SessionAuthenticationError("Authentication required. Please sign in.")

        token_hash = _hash_token(token)
        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                """
                SELECT s.username, s.tenant_id, s.expires_at, s.revoked, u.display_name
                FROM local_sessions s
                JOIN local_users u ON u.username = s.username
                WHERE s.session_token_hash = %s
                """,
                (token_hash,),
            )
        if not row or bool(row["revoked"]):
            raise SessionAuthenticationError("Session is invalid or has been logged out. Please sign in again.")

        try:
            exp_dt = datetime.fromisoformat(str(row["expires_at"]).replace("Z", "+00:00"))
        except ValueError:
            raise SessionAuthenticationError("Invalid session expiration timestamp.")
        if exp_dt <= _now_utc():
            raise SessionAuthenticationError("Session expired. Please sign in again.")

        return AuthSession(
            username=row["username"],
            display_name=row["display_name"],
            tenant_id=row["tenant_id"],
            expires_at=str(row["expires_at"]),
        )

    def logout(self, raw_token: str | None) -> bool:
        """Revoke an active session token so it can no longer be used."""
        token = (raw_token or "").strip()
        if not token:
            return False
        token_hash = _hash_token(token)
        with self.db.write_connection() as conn:
            updated = self.db.execute_write(
                conn,
                "UPDATE local_sessions SET revoked = %s WHERE session_token_hash = %s",
                (True if self.db.backend == "postgresql" else 1, token_hash),
            )
            conn.commit()
        return updated > 0

    def get_dev_credentials_for_local_display(self) -> list[dict[str, str]]:
        """Read local-only dev credentials for the clearly labelled local-dev panel (APP_ENV=local only)."""
        if not self.is_local_dev_env or not self.credentials_json_path.exists():
            return []
        try:
            raw = json.loads(self.credentials_json_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        items: list[dict[str, str]] = []
        for spec in LOCAL_DEV_USER_SPECS:
            uname = spec["username"]
            if uname in raw:
                items.append(
                    {
                        "username": uname,
                        "password": str(raw[uname]),
                        "display_name": spec["display_name"],
                        "tenant_id": spec["tenant_id"],
                    }
                )
        return items
