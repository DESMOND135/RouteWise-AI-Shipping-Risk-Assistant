"""JWT authentication, salted PBKDF2 password storage, and token revocation for RouteWise AI.

Security design:
- **Password storage:** Salted PBKDF2-HMAC-SHA256 (200,000 iterations, per-user random
  16-byte salt) verified with `hmac.compare_digest`. Plaintext passwords are NEVER stored
  in the database or committed to Git.
- **JWT tokens (`PyJWT`, HS256):** Signed with `JWT_SECRET_KEY` (provided via platform
  environment secrets in deployed environments, or persisted in gitignored
  `.routewise_local/jwt_dev_secret.key` in `APP_ENV=local`).
  - Claims: `sub` (username), `tenant_id`, `role`, `display_name`, `jti` (unique ID),
    `iat`, `exp` (default `JWT_EXPIRE_MINUTES=120`).
  - In non-local deployments (`APP_ENV != "local"`), startup fails fast if `JWT_SECRET_KEY`
    is missing or shorter than 32 characters (never falls back to a hardcoded secret).
- **Logout & revocation:** Logging out records the token's `jti` in the persistent
  `revoked_tokens` table (PostgreSQL/SQLite) so revoked tokens are rejected immediately
  with `HTTP 401`, even before `exp`.
- **Demo user seeding:**
  - In hosted deployments (`APP_ENV != "local"`): reads demo passwords from the secret
    env var `DEMO_USER_PASSWORDS_JSON` (set in Render/hosting secrets, never in Git) and
    NEVER exposes any credential helper panel or `/api/v1/auth/dev-accounts` endpoint.
  - In local development (`APP_ENV=local`): generates 4 distinct test passwords for
    `user1`–`user4`, hashes them into `local_users`, and writes gitignored
    `.routewise_local/LOCAL_DEV_TEST_CREDENTIALS.txt`.
- **Honest limitations:** Suitable for an online portfolio/interview demo, NOT a full
  enterprise IAM system (lacks MFA, password reset flows, account lockout/rate limiting,
  refresh token rotation, and external OIDC/SSO).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import jwt

from routewise.config import Settings
from routewise.observability.logging_config import get_logger
from routewise.storage.database import DatabaseManager

if TYPE_CHECKING:
    from routewise.observability.event_logger import ApplicationEventLogger

logger = get_logger("routewise.auth.local_auth")

PBKDF2_ITERATIONS = 200_000
_MIN_SECRET_LEN = 32

LOCAL_DEV_USER_SPECS: list[dict[str, str]] = [
    {
        "username": "admin",
        "display_name": "Administrator — Compliance Reviewer",
        "tenant_id": "tenant-acme",
        "role": "admin",
    },
    {
        "username": "user1",
        "display_name": "User 1 — Dairy Ops Analyst (Acme)",
        "tenant_id": "tenant-acme",
        "role": "user",
    },
    {
        "username": "user2",
        "display_name": "User 2 — Cold-Chain QA (Acme)",
        "tenant_id": "tenant-acme",
        "role": "user",
    },
    {
        "username": "user3",
        "display_name": "User 3 — Reefer Logistics (Acme)",
        "tenant_id": "tenant-acme",
        "role": "user",
    },
    {
        "username": "user4",
        "display_name": "User 4 — Trade Compliance (Globex)",
        "tenant_id": "tenant-globex",
        "role": "user",
    },
]


class InvalidCredentialsError(PermissionError):
    """Raised when username or password verification fails."""


class SessionAuthenticationError(PermissionError):
    """Raised when a JWT token is missing, malformed, tampered, expired, or revoked."""


@dataclass
class AuthSession:
    username: str
    display_name: str
    tenant_id: str
    role: str
    expires_at: str
    jti: str = ""


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PBKDF2_ITERATIONS,
    )
    return dk.hex()


def _generate_dev_password(username: str) -> str:
    """Generate a unique local-development test password (never a real user password)."""
    suffix = secrets.token_hex(4)
    return f"DairyDev-{username}-{suffix}!"


class LocalAuthService:
    """JWT authentication service managing PBKDF2-hashed users, HS256 JWTs, and revocation."""

    def __init__(
        self,
        db: DatabaseManager,
        settings: Settings,
        event_logger: ApplicationEventLogger | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.event_logger = event_logger
        self.credentials_json_path: Path = settings.resolved_local_creds_json_path()
        self.credentials_txt_path: Path = settings.resolved_local_creds_txt_path()
        self.jwt_secret_path: Path = settings.resolved_local_jwt_secret_path()
        self._jwt_secret: str = self._resolve_jwt_secret()

    @property
    def is_local_dev_env(self) -> bool:
        return self.settings.app_env.lower() == "local"

    def _resolve_jwt_secret(self) -> str:
        """Load signing secret from env (`JWT_SECRET_KEY`), or generate gitignored local dev secret."""
        env_secret = (self.settings.jwt_secret_key or "").strip()
        if env_secret and not env_secret.lower().startswith(("your_", "change_me", "placeholder")):
            if len(env_secret) < _MIN_SECRET_LEN and not self.is_local_dev_env:
                raise RuntimeError(
                    f"JWT_SECRET_KEY must be at least {_MIN_SECRET_LEN} characters in non-local environments."
                )
            return env_secret

        if not self.is_local_dev_env:
            raise RuntimeError(
                "JWT_SECRET_KEY must be configured in hosting environment secrets when APP_ENV != 'local'."
            )

        # Local-dev convenience: persist a random 64-char hex secret in gitignored .routewise_local/
        if self.jwt_secret_path.exists():
            existing = self.jwt_secret_path.read_text(encoding="utf-8").strip()
            if len(existing) >= _MIN_SECRET_LEN:
                return existing

        generated = secrets.token_hex(32)
        self.jwt_secret_path.parent.mkdir(parents=True, exist_ok=True)
        self.jwt_secret_path.write_text(generated, encoding="utf-8")
        return generated

    def _upsert_users(self, passwords_by_user: dict[str, str]) -> None:
        now_iso = _now_utc().isoformat()
        with self.db.write_connection() as conn:
            for spec in LOCAL_DEV_USER_SPECS:
                uname = spec["username"]
                plain_pw = passwords_by_user.get(uname)
                if not plain_pw:
                    continue
                existing = self.db.execute_fetchone(
                    conn,
                    "SELECT username, password_salt, password_hash, role FROM local_users WHERE username = %s",
                    (uname,),
                )
                if existing:
                    expected = _hash_password(plain_pw, existing["password_salt"])
                    if not hmac.compare_digest(expected, existing["password_hash"]) or existing.get("role") != spec["role"]:
                        salt_hex = secrets.token_hex(16)
                        pw_hash = _hash_password(plain_pw, salt_hex)
                        self.db.execute_write(
                            conn,
                            """
                            UPDATE local_users
                            SET display_name = %s, tenant_id = %s, role = %s,
                                password_salt = %s, password_hash = %s
                            WHERE username = %s
                            """,
                            (
                                spec["display_name"],
                                spec["tenant_id"],
                                spec["role"],
                                salt_hex,
                                pw_hash,
                                uname,
                            ),
                        )
                else:
                    salt_hex = secrets.token_hex(16)
                    pw_hash = _hash_password(plain_pw, salt_hex)
                    self.db.execute_write(
                        conn,
                        """
                        INSERT INTO local_users (
                            username, display_name, tenant_id, role,
                            password_salt, password_hash, created_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            uname,
                            spec["display_name"],
                            spec["tenant_id"],
                            spec["role"],
                            salt_hex,
                            pw_hash,
                            now_iso,
                        ),
                    )
            conn.commit()

    def _upsert_extra_reviewers(self) -> None:
        """Seed optional trusted reviewer accounts from EXTRA_REVIEWERS_JSON (role='reviewer')."""
        raw = (self.settings.extra_reviewers_json or "").strip()
        if not raw:
            return
        try:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                return
        except json.JSONDecodeError:
            logger.error("EXTRA_REVIEWERS_JSON is not valid JSON; skipping extra reviewers.")
            return

        now_iso = _now_utc().isoformat()
        count = 0
        with self.db.write_connection() as conn:
            for raw_name, raw_pw in parsed.items():
                uname = str(raw_name).strip().lower()
                plain_pw = str(raw_pw or "")
                if not uname or not plain_pw:
                    continue
                display_name = f"Reviewer — {uname}"
                existing = self.db.execute_fetchone(
                    conn,
                    "SELECT username, password_salt, password_hash, role FROM local_users WHERE username = %s",
                    (uname,),
                )
                if existing:
                    expected = _hash_password(plain_pw, existing["password_salt"])
                    if not hmac.compare_digest(expected, existing["password_hash"]) or existing.get("role") != "reviewer":
                        salt_hex = secrets.token_hex(16)
                        pw_hash = _hash_password(plain_pw, salt_hex)
                        self.db.execute_write(
                            conn,
                            """
                            UPDATE local_users
                            SET display_name = %s, tenant_id = %s, role = %s,
                                password_salt = %s, password_hash = %s
                            WHERE username = %s
                            """,
                            (display_name, "tenant-acme", "reviewer", salt_hex, pw_hash, uname),
                        )
                else:
                    salt_hex = secrets.token_hex(16)
                    pw_hash = _hash_password(plain_pw, salt_hex)
                    self.db.execute_write(
                        conn,
                        """
                        INSERT INTO local_users (
                            username, display_name, tenant_id, role,
                            password_salt, password_hash, created_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (uname, display_name, "tenant-acme", "reviewer", salt_hex, pw_hash, now_iso),
                    )
                count += 1
            conn.commit()
        if count:
            logger.info("Synchronized %d extra reviewer account(s) from environment secrets.", count)

    def ensure_local_dev_users(self) -> dict[str, str]:
        """Seed demo accounts with salted PBKDF2 hashes.

        - If `DEMO_USER_PASSWORDS_JSON` is provided in hosting secrets (used for online
          deployment), hashes those passwords into PostgreSQL without writing any file.
        - Otherwise, if `APP_ENV=local`, generates 4 distinct local test passwords and
          writes gitignored `.routewise_local/LOCAL_DEV_TEST_CREDENTIALS.txt`.
        - In non-local environments without `DEMO_USER_PASSWORDS_JSON`, does NOT create
          default passwords (expects pre-provisioned users in PostgreSQL).
        """
        env_pw_json = (self.settings.demo_user_passwords_json or "").strip()
        if env_pw_json:
            try:
                parsed = json.loads(env_pw_json)
                if isinstance(parsed, dict):
                    clean = {str(k).strip().lower(): str(v) for k, v in parsed.items() if v}
                    self._upsert_users(clean)
                    self._upsert_extra_reviewers()
                    logger.info("Synchronized %d demo user account(s) from environment secrets.", len(clean))
                    return {}
            except json.JSONDecodeError:
                logger.error("DEMO_USER_PASSWORDS_JSON is not valid JSON; skipping demo user sync.")
                return {}

        if not self.is_local_dev_env:
            logger.info("APP_ENV=%s without DEMO_USER_PASSWORDS_JSON; skipping local dev password generation.", self.settings.app_env)
            return {}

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

        self._upsert_users(dev_passwords)
        self._upsert_extra_reviewers()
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
            "These four fictional accounts are for testing JWT login and per-user",
            "conversation isolation locally. Passwords are stored in the database as",
            "salted PBKDF2-SHA256 hashes (200,000 iterations).",
            "",
        ]
        for spec in LOCAL_DEV_USER_SPECS:
            uname = spec["username"]
            lines.append(
                f"Username : {uname}\n"
                f"Password : {dev_passwords[uname]}\n"
                f"Account  : {spec['display_name']}\n"
                f"Tenant   : {spec['tenant_id']} | Role: {spec['role']}\n"
                "-------------------------------------------------------------------------"
            )
        self.credentials_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def list_dev_accounts(self) -> list[dict[str, str]]:
        """Return non-sensitive user metadata ONLY when `APP_ENV=local` (never passwords)."""
        if not self.is_local_dev_env:
            return []
        with self.db.write_connection() as conn:
            rows = self.db.execute_fetchall(
                conn,
                "SELECT username, display_name, tenant_id, role FROM local_users ORDER BY username ASC",
            )
        return [
            {
                "username": r["username"],
                "display_name": r["display_name"],
                "tenant_id": r["tenant_id"],
                "role": r.get("role", "user"),
            }
            for r in rows
        ]

    def _issue_jwt(
        self,
        username: str,
        display_name: str,
        tenant_id: str,
        role: str,
        expires_delta: timedelta | None = None,
    ) -> tuple[str, AuthSession]:
        now = _now_utc()
        exp = now + (expires_delta if expires_delta is not None else timedelta(minutes=self.settings.jwt_expire_minutes))
        jti = uuid.uuid4().hex
        payload = {
            "sub": username,
            "tenant_id": tenant_id,
            "role": role,
            "display_name": display_name,
            "jti": jti,
            "iat": int(now.timestamp()),
            "exp": int(exp.timestamp()),
        }
        token = jwt.encode(payload, self._jwt_secret, algorithm=self.settings.jwt_algorithm)
        return token, AuthSession(
            username=username,
            display_name=display_name,
            tenant_id=tenant_id,
            role=role,
            expires_at=exp.isoformat(),
            jti=jti,
        )

    def login(self, username: str, password: str) -> tuple[str, AuthSession]:
        """Verify salted PBKDF2 password hash and issue a signed HS256 JWT."""
        cleaned_user = (username or "").strip().lower()
        if not cleaned_user or not password:
            raise InvalidCredentialsError("Username and password are required.")

        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                """
                SELECT username, display_name, tenant_id, role, password_salt, password_hash
                FROM local_users
                WHERE username = %s
                """,
                (cleaned_user,),
            )
        if not row:
            logger.warning(
                "Login rejected: unknown username=%s",
                cleaned_user[:32],
                extra={"event": "jwt_login_failed"},
            )
            if self.event_logger is not None:
                self.event_logger.record(
                    event_category="auth",
                    event_type="auth_login_failed",
                    severity="WARNING",
                    message=f"Login rejected for unknown username '{cleaned_user[:32]}'.",
                    details={"reason": "unknown_username", "attempted_username": cleaned_user[:32]},
                )
            raise InvalidCredentialsError("Invalid username or password.")

        computed = _hash_password(password, row["password_salt"])
        if not hmac.compare_digest(computed, row["password_hash"]):
            logger.warning(
                "Login rejected: invalid password for username=%s",
                cleaned_user[:32],
                extra={"user_id": row["username"], "event": "jwt_login_failed"},
            )
            if self.event_logger is not None:
                self.event_logger.record(
                    event_category="auth",
                    event_type="auth_login_failed",
                    severity="WARNING",
                    tenant_id=row["tenant_id"],
                    user_id=row["username"],
                    message=f"Login rejected (invalid password) for user '{row['username']}'.",
                    details={"reason": "invalid_password"},
                )
            raise InvalidCredentialsError("Invalid username or password.")

        token, sess = self._issue_jwt(
            username=row["username"],
            display_name=row["display_name"],
            tenant_id=row["tenant_id"],
            role=row.get("role") or "user",
        )
        logger.info(
            "JWT issued for user=%s tenant=%s role=%s",
            sess.username,
            sess.tenant_id,
            sess.role,
            extra={"user_id": sess.username, "tenant_id": sess.tenant_id, "event": "jwt_login"},
        )
        if self.event_logger is not None:
            self.event_logger.record(
                event_category="auth",
                event_type="auth_login_success",
                severity="INFO",
                tenant_id=sess.tenant_id,
                user_id=sess.username,
                message=f"Authenticated user '{sess.username}' (role={sess.role}).",
                details={"role": sess.role},
            )
        return token, sess

    def _is_jti_revoked(self, jti: str) -> bool:
        if not jti:
            return True
        with self.db.write_connection() as conn:
            row = self.db.execute_fetchone(
                conn,
                "SELECT jti FROM revoked_tokens WHERE jti = %s",
                (jti,),
            )
        return row is not None

    def verify_session(self, raw_token: str | None) -> AuthSession:
        """Verify HS256 JWT signature, expiry (`exp`), required claims, and revocation list."""
        token = (raw_token or "").strip()
        if not token:
            raise SessionAuthenticationError("Authentication required. Please sign in.")

        try:
            claims = jwt.decode(
                token,
                self._jwt_secret,
                algorithms=[self.settings.jwt_algorithm],
                options={"require": ["sub", "tenant_id", "exp", "jti"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise SessionAuthenticationError("Your session has expired. Please sign in again.") from exc
        except jwt.InvalidTokenError as exc:
            raise SessionAuthenticationError("Invalid authentication token. Please sign in again.") from exc

        jti = str(claims.get("jti", ""))
        if self._is_jti_revoked(jti):
            raise SessionAuthenticationError("Session has been logged out. Please sign in again.")

        exp_ts = int(claims["exp"])
        exp_iso = datetime.fromtimestamp(exp_ts, tz=timezone.utc).isoformat()
        return AuthSession(
            username=str(claims["sub"]),
            display_name=str(claims.get("display_name") or claims["sub"]),
            tenant_id=str(claims["tenant_id"]),
            role=str(claims.get("role") or "user"),
            expires_at=exp_iso,
            jti=jti,
        )

    def logout(self, raw_token: str | None) -> bool:
        """Revoke a JWT by persisting its `jti` in `revoked_tokens`."""
        token = (raw_token or "").strip()
        if not token:
            return False
        try:
            claims = jwt.decode(
                token,
                self._jwt_secret,
                algorithms=[self.settings.jwt_algorithm],
                options={"verify_exp": False},
            )
        except jwt.InvalidTokenError:
            return False

        jti = str(claims.get("jti") or "")
        username = str(claims.get("sub") or "unknown")
        if not jti:
            return False
        exp_ts = claims.get("exp")
        exp_iso = (
            datetime.fromtimestamp(int(exp_ts), tz=timezone.utc).isoformat()
            if exp_ts
            else _now_utc().isoformat()
        )
        now_iso = _now_utc().isoformat()
        with self.db.write_connection() as conn:
            self.db.execute_write(
                conn,
                """
                INSERT INTO revoked_tokens (jti, username, expires_at, revoked_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (jti) DO NOTHING
                """,
                (jti, username, exp_iso, now_iso),
            )
            conn.commit()
        if self.event_logger is not None:
            self.event_logger.record(
                event_category="auth",
                event_type="auth_logout",
                severity="INFO",
                tenant_id=str(claims.get("tenant_id") or "") or None,
                user_id=username if username != "unknown" else None,
                message=f"Revoked JWT session on logout for user '{username}'.",
                emit_to_stdout=True,
            )
        return True
