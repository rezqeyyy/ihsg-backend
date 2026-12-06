"""
Accounts and subscriptions (supervisor's feedback: "subscription-based, e.g. RM 50 per month;
a company with 100 remisiers subscribes as one: RM 1,000 + RM 10 per user").

Plans
    free        RM 0     - estimates of sessions that have already opened (delayed), accuracy,
                           performance, history, data quality, business pages
    individual  RM 50/m  - + the pre-market estimate before 09:00 WIB, scenario simulator
    corporate   RM 1,000/m + RM 10 per user per month - individual features for every member
                           (members are added by e-mail by the company owner, up to the seats bought)

Payment
    IHSG_PAYMENT_MODE=demo (default): a simulated checkout for the prototype / exhibition; no money moves.
    A real gateway (Stripe, Billplz, Midtrans, Xendit ...) plugs in at create_checkout() and
    confirm_payment(): create the payment there, and activate the subscription from the gateway's
    webhook instead of from the demo "Pay" button.

Storage: the same database as the forecast log (SQLite file or PostgreSQL via IHSG_DATABASE_URL).
Tokens: HMAC-signed (stdlib only), secret from IHSG_AUTH_SECRET.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import service as svc

WIB = ZoneInfo("Asia/Jakarta")
PAYMENT_MODE = os.environ.get("IHSG_PAYMENT_MODE", "demo")
SECRET = os.environ.get("IHSG_AUTH_SECRET") or "dev-secret-change-me"
TOKEN_DAYS = int(os.environ.get("IHSG_TOKEN_DAYS", "30"))
PERIOD_DAYS = 30
MIN_SEATS, MAX_SEATS = 5, 5000
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class BillingError(ValueError):
    """User-facing error (HTTP 400)."""


class AuthError(PermissionError):
    """Missing / invalid login (HTTP 401)."""


# ---------------------------------------------------------------------------
# prices (from metadata.json -> business, written by the notebook, Section 8c)
# ---------------------------------------------------------------------------
def prices(meta: dict | None = None) -> dict:
    b = (meta or {}).get("business") or {}
    return {"individual_rm": float(b.get("individual_rm", 50)),
            "corporate_base_rm": float(b.get("corporate_base_rm", 1000)),
            "corporate_per_user_rm": float(b.get("corporate_per_user_rm", 10))}


def plan_catalogue(meta: dict | None = None) -> dict:
    p = prices(meta)
    return {
        "currency": "RM", "period_days": PERIOD_DAYS, "payment_mode": PAYMENT_MODE,
        "min_seats": MIN_SEATS, "max_seats": MAX_SEATS,
        "plans": [
            {"id": "free", "price_rm": 0, "per_user_rm": 0,
             "features": ["delayed_estimate", "accuracy", "performance", "history", "data_quality"]},
            {"id": "individual", "price_rm": p["individual_rm"], "per_user_rm": 0,
             "features": ["premarket_estimate", "simulator", "drivers", "delayed_estimate", "accuracy",
                          "performance", "history", "data_quality"]},
            {"id": "corporate", "price_rm": p["corporate_base_rm"], "per_user_rm": p["corporate_per_user_rm"],
             "features": ["premarket_estimate", "simulator", "drivers", "team_accounts", "member_management",
                          "delayed_estimate", "accuracy", "performance", "history", "data_quality"]},
        ],
    }


def price_for(plan: str, seats: int, meta: dict | None = None) -> float:
    p = prices(meta)
    if plan == "individual":
        return p["individual_rm"]
    if plan == "corporate":
        return p["corporate_base_rm"] + seats * p["corporate_per_user_rm"]
    raise BillingError(f"Unknown plan '{plan}'.")


# ---------------------------------------------------------------------------
# schema
# ---------------------------------------------------------------------------
_TABLES = [
    """CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY, email TEXT UNIQUE, name TEXT, password_hash TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS organizations (
        id TEXT PRIMARY KEY, name TEXT, owner_id TEXT, created_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS org_members (
        org_id TEXT, email TEXT, role TEXT, added_at TEXT, PRIMARY KEY (org_id, email))""",
    """CREATE TABLE IF NOT EXISTS subscriptions (
        id TEXT PRIMARY KEY, owner_type TEXT, owner_id TEXT, plan TEXT, seats INTEGER,
        amount_rm DOUBLE PRECISION, status TEXT, started_at TEXT, current_period_end TEXT,
        cancel_at_period_end INTEGER, updated_at TEXT)""",
    """CREATE TABLE IF NOT EXISTS payments (
        id TEXT PRIMARY KEY, user_id TEXT, subscription_id TEXT, plan TEXT, seats INTEGER, org_name TEXT,
        amount_rm DOUBLE PRECISION, method TEXT, status TEXT, reference TEXT, created_at TEXT, paid_at TEXT,
        kind TEXT, list_price_rm DOUBLE PRECISION, credit_rm DOUBLE PRECISION)""",
]
# columns added after the first release (plan changes); added to older databases on start
_MIGRATIONS = [
    ("payments", "kind", "TEXT"),
    ("payments", "list_price_rm", "DOUBLE PRECISION"),
    ("payments", "credit_rm", "DOUBLE PRECISION"),
]
_ready = False


def _db():
    global _ready
    c = svc._db()
    if not _ready:
        for sql in _TABLES:
            c.run(sql)
        c.c.commit()
        for table, col, typ in _MIGRATIONS:
            try:
                c.run(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
                c.c.commit()
            except Exception:   # column already there
                c.c.rollback()
        _ready = True
    return c


def _now() -> datetime:
    return datetime.now(WIB).replace(microsecond=0)


def _iso(d: datetime) -> str:
    return d.isoformat()


def _id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


# ---------------------------------------------------------------------------
# passwords and tokens (stdlib only)
# ---------------------------------------------------------------------------
def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 200_000)
    return f"pbkdf2$200000${salt.hex()}${dk.hex()}"


def check_password(pw: str, stored: str) -> bool:
    try:
        _, it, salt, dk = stored.split("$")
        new = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), int(it))
        return hmac.compare_digest(new.hex(), dk)
    except Exception:  # noqa: BLE001
        return False


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def make_token(user_id: str) -> str:
    body = _b64(json.dumps({"uid": user_id, "exp": int(time.time()) + TOKEN_DAYS * 86400}).encode())
    sig = _b64(hmac.new(SECRET.encode(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def read_token(token: str | None) -> str | None:
    if not token or "." not in token:
        return None
    body, sig = token.rsplit(".", 1)
    good = _b64(hmac.new(SECRET.encode(), body.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, good):
        return None
    try:
        data = json.loads(_unb64(body))
    except Exception:  # noqa: BLE001
        return None
    return data["uid"] if data.get("exp", 0) > time.time() else None


# ---------------------------------------------------------------------------
# users
# ---------------------------------------------------------------------------
def _public_user(u: dict) -> dict:
    return {"id": u["id"], "email": u["email"], "name": u["name"], "created_at": u["created_at"]}


def register(email: str, password: str, name: str) -> dict:
    email = (email or "").strip().lower()
    name = (name or "").strip()
    if not EMAIL_RE.match(email):
        raise BillingError("Please enter a valid e-mail address.")
    if len(password or "") < 8:
        raise BillingError("The password must have at least 8 characters.")
    if not name:
        raise BillingError("Please enter your name.")
    with _db() as c:
        if c.rows("SELECT id FROM users WHERE email = ?", (email,)):
            raise BillingError("An account with this e-mail already exists. Please log in.")
        u = {"id": _id("usr"), "email": email, "name": name[:80], "password_hash": hash_password(password),
             "created_at": _iso(_now())}
        c.run("INSERT INTO users (id, email, name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
              (u["id"], u["email"], u["name"], u["password_hash"], u["created_at"]))
    return {"token": make_token(u["id"]), "user": _public_user(u)}


def login(email: str, password: str) -> dict:
    email = (email or "").strip().lower()
    with _db() as c:
        rows = c.rows("SELECT * FROM users WHERE email = ?", (email,))
    if not rows or not check_password(password or "", rows[0]["password_hash"]):
        raise AuthError("Wrong e-mail or password.")
    return {"token": make_token(rows[0]["id"]), "user": _public_user(rows[0])}


def get_user(user_id: str | None) -> dict | None:
    if not user_id:
        return None
    with _db() as c:
        rows = c.rows("SELECT * FROM users WHERE id = ?", (user_id,))
    return rows[0] if rows else None


def user_from_token(token: str | None) -> dict | None:
    return get_user(read_token(token))


# ---------------------------------------------------------------------------
# subscriptions
# ---------------------------------------------------------------------------
def _effective(sub: dict | None) -> dict | None:
    """Subscription with its status recomputed (expired after the period end)."""
    if not sub:
        return None
    sub = dict(sub)
    if sub["status"] == "active" and datetime.fromisoformat(sub["current_period_end"]) < _now():
        sub["status"] = "expired"
    sub["cancel_at_period_end"] = bool(sub.get("cancel_at_period_end"))
    return sub


def _latest_sub(c, owner_type: str, owner_id: str) -> dict | None:
    rows = c.rows("SELECT * FROM subscriptions WHERE owner_type = ? AND owner_id = ? ORDER BY current_period_end DESC",
                  (owner_type, owner_id))
    return _effective(rows[0]) if rows else None


def _owned_org(c, user_id: str) -> dict | None:
    rows = c.rows("SELECT * FROM organizations WHERE owner_id = ?", (user_id,))
    return rows[0] if rows else None


def _member_orgs(c, email: str) -> list[dict]:
    return c.rows("SELECT o.*, m.role FROM org_members m JOIN organizations o ON o.id = m.org_id WHERE m.email = ?",
                  (email,))


def entitlement(user: dict | None) -> dict:
    """What the user may see: the highest plan in force (Corporate > Individual > Free) and where it comes from.

    A user can hold more than one at once (e.g. an Individual plan bought before upgrading with an older
    version, or an Individual plan while also being added to a company); the bigger plan always wins.
    """
    if not user:
        return {"plan": "free", "source": None, "paid": False}
    with _db() as c:
        for org in sorted(_member_orgs(c, user["email"]), key=lambda o: o["role"] != "owner"):
            s = _latest_sub(c, "org", org["id"])
            if s and s["status"] == "active":
                n = c.rows("SELECT COUNT(*) AS n FROM org_members WHERE org_id = ?", (org["id"],))[0]["n"]
                if n <= s["seats"] or org["role"] == "owner":
                    return {"plan": "corporate", "source": "org", "org": org["name"], "org_id": org["id"],
                            "role": org["role"], "paid": True, "until": s["current_period_end"]}
        own = _latest_sub(c, "user", user["id"])
        if own and own["status"] == "active":
            return {"plan": "individual", "source": "own", "paid": True, "until": own["current_period_end"]}
    return {"plan": "free", "source": None, "paid": False}


def account(user: dict) -> dict:
    with _db() as c:
        own = _latest_sub(c, "user", user["id"])
        org = _owned_org(c, user["id"])
        org_out = None
        if org:
            s = _latest_sub(c, "org", org["id"])
            members = c.rows("SELECT email, role, added_at FROM org_members WHERE org_id = ? ORDER BY added_at", (org["id"],))
            org_out = {"id": org["id"], "name": org["name"], "subscription": s, "members": members}
        pays = c.rows("SELECT id, plan, seats, org_name, amount_rm, list_price_rm, credit_rm, kind, method, status, "
                      "reference, created_at, paid_at "
                      "FROM payments WHERE user_id = ? ORDER BY created_at DESC", (user["id"],))
    return svc.clean_json({"user": _public_user(user), "entitlement": entitlement(user),
                           "subscription": own, "organization": org_out, "payments": pays,
                           "payment_mode": PAYMENT_MODE})


RANK = {"free": 0, "individual": 1, "corporate": 2}


def _holding(c, user: dict) -> dict | None:
    """The active subscription this user pays for, biggest first: the company they own, then their own Individual."""
    org = _owned_org(c, user["id"])
    if org:
        s = _latest_sub(c, "org", org["id"])
        if s and s["status"] == "active":
            return s
    own = _latest_sub(c, "user", user["id"])
    if own and own["status"] == "active":
        return own
    return None


def _quote(c, user: dict, plan: str, seats: int, meta: dict | None) -> dict:
    """Price of a checkout, given what the user already has.

    new      - no active paid plan: full price, 30 days from payment
    renew    - same plan (and same seats): full price, adds 30 days to the current end date
    upgrade  - Individual -> Corporate, or more Corporate seats: the new plan starts at once for 30 days;
               the unused part of the current period is credited (amount paid x days left / 30)
    Downgrades (Corporate -> Individual, fewer seats) are refused while the plan is active: cancel the
    renewal and choose the smaller plan after the period ends.
    """
    if plan not in ("individual", "corporate"):
        raise BillingError("Choose the individual or the corporate plan.")
    if plan == "corporate":
        seats = int(seats or 0)
        if not MIN_SEATS <= seats <= MAX_SEATS:
            raise BillingError(f"The corporate plan needs between {MIN_SEATS} and {MAX_SEATS} users.")
    else:
        seats = 1
    list_price = price_for(plan, seats, meta)
    cur = _holding(c, user)
    out = {"plan": plan, "seats": seats, "list_price_rm": list_price, "credit_rm": 0.0, "credit_days": 0,
           "amount_rm": list_price, "kind": "new", "from_plan": None, "from_seats": None,
           "period_end": None}
    if not cur:
        ent = entitlement(user)
        if ent["source"] == "org" and ent.get("role") == "member":
            raise BillingError(f"Your access is already paid for by {ent['org']}. "
                               "Ask the company account owner to change the plan.")
        out["period_end"] = _iso(_now() + timedelta(days=PERIOD_DAYS))
        return out

    out["from_plan"], out["from_seats"] = cur["plan"], int(cur["seats"] or 1)
    if RANK[plan] < RANK[cur["plan"]] or (plan == cur["plan"] == "corporate" and seats < out["from_seats"]):
        raise BillingError("Downgrading is not possible while your plan is active. Cancel the renewal on the "
                           "Account page and choose the smaller plan after the current period ends.")
    end = datetime.fromisoformat(cur["current_period_end"])
    if plan == cur["plan"] and seats == out["from_seats"]:
        out["kind"] = "renew"
        out["period_end"] = _iso(end + timedelta(days=PERIOD_DAYS))
        return out
    # upgrade: credit the unused time of what was paid
    left = max(0.0, (end - _now()).total_seconds())
    credit = round(float(cur["amount_rm"] or 0) * left / (PERIOD_DAYS * 86400), 2)
    credit = min(credit, list_price)
    out.update(kind="upgrade", credit_rm=credit, credit_days=int(left // 86400),
               amount_rm=round(list_price - credit, 2), period_end=_iso(_now() + timedelta(days=PERIOD_DAYS)))
    return out


def quote(user: dict, plan: str, seats: int = 0, meta: dict | None = None) -> dict:
    with _db() as c:
        return svc.clean_json(_quote(c, user, plan, seats, meta))


def create_checkout(user: dict, plan: str, seats: int = 0, org_name: str = "", meta: dict | None = None) -> dict:
    org_name = (org_name or "").strip()
    with _db() as c:
        q = _quote(c, user, plan, seats, meta)
        if q["plan"] == "corporate" and not _owned_org(c, user["id"]) and not org_name:
            raise BillingError("Please enter the company name.")
    pay = {"id": _id("pay"), "user_id": user["id"], "plan": q["plan"], "seats": q["seats"], "org_name": org_name[:120],
           "amount_rm": q["amount_rm"], "list_price_rm": q["list_price_rm"], "credit_rm": q["credit_rm"],
           "kind": q["kind"], "status": "pending", "created_at": _iso(_now())}
    with _db() as c:
        c.run("INSERT INTO payments (id, user_id, plan, seats, org_name, amount_rm, list_price_rm, credit_rm, kind, "
              "status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
              (pay["id"], pay["user_id"], pay["plan"], pay["seats"], pay["org_name"], pay["amount_rm"],
               pay["list_price_rm"], pay["credit_rm"], pay["kind"], "pending", pay["created_at"]))
    return svc.clean_json({"payment": pay, "quote": q, "payment_mode": PAYMENT_MODE})


def get_payment(user: dict, payment_id: str) -> dict:
    with _db() as c:
        rows = c.rows("SELECT * FROM payments WHERE id = ? AND user_id = ?", (payment_id, user["id"]))
    if not rows:
        raise BillingError("Payment not found.")
    return svc.clean_json({"payment": rows[0], "payment_mode": PAYMENT_MODE})


def confirm_payment(user: dict, payment_id: str, method: str, meta: dict | None = None) -> dict:
    """Demo gateway: mark the payment as paid and activate / extend the subscription."""
    if PAYMENT_MODE != "demo":
        raise BillingError("Payments are confirmed by the payment gateway, not by this endpoint.")
    if method not in ("card", "fpx", "ewallet"):
        raise BillingError("Choose a payment method.")
    now = _now()
    with _db() as c:
        rows = c.rows("SELECT * FROM payments WHERE id = ? AND user_id = ?", (payment_id, user["id"]))
        if not rows:
            raise BillingError("Payment not found.")
        pay = rows[0]
        if pay["status"] == "paid":
            raise BillingError("This payment has already been paid.")
        # the situation may have changed since the order was made (another payment, period ended...):
        # re-check the kind of change; the amount stays as quoted, valid for one hour
        q = _quote(c, user, pay["plan"], pay["seats"], meta)
        age = (now - datetime.fromisoformat(pay["created_at"])).total_seconds()
        if q["kind"] != (pay.get("kind") or q["kind"]) or age > 3600:
            c.run("UPDATE payments SET status = 'failed' WHERE id = ?", (payment_id,))
            c.c.commit()
            raise BillingError("This order is out of date (your plan changed or it is older than one hour). "
                               "Please choose the plan again.")
        if pay.get("list_price_rm") is not None:
            q["list_price_rm"] = float(pay["list_price_rm"])
        old = _holding(c, user)
        if q["kind"] == "upgrade" and old:
            c.run("UPDATE subscriptions SET status = 'replaced', current_period_end = ?, updated_at = ? WHERE id = ?",
                  (_iso(now), _iso(now), old["id"]))
        if pay["plan"] == "corporate":
            org = _owned_org(c, user["id"])
            if not org:
                org = {"id": _id("org"), "name": pay["org_name"], "owner_id": user["id"], "created_at": _iso(now)}
                c.run("INSERT INTO organizations (id, name, owner_id, created_at) VALUES (?, ?, ?, ?)",
                      (org["id"], org["name"], org["owner_id"], org["created_at"]))
            if not c.rows("SELECT 1 FROM org_members WHERE org_id = ? AND email = ?", (org["id"], user["email"])):
                c.run("INSERT INTO org_members (org_id, email, role, added_at) VALUES (?, ?, ?, ?)",
                      (org["id"], user["email"], "owner", _iso(now)))
            owner_type, owner_id = "org", org["id"]
        else:
            owner_type, owner_id = "user", user["id"]
        cur = _latest_sub(c, owner_type, owner_id)
        if q["kind"] == "renew" and cur and cur["status"] == "active":
            # renewal: 30 more days from the current period end
            end = datetime.fromisoformat(cur["current_period_end"]) + timedelta(days=PERIOD_DAYS)
            c.run("UPDATE subscriptions SET current_period_end = ?, amount_rm = ?, cancel_at_period_end = 0, "
                  "updated_at = ? WHERE id = ?", (_iso(end), pay["amount_rm"], _iso(now), cur["id"]))
            sub_id = cur["id"]
        else:
            # new plan or upgrade: a fresh 30-day period from now (amount_rm = the full price of the plan,
            # used to value unused days at the next upgrade)
            sub_id = _id("sub")
            c.run("INSERT INTO subscriptions (id, owner_type, owner_id, plan, seats, amount_rm, status, started_at, "
                  "current_period_end, cancel_at_period_end, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                  (sub_id, owner_type, owner_id, pay["plan"], pay["seats"], q["list_price_rm"], "active", _iso(now),
                   _iso(now + timedelta(days=PERIOD_DAYS)), 0, _iso(now)))
        ref = f"DEMO-{now:%Y%m%d}-{secrets.token_hex(3).upper()}"
        c.run("UPDATE payments SET status = 'paid', method = ?, reference = ?, paid_at = ?, subscription_id = ? WHERE id = ?",
              (method, ref, _iso(now), sub_id, payment_id))
    return account(user)


def cancel(user: dict, resume: bool = False) -> dict:
    """Stop (or resume) automatic renewal; access stays until the end of the paid period."""
    with _db() as c:
        org = _owned_org(c, user["id"])
        subs = [s for s in (_latest_sub(c, "user", user["id"]), org and _latest_sub(c, "org", org["id"])) if s]
        active = [s for s in subs if s["status"] == "active"]
        if not active:
            raise BillingError("You have no active subscription.")
        for s in active:
            c.run("UPDATE subscriptions SET cancel_at_period_end = ?, updated_at = ? WHERE id = ?",
                  (0 if resume else 1, _iso(_now()), s["id"]))
    return account(user)


def add_member(user: dict, email: str) -> dict:
    email = (email or "").strip().lower()
    if not EMAIL_RE.match(email):
        raise BillingError("Please enter a valid e-mail address.")
    with _db() as c:
        org = _owned_org(c, user["id"])
        if not org:
            raise BillingError("Only the owner of a corporate subscription can add members.")
        s = _latest_sub(c, "org", org["id"])
        if not s or s["status"] != "active":
            raise BillingError("The corporate subscription is not active.")
        n = c.rows("SELECT COUNT(*) AS n FROM org_members WHERE org_id = ?", (org["id"],))[0]["n"]
        if c.rows("SELECT 1 FROM org_members WHERE org_id = ? AND email = ?", (org["id"], email)):
            raise BillingError("This e-mail is already a member.")
        if n >= s["seats"]:
            raise BillingError(f"All {s['seats']} seats are used. Buy more seats to add members.")
        c.run("INSERT INTO org_members (org_id, email, role, added_at) VALUES (?, ?, ?, ?)",
              (org["id"], email, "member", _iso(_now())))
    return account(user)


def remove_member(user: dict, email: str) -> dict:
    email = (email or "").strip().lower()
    with _db() as c:
        org = _owned_org(c, user["id"])
        if not org:
            raise BillingError("Only the owner of a corporate subscription can remove members.")
        if email == user["email"]:
            raise BillingError("The owner cannot be removed.")
        c.run("DELETE FROM org_members WHERE org_id = ? AND email = ?", (org["id"], email))
    return account(user)


# ---------------------------------------------------------------------------
# access rules for the estimates
# ---------------------------------------------------------------------------
def session_opened(target_date: str) -> bool:
    """True once the IDX session of target_date has opened (09:00 WIB)."""
    t = datetime.fromisoformat(f"{target_date}T09:00:00").replace(tzinfo=WIB)
    return _now() >= t


def locked_estimate(est: dict) -> dict:
    """What a free user receives for a session that has not opened yet: no numbers, only the schedule."""
    return {"locked": True, "mode": est.get("mode"), "target_date": est["target_date"],
            "prev_close": est.get("prev_close"), "prev_close_date": est.get("prev_close_date"), "available_at": f"{est['target_date']}T09:00:00+07:00",
            "required_plan": "individual"}


def redact_history(h: dict) -> dict:
    """Free users: hide logged estimates whose session has not opened yet."""
    h = dict(h)
    out = []
    for r in h.get("live_log", []):
        if r.get("target_date") and not session_opened(r["target_date"]):
            r = {k: r.get(k) for k in ("target_date", "model", "prev_close")} | {"locked": True}
        out.append(r)
    h["live_log"] = out
    return h
