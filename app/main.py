"""
FastAPI backend for the IHSG Opening Estimator.

    uvicorn app.main:app --reload --port 8000
    open http://localhost:8000/docs   (interactive API documentation)
"""
from __future__ import annotations

import logging
import os
import traceback
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import billing, news
from .service import ArtifactsMissing, Store

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ihsg")

STATE: dict = {}


def _sync_in_background():
    """On every start (also when Render wakes the server up) bring the forecast log up to date,
    in a background thread so the website does not wait for the price download."""
    import threading

    def job():
        STATE["store"].warm_up()   # memory caches first: pages answer at once even while prices download
        try:
            # IHSG_BACKFILL_DAYS: how far back missing sessions are filled in (default 30 days;
            # set e.g. 300 once to fill the whole period after the training data, then remove it)
            days = int(os.environ.get("IHSG_BACKFILL_DAYS", "30"))
            if os.environ.get("IHSG_SYNC_ON_START", "1") != "0":
                log.info("history sync: %s", STATE["store"].sync_history(days))
        except Exception:  # noqa: BLE001 - no internet / Yahoo down: try again next time
            log.warning("history sync failed\n%s", traceback.format_exc())
        try:   # the live estimate is ready before the first visitor asks for it
            STATE["store"].live()
            STATE["store"].warm_up()
        except Exception:  # noqa: BLE001
            log.warning("live warm-up failed\n%s", traceback.format_exc())
    if "store" in STATE:
        threading.Thread(target=job, daemon=True).start()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        STATE["store"] = Store()
    except ArtifactsMissing as e:
        STATE["error"] = str(e)
    _sync_in_background()
    yield


app = FastAPI(
    title="IHSG Opening Estimator API",
    description="Estimates the IHSG opening value from pre-market signals of Asian indices, "
                "U.S.-listed Indonesia ETFs and (optionally) U.S. market, currency, commodity and other "
                "Asian-market variables (Random Forest & XGBoost ensemble).",
    version="1.2.0",
    lifespan=lifespan,
)


# Unexpected errors -> JSON 500 *inside* the CORS layer. Without this, a crash returns a bare 500
# without CORS headers and the browser only reports "cannot reach the backend", hiding the real error.
# (Registered before CORSMiddleware, so CORS wraps it and still adds its headers.)
@app.middleware("http")
async def catch_errors(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as e:  # noqa: BLE001
        log.error("Unhandled error on %s\n%s", request.url.path, traceback.format_exc())
        # where it happened: the last frame inside our own code (app/...), plus the very last frame
        frames = traceback.extract_tb(e.__traceback__)
        ours = [f for f in frames if "/app/" in f.filename.replace("\\", "/")]
        where = " <- ".join(f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno} {f.name}" for f in [*ours[-1:], *frames[-1:]])
        return JSONResponse(status_code=500,
                            content={"detail": f"Server error on {request.url.path}: {type(e).__name__}: {e} [{where}]"})


# CORS: which websites may call this API from the browser.
#   IHSG_CORS_ORIGINS      comma-separated origins, default "*" = any website (public read-only API, no cookies)
#   IHSG_CORS_ORIGIN_REGEX optional pattern, e.g. "https://.*\.vercel\.app" for all Vercel preview URLs
_origins = [o.strip().rstrip("/") for o in os.environ.get("IHSG_CORS_ORIGINS", "*").split(",") if o.strip()]
# gzip: the JSON answers (estimate timeline, performance series, history) shrink 5-10x on the way to the browser
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_origin_regex=os.environ.get("IHSG_CORS_ORIGIN_REGEX") or None,
    allow_methods=["*"],
    allow_headers=["*"],
)


def store() -> Store:
    if "store" not in STATE:
        raise HTTPException(503, STATE.get("error", "Model artefacts are not loaded."))
    return STATE["store"]


def run(fn, *a, **k):
    try:
        return fn(*a, **k)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except KeyError as e:
        raise HTTPException(404, f"No IHSG session found for {e}") from e


# ---------------------------------------------------------------------------
# who is asking: logged-in user (Authorization: Bearer <token>) and the plan in force
# ---------------------------------------------------------------------------
def _token(request: Request) -> str | None:
    h = request.headers.get("authorization", "")
    return h[7:].strip() if h.lower().startswith("bearer ") else None


def current_user(request: Request) -> dict | None:
    return billing.user_from_token(_token(request))


def require_user(request: Request) -> dict:
    u = current_user(request)
    if not u:
        raise HTTPException(401, "Please log in.")
    return u


def is_paid(request: Request) -> bool:
    """Paid plan, or the scheduled job (X-Sync-Token) that logs the daily estimate."""
    token = os.environ.get("IHSG_SYNC_TOKEN")
    if token and request.headers.get("x-sync-token") == token:
        return True
    return billing.entitlement(current_user(request))["paid"]


def bill(fn, *a, **k):
    try:
        return fn(*a, **k)
    except billing.AuthError as e:
        raise HTTPException(401, str(e)) from e
    except billing.BillingError as e:
        raise HTTPException(400, str(e)) from e


def gate(request: Request, est: dict) -> dict:
    """Free plan: estimates of a session that has not opened yet (before 09:00 WIB) are locked."""
    if is_paid(request) or billing.session_opened(est["target_date"]):
        return est
    return billing.locked_estimate(est)


class SimulateRequest(BaseModel):
    date: str | None = Field(None, description="IHSG session (YYYY-MM-DD); default = latest in data")
    model: str | None = None
    overrides: dict[str, float] = Field(
        default_factory=dict,
        description="Pre-market signals as fractions, e.g. {'eido_ret': 0.012, 'nikkei_gap': -0.004}")


@app.get("/", include_in_schema=False)
def root():
    return {"app": "IHSG Opening Estimator API", "docs": "/docs", "health": "/api/health"}


@app.get("/api/health")
def health():
    return {"status": "ok" if "store" in STATE else "no_artifacts", "detail": STATE.get("error")}


@app.get("/api/meta")
def meta():
    return store().info()


@app.get("/api/sessions")
def sessions(limit: int = Query(60, ge=1, le=500)):
    return {"sessions": store().sessions(limit)}


@app.get("/api/estimate")
def estimate(request: Request, date: str | None = None, model: str | None = None):
    """Replay: estimate for a past (or next) IHSG session using only data known before 09:00 WIB.
    Sessions that have not opened yet need a paid plan (free users get {"locked": true})."""
    return gate(request, run(store().estimate, date, model))


@app.post("/api/estimate/live")
def estimate_live(request: Request, model: str | None = None, force: bool = False):
    """Fetch the latest prices with yfinance and estimate the next IHSG session (cached 10 minutes).
    The estimate is always computed and logged; free users receive {"locked": true} until 09:00 WIB."""
    try:
        return gate(request, store().live(model, force))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:  # noqa: BLE001 - network / data provider problems
        raise HTTPException(502, f"Live data could not be fetched: {e}") from e


@app.post("/api/simulate")
def simulate(req: SimulateRequest, request: Request):
    """Scenario simulator (paid plans)."""
    if not is_paid(request):
        raise HTTPException(402, "The scenario simulator is part of the Individual and Corporate plans.")
    return run(store().simulate, req.date, req.model, req.overrides)


@app.get("/api/performance")
def performance(config: Literal["A", "B", "C"] = "A"):
    return store().performance(config)


@app.get("/api/accuracy")
def accuracy():
    """Accuracy in plain language: direction, inside-range, error in points, strong signals,
    ablation (extra variables), classification comparison, theoretical back-test."""
    return store().accuracy()


@app.get("/api/news")
def news_feed(limit: int = Query(30, ge=1, le=100), since: str | None = None, until: str | None = None,
              topic: str | None = None, force: bool = False):
    """Indonesian market headlines from public RSS feeds, tagged by topic and headline tone (cached 15 min).
    since/until (ISO time) select the news between the previous close and the opening of a session."""
    return news.get(limit=limit, since=since, until=until, topic=topic, force=force)


@app.get("/api/business")
def business():
    """Business model: pricing tiers and 3-year projection (planning assumptions)."""
    return store().business()


@app.get("/api/data-quality")
def data_quality():
    return store().data_quality()


@app.get("/api/history")
def history(request: Request):
    h = store().history()
    return h if is_paid(request) else billing.redact_history(h)


@app.post("/api/history/sync")
def history_sync(request: Request, max_days: int = Query(30, ge=1, le=400)):
    """Fill in real opening prices and backfill missed sessions (called by the scheduled job).
    If IHSG_SYNC_TOKEN is set, the request must carry the header  X-Sync-Token: <token>."""
    token = os.environ.get("IHSG_SYNC_TOKEN")
    if token and request.headers.get("x-sync-token") != token:
        raise HTTPException(401, "Invalid or missing X-Sync-Token header.")
    try:
        return store().sync_history(max_days)
    except Exception as e:  # noqa: BLE001 - network / data provider problems
        raise HTTPException(502, f"History sync failed: {e}") from e


@app.post("/api/reload")
def reload():
    """Reload artefacts after copying a newly trained model from Colab."""
    try:
        STATE["store"] = Store()
        STATE.pop("error", None)
    except ArtifactsMissing as e:
        raise HTTPException(503, str(e)) from e
    return {"status": "reloaded", "champion": STATE["store"].champion}


# ---------------------------------------------------------------------------
# accounts and subscriptions (see billing.py)
# ---------------------------------------------------------------------------
class RegisterRequest(BaseModel):
    email: str
    password: str
    name: str


class LoginRequest(BaseModel):
    email: str
    password: str


class CheckoutRequest(BaseModel):
    plan: Literal["individual", "corporate"]
    seats: int = 0
    org_name: str = ""


class PayRequest(BaseModel):
    method: Literal["card", "fpx", "ewallet"]


class CancelRequest(BaseModel):
    resume: bool = False


class MemberRequest(BaseModel):
    email: str


def _meta() -> dict:
    return STATE["store"].meta if "store" in STATE else {}


@app.post("/api/auth/register")
def auth_register(req: RegisterRequest):
    return bill(billing.register, req.email, req.password, req.name)


@app.post("/api/auth/login")
def auth_login(req: LoginRequest):
    return bill(billing.login, req.email, req.password)


@app.get("/api/auth/me")
def auth_me(request: Request):
    """Profile, plan in force, own subscription, company (for owners) and payment history."""
    return billing.account(require_user(request))


@app.get("/api/billing/plans")
def billing_plans():
    return billing.plan_catalogue(_meta())


@app.get("/api/billing/quote")
def billing_quote(request: Request, plan: str, seats: int = 0):
    """Price of a plan for this user right now: new / renew / upgrade (with credit), or 400 for a downgrade."""
    return bill(billing.quote, require_user(request), plan, seats, _meta())


@app.post("/api/billing/checkout")
def billing_checkout(req: CheckoutRequest, request: Request):
    return bill(billing.create_checkout, require_user(request), req.plan, req.seats, req.org_name, _meta())


@app.get("/api/billing/checkout/{payment_id}")
def billing_checkout_get(payment_id: str, request: Request):
    return bill(billing.get_payment, require_user(request), payment_id)


@app.post("/api/billing/checkout/{payment_id}/pay")
def billing_pay(payment_id: str, req: PayRequest, request: Request):
    """Demo payment (IHSG_PAYMENT_MODE=demo): no money moves; activates the subscription for 30 days."""
    return bill(billing.confirm_payment, require_user(request), payment_id, req.method, _meta())


@app.post("/api/billing/cancel")
def billing_cancel(req: CancelRequest, request: Request):
    return bill(billing.cancel, require_user(request), req.resume)


@app.post("/api/billing/members")
def billing_add_member(req: MemberRequest, request: Request):
    return bill(billing.add_member, require_user(request), req.email)


@app.delete("/api/billing/members/{email}")
def billing_remove_member(email: str, request: Request):
    return bill(billing.remove_member, require_user(request), email)
