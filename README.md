# ihsg-backend

FastAPI backend for the IHSG Opening Estimator. It serves the models trained in the Colab notebook
and reuses `app/ihsg_core.py`, the same module the notebook trains with, so features are computed by
identical code in training and on the website.

```
uvicorn app.main:app --reload --port 8000
open http://localhost:8000/docs
```

## Updating to a newly trained model (notebook v6 and later)

1. Run the whole notebook in Colab (Runtime -> Run all).
2. Copy the **entire** Drive folder `ihsg_opening_estimator` into `artifacts/`:
   `metadata.json`, `models/`, `reports/`, `data/`.
   - `data/` now also holds the extra variables (SP500.csv, USDIDR.csv, ASX200.csv, ...) when the
     notebook's ablation study (Section 2c) chose them. The backend refuses to start with a clear
     message if the model needs a CSV that is missing.
3. Copy the notebook's `ihsg_core.py` over `app/ihsg_core.py` (the notebook writes it with `%%writefile`).
4. Restart the server, or call `POST /api/reload`.

`metadata.json` -> `"features"` tells the backend which variables the model uses; older metadata
files without that key fall back to the 11 proposal variables, so old artefacts keep working.

## Endpoints

| Endpoint | What |
|---|---|
| `GET /api/meta` | model, feature list (incl. extra variables), training period |
| `GET /api/estimate?date=` | replay estimate for one session |
| `POST /api/estimate/live` | latest yfinance data -> next session |
| `POST /api/simulate` | scenario simulator |
| `GET /api/accuracy` | **new:** plain-language accuracy, strong signals, ablation, classification, back-test |
| `GET /api/business` | **new:** pricing tiers and 3-year projection |
| `GET /api/performance` | scientific metrics, Diebold-Mariano, SHAP |
| `GET /api/data-quality` | cleaning, leakage tests, **system tests**, extra-data status |
| `GET /api/history`, `POST /api/history/sync` | forecast log |
| `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me` | **new:** accounts (token in `Authorization: Bearer …`) |
| `GET /api/news?since=&until=&topic=&limit=` | **new:** Indonesian market headlines (Google News, CNBC Indonesia, ANTARA RSS), tagged by topic and headline tone, cached 15 min |
| `GET /api/billing/plans` | **new:** Free / Individual / Corporate prices (from `metadata.json -> business`) |
| `POST /api/billing/checkout`, `GET /api/billing/checkout/{id}`, `POST /api/billing/checkout/{id}/pay` | **new:** order -> payment |
| `POST /api/billing/cancel` | **new:** stop (or resume, `{"resume": true}`) renewal at period end |
| `POST /api/billing/members`, `DELETE /api/billing/members/{email}` | **new:** corporate owner adds/removes users (seat limit) |

## Subscriptions (from the supervision: subscription web service, individual & corporate)

| Plan | Price | What it unlocks |
|---|---|---|
| Free | RM 0 | the estimate **after** the session opens (09:00 WIB), accuracy, performance, history, data quality |
| Individual | RM 50 / month | the estimate **before** the open (computed 08:35 WIB), 95% range, SHAP drivers, simulator |
| Corporate | RM 1,000 + RM 10 per user / month (min. 5 users) | everything in Individual for a whole team; the owner adds remisiers/analysts by email |

How the gate works:
- `/api/estimate` and `/api/estimate/live` return `{"locked": true, "target_date", "prev_close", "available_at"}` to free users for a session that has not opened yet. The live estimate is still computed and logged, and the reply is HTTP 200, so the GitHub Actions pre-market job keeps working without a token.
- `/api/simulate` answers HTTP 402 for free users.
- `/api/history` hides not-yet-opened rows from free users.
- `X-Sync-Token` (= `IHSG_SYNC_TOKEN`) counts as paid, for scripts.
- A period is 30 days. Paying again while active adds 30 days. Members of a company get access as long as the company's subscription is active.

Payments: `IHSG_PAYMENT_MODE=demo` (default) simulates the checkout for the prototype: no money moves and no card numbers are collected; each payment gets a `DEMO-YYYYMMDD-XXXXXX` reference. For real payments, replace `billing.confirm_payment` with a call to a Malaysian gateway (Stripe, Billplz, ToyyibPay or iPay88) and mark the payment paid from the gateway's webhook.

Accounts are stored in the same database as the forecast log (tables `users`, `organizations`, `org_members`, `subscriptions`, `payments`). On Render's free plan the disk is wiped on every redeploy, so set `IHSG_DATABASE_URL` to a PostgreSQL database (e.g. Neon or Supabase free tier) or accounts disappear.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `IHSG_ARTIFACTS_DIR` | `artifacts/` | folder with metadata.json, models/, reports/, data/ |
| `IHSG_DATABASE_URL` | – | PostgreSQL URL for a permanent forecast log (otherwise SQLite) |
| `IHSG_MODELS` | `champion` | `all` also loads the single RF / XGBoost models |
| `IHSG_CORS_ORIGINS` | `*` | allowed website origins |
| `IHSG_SYNC_TOKEN` | – | token required by `POST /api/history/sync` |
| `IHSG_BACKFILL_DAYS` | `30` | how far back missed sessions are filled on start |
| `IHSG_AUTH_SECRET` | `dev-secret-change-me` | **set a long random string in production**: signs login tokens |
| `IHSG_TOKEN_DAYS` | `30` | how long a login stays valid |
| `IHSG_PAYMENT_MODE` | `demo` | simulated checkout (see Subscriptions) |
| `IHSG_NEWS_FEEDS` | Google News (IHSG, bursa), CNBC Indonesia Market, ANTARA Bursa | news RSS feeds, `Name|https://url;Name|https://url` |
| `IHSG_NEWS_CACHE_SECONDS` | `900` | how long the news list is cached |
| `PYTHON_VERSION` (Render) | `3.12.8` | must match the pinned library versions |

Library versions in `requirements.txt` must match `metadata.json -> versions` (the Colab runtime),
otherwise the joblib models may not load.

## Speed

- On start (also when Render wakes the server) a background thread fills the memory caches (metadata, accuracy,
  performance, data quality, business, latest replay), syncs the history and computes the live estimate, so the
  first visitors do not wait for it.
- Report CSVs are read once; answers built only from the artefacts are kept in memory until `POST /api/reload`.
- `POST /api/estimate/live` is stale-while-revalidate: a cached estimate older than `IHSG_LIVE_CACHE_SECONDS`
  (600) for the same session is returned at once with `"refreshing": true` while new prices download in the
  background; `force=true` (the 08:40 WIB job) still waits for fresh prices.
- Responses are gzip-compressed (performance 143 KB -> 38 KB).
- The free Render instance sleeps after 15 idle minutes; `.github/workflows/keepalive.yml` in the frontend
  repository pings `/api/health` every 10 minutes between 06:00 and 24:00 WIB.

