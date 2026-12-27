# BTC2G

BTC2G is a free, multilingual research dashboard for comparing Bitcoin with gold using published daily reference data.

- Live site: [btc2g.com](https://btc2g.com/?utm_source=directory)
- BTC/gold ratio: [what it measures and how to read it](https://btc2g.com/bitcoin-gold-ratio.html?utm_source=directory)
- Purchasing-power comparison: [open the chart](https://btc2g.com/?utm_source=directory&chart=purchasingPower#forecast)
- What-if simulator: [scenario.html](https://btc2g.com/scenario.html?utm_source=directory)
- Methodology and limitations: [about.html](https://btc2g.com/about.html?utm_source=directory)
- Help with BTC2G: [support and contact information](https://btc2g.com/support.html?utm_source=directory)

You can explore the public charts, calculator, and simulator without signing in. [Create a free email-verified account](https://btc2g-accounts.btc2g.workers.dev/) to submit ideas privately and follow their review status.

Newsletter signup uses a separate email confirmation. The Premium early-access form records your interest in Premium.

The public interface supports 19 languages, including RTL layouts. It provides the historical BTC/gold ratio, a purchasing-power index, a reference calculator, arithmetic scenarios, and disclosed market dates. Purchasing-power lines are indexed to 100 on the first published date and compare changes in USD value; they are not adjusted for consumer-price inflation.

BTC2G is educational software, not financial advice, a trading venue, or a promise of returns. Market data can be delayed or corrected. External providers have their own terms and availability; BTC2G does not custody assets or process payments.

## Development

```powershell
npm install
$testFiles = (Get-ChildItem tests -Filter '*.test.cjs').FullName
node --test $testFiles
npm run test:languages
```

The static site runs on GitHub Pages. The account service runs on Cloudflare Workers with D1, and the newsletter service runs on Vercel with PostgreSQL. Keep production credentials out of local development and frontend files.

## Historical implementation notes

The sections below document earlier integration and deployment work. They are retained for engineering context and must not be read as confirmation that an experimental payment, email, or Premium flow is active in production.

## Topper serverless token endpoint

Topper bootstrap tokens must be signed on a backend because `TOPPER_PRIVATE_JWK` is a private signing key. Never put `TOPPER_PRIVATE_JWK`, private keys, or server secrets in `index.html`, `buy.html`, or any other frontend file.

The endpoint is:

```text
POST /api/topper/token
```

It returns:

```json
{
  "bt": "...jwt...",
  "appUrl": "https://app.topperpay.com/"
}
```

## Deploy to Vercel Hobby

1. Import this GitHub repository into Vercel.
2. Keep the default framework settings. Vercel will detect the `api/topper/token.ts` Serverless Function.
3. Add these environment variables in Vercel Project Settings > Environment Variables:

```env
TOPPER_ENV=sandbox
TOPPER_WIDGET_ID=<your Topper widget id>
TOPPER_KEY_ID=<your Topper key id>
TOPPER_PRIVATE_JWK=<your private EC P-256 JWK JSON>
```

4. Deploy the project.
5. Copy the Vercel deployment URL and replace `YOUR-VERCEL-PROJECT` in `buy.html`:

```js
const TOPPER_API_URL = "https://YOUR-VERCEL-PROJECT.vercel.app/api/topper/token";
```

6. Keep the frontend on GitHub Pages. The API endpoint runs on Vercel and is called from the static site.

## Sandbox and production

Use sandbox while testing:

```env
TOPPER_ENV=sandbox
```

Switch to production only when Topper production credentials are ready:

```env
TOPPER_ENV=production
```

`TOPPER_ENV=sandbox` returns `https://app.sandbox.topperpay.com/`.
`TOPPER_ENV=production` returns `https://app.topperpay.com/`.

## Wallet/address logic

The current wallet address comes from user input in `buy.html`:

```js
const address = document.getElementById('topper-address').value.trim();
```

To use a fixed configured wallet instead, replace that line with your own safe frontend logic. Do not put private keys or server secrets there.

## Local commands

Run dependencies install from the site repository:

```powershell
cd C:\Users\vitly\PycharmProjects\BTC2G\btc2g.github.io
npm install
```

Run the public-site regression files with `node --test` as shown above; server-rendered language checks are available through `npm run test:languages`. The complete account-service suite additionally requires a Node release that provides `node:sqlite`.

Run the offline regression checks from the repository root after installing the Python requirements:

```powershell
python -B -m unittest discover -s tests -v
node tests/ratio.test.cjs
node tests/freshness.test.cjs
node tests/refresh.test.cjs
```

The existing signal JSON is kept during frontend updates. The `ratio` field appears after the next successful chart workflow run; until then the UI displays a localized unavailable message.

The dashboard marks market data as delayed after more than three calendar days in UTC. Missing, impossible, or future market dates display a freshness warning. Invalid signal/confidence/ratio values display unavailable data. Chart generation time remains separate from the market date.

The purchase page provides working external links to the official MoonPay Bitcoin page and Topper website. They open in a new tab without a payment SDK or API keys. BTC2G does not process payments. The historical embedded-checkout setup below is inactive and would require a separate reviewed integration.

## Professional UI and sharing

The homepage was simplified into a dashboard-style layout:

- Compact BTC model signal summary with confidence, localized update date, and a not-financial-advice note.
- Large BTC vs Gold forecast chart with short explanatory text.
- Key insights cards for BTC vs Gold ratio, model direction, and last forecast update.
- MoonPay and Topper remain available in a secondary Buy Bitcoin section.
- The subscription form remains compact and keeps the existing Formspree endpoint logic.
- The Premium section links to a calmer `premium.html` product information page.

Sharing is available on `index.html` and `premium.html` through the native Web Share API when the browser supports `navigator.share`, plus a copy link fallback. Mobile users can choose WhatsApp, Telegram, Email, or another installed app from the native share sheet.

Open Graph and Twitter meta tags are present on `index.html` and `premium.html` for improved social previews. They use:

```text
https://btc2g.com/assets/btc_gold_forecast.png
```

as the preview image.

## Monetization flow

The homepage keeps the BTC vs Gold forecast chart central, then shows provider links in a secondary Buy Bitcoin section:

- MoonPay: `index.html` links to `buy.html#moonpay`, where the existing MoonPay widget button remains visible.
- Topper: `index.html` links to `buy.html#topper`, where the Topper address and amount form calls the serverless token endpoint.

Topper API URL configuration lives in `buy.html`:

```js
const TOPPER_API_URL = "https://YOUR-VERCEL-PROJECT.vercel.app/api/topper/token";
```

Future affiliate or revenue share tracking can be added to these button links or provider parameters, but private keys and signing secrets must stay out of frontend files. `TOPPER_PRIVATE_JWK` belongs only in Vercel environment variables.

The homepage disclaimer is intentionally conservative:

```text
This forecast is for informational purposes only and is not financial advice.
```

## Email Subscription Setup

The homepage email capture form uses Formspree because it does not require a custom backend or frontend secrets.

The placeholder endpoint lives in `index.html`:

```js
const SUBSCRIPTION_ENDPOINT = 'https://formspree.io/f/YOUR_ID';
```

Setup steps:

1. Create a free Formspree form at `https://formspree.io/`.
2. Copy the form endpoint URL.
3. Replace `https://formspree.io/f/YOUR_ID` in `index.html` with your real endpoint.
4. Open the homepage locally or on GitHub Pages.
5. Submit a test email and confirm it appears in Formspree.

Local test command:

```powershell
cd C:\Users\vitly\PycharmProjects\BTC2G\btc2g.github.io
python -m http.server 8765
```

Then open:

```text
http://127.0.0.1:8765/index.html
```

Do not commit private API keys. Formspree form URLs are meant for frontend use, but do not add any private provider secret to `index.html`.

## Analytics setup

BTC2G uses a basic Google Analytics 4 placeholder so page views and key monetization events can be measured without custom tracking infrastructure.

Create a GA4 property in Google Analytics, then replace this placeholder in each HTML page:

```text
G-XXXXXXXXXX
```

Use your real GA4 Measurement ID, for example:

```text
G-ABC1234567
```

Tracked events:

- `buy_moonpay_click`: user clicks a MoonPay buy button.
- `buy_topper_click`: user clicks a Topper buy button.
- `email_subscribe`: Formspree subscription succeeds.
- `premium_click`: user clicks the Premium unlock button.

Event calls use a safe helper:

```js
if (typeof window.gtag === 'function') {
  window.gtag('event', eventName);
}
```

If analytics is blocked or the Measurement ID is not replaced yet, site functionality still works.

## Localized dates

Dates are stored internally as ISO `YYYY-MM-DD` and localized only in the UI. The homepage uses `Intl.DateTimeFormat` to render the forecast/model date according to the selected site language.

## BTC Signal System

The homepage displays a simple model-based BTC signal loaded from:

```text
assets/btc_signal.json
```

Supported values:

- `BUY`: the model sees BTC as relatively undervalued versus gold.
- `HOLD`: the model sees BTC as near neutral versus gold.
- `SELL`: the model sees BTC as relatively overvalued versus gold.

The signal is based on the BTC/Gold ratio model and is not financial advice. It reflects relative valuation, not guaranteed profit or short-term price predictions.

The MVP signal logic is implemented in:

```text
scripts/update_btc_gold_chart.py
```

Look for:

```python
def build_signal(df: pd.DataFrame) -> dict:
```

Current MVP rule:

- Compute the latest BTC/Gold ratio.
- Publish the ratio in `assets/btc_signal.json` as `ratio` (BTC-USD divided by GC=F USD per troy ounce).
- Set `last_updated` to the latest date shared by both price series, rather than the generation date.
- Reject non-positive or non-finite prices and ratios before writing chart or signal files.
- Compare it with the last 365 days of the BTC/Gold ratio.
- Below the rolling range threshold becomes `BUY`.
- Near the rolling average becomes `HOLD`.
- Above the rolling range threshold becomes `SELL`.

The daily GitHub Actions workflow runs the chart script and commits:

```text
assets/btc_gold_forecast.png
assets/btc_gold_forecast_meta.json
assets/btc_signal.json
```

Future accuracy improvements can replace `build_signal(...)` with a more robust model while keeping the JSON shape stable for the frontend.

## Premium Signals (MVP)

The homepage includes a Premium BTC Signals layer backed by Stripe Checkout for the subscription payment MVP. It does not add custom card forms, card storage, or a user database yet.

Current MVP behavior:

- Free users still see the current model signal, confidence, and basic explanation.
- Premium-only areas are marked with a lock and careful wording.
- `const isPremiumUser = false;` in `index.html` is the temporary frontend gating flag.
- The "Unlock Premium" button opens a lightweight modal.
- The modal asks for email and redirects to Stripe Checkout.

Frontend Stripe endpoint placeholder:

```js
const STRIPE_CHECKOUT_URL = "https://YOUR-VERCEL-PROJECT.vercel.app/api/stripe/create-checkout-session";
```

Keep payment secrets, webhook signing secrets, and user entitlement checks on a backend. Do not put private keys or payment secrets in frontend files.

No card data is handled by BTC2G. Stripe Checkout collects payment details on Stripe-hosted pages.

## Premium Page

`premium.html` is a product presentation page for BTC2G Premium Signals. It shows the planned `$4.99/month` price, included Premium features, and cautious product positioning.

Payments are not connected from `premium.html` yet. The "Get early access" CTA links to the existing homepage subscription form:

```text
index.html#subscribe-form
```

This reuses the existing Formspree subscription flow instead of adding a second email form. Future payment options may include PayPal, Paddle, or Lemon Squeezy after pricing, access rules, and subscription management are finalized.

## Stripe Premium Subscription Setup

1. Create or open your Stripe account.
2. Use Stripe test mode first.
3. Create a product named `BTC2G Premium Signals`.
4. Create a recurring monthly price, for example `$4.99/month` or `$9.99/month`.
5. Copy the Stripe Price ID, such as `price_...`.
6. Add these Vercel environment variables:

```env
STRIPE_SECRET_KEY=<your Stripe secret key>
STRIPE_PRICE_ID=<your recurring Stripe price id>
STRIPE_WEBHOOK_SECRET=<your Stripe webhook signing secret>
SITE_URL=https://btc2g.com
```

7. Replace the frontend placeholder in `index.html`:

```js
const STRIPE_CHECKOUT_URL = "https://YOUR-VERCEL-PROJECT.vercel.app/api/stripe/create-checkout-session";
```

8. Deploy to Vercel.
9. Add this webhook endpoint in Stripe:

```text
https://YOUR-VERCEL-PROJECT.vercel.app/api/stripe/webhook
```

10. Subscribe the webhook to these events:

- `checkout.session.completed`
- `customer.subscription.created`
- `customer.subscription.updated`
- `customer.subscription.deleted`
- `invoice.payment_succeeded`
- `invoice.payment_failed`

Do not commit Stripe secret keys. Use only Vercel environment variables for `STRIPE_SECRET_KEY`, `STRIPE_PRICE_ID`, `STRIPE_WEBHOOK_SECRET`, and `SITE_URL`.

### Stripe test plan

```powershell
cd C:\Users\vitly\PycharmProjects\BTC2G\btc2g.github.io
npm install
```

Then:

1. Deploy to Vercel.
2. Add Stripe test keys and `SITE_URL`.
3. Open the GitHub Pages site.
4. Click `Unlock Premium`.
5. Enter an email and continue to Stripe Checkout.
6. Use a Stripe test card.
7. Confirm redirect to `premium-success.html`.
8. Confirm webhook events appear in Vercel logs.
9. Confirm no secret values appear in browser output or logs.

TODO before production:

- Replace the temporary `isPremiumUser = false` flag with backend entitlement checks.
- Store subscription status by Stripe customer, email, or app user ID.
- Decide exact pricing, refund policy, and cancellation flow.
- Add production Stripe webhook endpoint and production Stripe keys only after test mode works.

## Daily BTC vs Gold chart update

The public chart is saved at:

```text
assets/btc_gold_forecast.png
```

`index.html` loads that stable file with a daily UTC cache-busting query string:

```js
assets/btc_gold_forecast.png?v=YYYY-MM-DD
```

The chart is generated by:

```text
scripts/update_btc_gold_chart.py
```

The script preserves the existing data source logic and uses `yfinance` with these public Yahoo Finance tickers:

- Gold futures: `GC=F`
- Bitcoin: `BTC-USD`

No paid API keys are required. If data download or chart generation fails, the script does not delete the last working chart. If a previous chart exists, it logs the error and exits without replacing it. If no chart exists yet, it fails clearly.

The generated metadata file is:

```text
assets/btc_gold_forecast_meta.json
```

### Run the chart update locally

```powershell
cd C:\Users\vitly\PycharmProjects\BTC2G\btc2g.github.io
python -m pip install -r requirements.txt
python scripts/update_btc_gold_chart.py
```

After running it, confirm `assets/btc_gold_forecast.png` exists and opens.

### Automatic GitHub Actions update

The workflow is:

```text
.github/workflows/update-chart.yml
```

It runs once per day at `03:15 UTC` and can also be started manually from GitHub Actions with `workflow_dispatch`.

The workflow installs Python and Node dependencies, runs the chart script, and commits only when `assets/btc_gold_forecast.png` or `assets/btc_gold_forecast_meta.json` changes. The commit message is:

```text
Update BTC vs Gold forecast chart
```

### Manual browser refresh

The "Update chart manually" button on the homepage reloads the image by changing the query string to:

```js
assets/btc_gold_forecast.png?v=Date.now()
```

The same button also reloads the signal JSON (including ratio) and forecast metadata with the same cache-busting version and `cache: no-store`. It disables repeated clicks while the JSON requests are pending; each request has a 15-second timeout. A failed request clears the corresponding old data and allows retry. This reads published files without generating or changing any server files.

### If the chart is broken

Check these items:

- `assets/btc_gold_forecast.png` exists in the repository and is published by GitHub Pages.
- `.github/workflows/update-chart.yml` completed successfully.
- `scripts/update_btc_gold_chart.py` can download data from Yahoo Finance through `yfinance`.
- `index.html` points to `assets/btc_gold_forecast.png`, not an old date-stamped filename.
- The browser is not blocked from loading PNG assets from the same GitHub Pages site.

## Changed files after implementation

- `api/topper/token.ts`
- `.env.example`
- `README.md`
- `package.json`
- `package-lock.json`
- `index.html`
- `buy.html`
- `.github/workflows/update-chart.yml`
- `assets/btc_gold_forecast.png`
- `assets/btc_gold_forecast_meta.json`
- `requirements.txt`
- `scripts/update_btc_gold_chart.py`

## Risks and TODOs

- Replace `YOUR-VERCEL-PROJECT` before using the live GitHub Pages site.
- Confirm Topper's expected bootstrap token payload with real sandbox credentials.
- Update the CORS allowlist in `api/topper/token.ts` if the public frontend domain changes.
- Keep `TOPPER_PRIVATE_JWK` only in Vercel environment variables and never commit it.

## Mobile home-screen shortcut

The public site provides an **Add to home screen** footer button in all 19 supported UI languages. It opens a native browser installation prompt when available, otherwise shows browser-menu instructions; iPhone/iPad instructions use Safari → Share → Add to Home Screen. Already installed standalone windows hide the button. No installation starts automatically, and no offline cache or service worker is added.

`manifest.json` identifies BTC2G at the public origin with scope `/` and start URL `/?source=shortcut`. `home-screen/` contains the shared install UI, Apple 180px icon, Android 192/512px icons and a separately padded maskable icon, all derived from BTC2G's existing logo. Public HTML uses root-relative asset paths so language pages share the same app identity. `sw.js` is a root-scoped network-only service worker: it enables application-style installation on Android versions that still require a fetch-capable worker, but deliberately stores no responses, account data or market data.

Validation: `node --test tests/site-install.test.cjs scripts/language-pages-test.mjs`. Check the actual launcher icon on a real Android/iOS device before claiming OS installation. The reusable cross-site procedure is saved in `SitePlatform/docs/home-screen-shortcuts.md` and its versioned VitdArt platform backup.
