"""Comprehensive API endpoint test suite for VN Stock Bot."""
import os
import sys
import json
import traceback
import warnings
from datetime import date, timedelta

warnings.filterwarnings("ignore")

import requests
import feedparser
from dotenv import load_dotenv

load_dotenv()

results = []


def log(api, endpoint, status, detail="", sample=None):
    icon = "PASS" if status == "PASS" else "FAIL" if status == "FAIL" else "WARN"
    results.append({
        "api": api,
        "endpoint": endpoint,
        "status": status,
        "detail": detail,
        "sample": str(sample)[:200] if sample is not None else "",
    })
    print(f"[{icon}] [{api}] {endpoint} — {detail}", flush=True)


def run(api, endpoint, fn):
    try:
        out = fn()
        # success heuristic: not None and (if dataframe-like) not empty
        detail = "ok"
        sample = None
        try:
            import pandas as pd
            if isinstance(out, pd.DataFrame):
                if out.empty:
                    log(api, endpoint, "WARN", f"empty dataframe shape={out.shape}", out.columns.tolist())
                    return
                detail = f"shape={out.shape}"
                sample = out.head(1).to_dict(orient="records")
            elif isinstance(out, (list, tuple)):
                detail = f"len={len(out)}"
                sample = out[:1]
            elif isinstance(out, dict):
                detail = f"keys={list(out.keys())[:5]}"
                sample = out
            else:
                sample = out
        except Exception:
            sample = out
        log(api, endpoint, "PASS", detail, sample)
    except Exception as e:
        msg = f"{type(e).__name__}: {str(e)[:160]}"
        log(api, endpoint, "FAIL", msg)


# ------------------------------------------------------------------
# BLOCK 1: vnstock
# ------------------------------------------------------------------
print("\n=== BLOCK 1: vnstock ===", flush=True)

try:
    from vnstock import Quote, Finance, Company, Listing, Trading, Vnstock
    VNSTOCK_OK = True
except Exception as e:
    VNSTOCK_OK = False
    log("vnstock", "import", "FAIL", f"import error: {e}")

if VNSTOCK_OK:
    # 1.1 Quote
    run("vnstock", "Quote.history(VCB, 1D)",
        lambda: Quote(symbol='VCB', source='KBS').history(start='2025-01-01', end='2025-04-27', interval='1D'))
    run("vnstock", "Quote.history(VCB, length=1M)",
        lambda: Quote(symbol='VCB', source='KBS').history(start='2025-03-27', end='2025-04-27', interval='1D'))
    run("vnstock", "Quote.history(VCB, 1W)",
        lambda: Quote(symbol='VCB', source='KBS').history(start='2025-01-01', end='2025-04-27', interval='1W'))
    run("vnstock", "Quote.intraday(VCB)",
        lambda: Quote(symbol='VCB', source='KBS').intraday(page_size=50))
    run("vnstock", "Quote.history(VNINDEX)",
        lambda: Quote(symbol='VNINDEX', source='KBS').history(start='2025-01-01', end='2025-04-27', interval='1D'))
    run("vnstock", "Quote.history(VN30F1M)",
        lambda: Quote(symbol='VN30F1M', source='KBS').history(start='2025-01-01', end='2025-04-27', interval='1D'))

    # 1.2 Finance
    run("vnstock", "Finance.income_statement(FPT, quarter)",
        lambda: Finance(symbol='FPT', source='KBS').income_statement(period='quarter'))
    run("vnstock", "Finance.income_statement(FPT, year)",
        lambda: Finance(symbol='FPT', source='KBS').income_statement(period='year'))
    run("vnstock", "Finance.balance_sheet(FPT, quarter)",
        lambda: Finance(symbol='FPT', source='KBS').balance_sheet(period='quarter'))
    run("vnstock", "Finance.balance_sheet(FPT, year)",
        lambda: Finance(symbol='FPT', source='KBS').balance_sheet(period='year'))
    run("vnstock", "Finance.cash_flow(FPT, quarter)",
        lambda: Finance(symbol='FPT', source='KBS').cash_flow(period='quarter'))
    run("vnstock", "Finance.ratio(FPT, year)",
        lambda: Finance(symbol='FPT', source='KBS').ratio(period='year'))
    run("vnstock", "Finance.ratio(FPT, quarter)",
        lambda: Finance(symbol='FPT', source='KBS').ratio(period='quarter'))

    # 1.3 Company
    run("vnstock", "Company.overview(VCB)",
        lambda: Company(symbol='VCB', source='KBS').overview())
    run("vnstock", "Company.shareholders(VCB)",
        lambda: Company(symbol='VCB', source='KBS').shareholders())
    run("vnstock", "Company.officers(VCB)",
        lambda: Company(symbol='VCB', source='KBS').officers())
    run("vnstock", "Company.news(VCB)",
        lambda: Company(symbol='VCB', source='KBS').news())
    run("vnstock", "Company.events(VCB, VCI)",
        lambda: Company(symbol='VCB', source='VCI').events())
    run("vnstock", "Company.subsidiaries(HPG)",
        lambda: Company(symbol='HPG', source='KBS').subsidiaries())
    run("vnstock", "Company.ownership(HPG)",
        lambda: Company(symbol='HPG', source='KBS').ownership())
    run("vnstock", "Company.capital_history(HPG)",
        lambda: Company(symbol='HPG', source='KBS').capital_history())

    # 1.4 Listing
    run("vnstock", "Listing.all_symbols",
        lambda: Listing(source='KBS').all_symbols())
    run("vnstock", "Listing.symbols_by_exchange(HOSE)",
        lambda: Listing(source='KBS').symbols_by_exchange('HOSE'))
    run("vnstock", "Listing.symbols_by_group(VN30)",
        lambda: Listing(source='KBS').symbols_by_group('VN30'))
    run("vnstock", "Listing.symbols_by_industries",
        lambda: Listing(source='KBS').symbols_by_industries())
    run("vnstock", "Listing.all_indices",
        lambda: Listing(source='KBS').all_indices())

    # 1.5 Trading
    run("vnstock", "Trading.price_board(5 stocks)",
        lambda: Trading(source='KBS', symbol='VCB').price_board(symbols_list=['VCB', 'TCB', 'HPG', 'FPT', 'MBB']))

    # 1.6 Gold and FX
    try:
        from vnstock.explorer.misc.gold_price import sjc_gold_price, btmc_goldprice
        run("vnstock", "sjc_gold_price", lambda: sjc_gold_price())
        run("vnstock", "btmc_goldprice", lambda: btmc_goldprice())
    except Exception as e:
        log("vnstock", "gold_price import", "FAIL", str(e)[:160])
    try:
        from vnstock.explorer.misc.exchange_rate import vcb_exchange_rate
        run("vnstock", "vcb_exchange_rate", lambda: vcb_exchange_rate(date='2025-04-27'))
    except Exception as e:
        log("vnstock", "exchange_rate import", "FAIL", str(e)[:160])

    # 1.7 Forex/crypto/world indices (MSN)
    run("vnstock", "fx(USDVND, MSN)",
        lambda: Vnstock().fx(symbol='USDVND', source='MSN').quote.history(start='2025-01-01', end='2025-04-27'))
    run("vnstock", "crypto(BTC, MSN)",
        lambda: Vnstock().crypto(symbol='BTC', source='MSN').quote.history(start='2025-01-01', end='2025-04-27'))
    run("vnstock", "world_index(INX, MSN)",
        lambda: Vnstock().world_index(symbol='INX', source='MSN').quote.history(start='2025-01-01', end='2025-04-27'))
    run("vnstock", "world_index(DJI, MSN)",
        lambda: Vnstock().world_index(symbol='DJI', source='MSN').quote.history(start='2025-01-01', end='2025-04-27'))


# ------------------------------------------------------------------
# BLOCK 2: vietfin
# ------------------------------------------------------------------
print("\n=== BLOCK 2: vietfin ===", flush=True)
try:
    from vietfin import vf
    VIETFIN_OK = True
except Exception as e:
    VIETFIN_OK = False
    log("vietfin", "import", "FAIL", f"import error: {e}")

if VIETFIN_OK:
    run("vietfin", "equity.price.historical(VCB)",
        lambda: vf.equity.price.historical(symbol='VCB', start_date='2025-01-01', end_date='2025-04-27'))
    run("vietfin", "equity.price.quote(VCB)",
        lambda: vf.equity.price.quote(symbol='VCB'))
    run("vietfin", "equity.discovery.gainers",
        lambda: vf.equity.discovery.gainers())
    run("vietfin", "equity.discovery.losers",
        lambda: vf.equity.discovery.losers())
    run("vietfin", "equity.discovery.active",
        lambda: vf.equity.discovery.active())
    run("vietfin", "equity.profile(FPT)",
        lambda: vf.equity.profile(symbol='FPT'))
    run("vietfin", "equity.fundamental.income(FPT)",
        lambda: vf.equity.fundamental.income(symbol='FPT'))
    run("vietfin", "equity.fundamental.balance(FPT)",
        lambda: vf.equity.fundamental.balance(symbol='FPT'))
    run("vietfin", "equity.fundamental.cash(FPT)",
        lambda: vf.equity.fundamental.cash(symbol='FPT'))
    run("vietfin", "equity.fundamental.ratios(FPT)",
        lambda: vf.equity.fundamental.ratios(symbol='FPT'))
    run("vietfin", "equity.fundamental.dividends(FPT)",
        lambda: vf.equity.fundamental.dividends(symbol='FPT'))
    run("vietfin", "equity.fundamental.management(FPT)",
        lambda: vf.equity.fundamental.management(symbol='FPT'))
    run("vietfin", "equity.ownership.holders(VCB)",
        lambda: vf.equity.ownership.holders(symbol='VCB'))
    run("vietfin", "equity.ownership.insider(VCB)",
        lambda: vf.equity.ownership.insider(symbol='VCB'))
    run("vietfin", "equity.ownership.foreign(VCB)",
        lambda: vf.equity.ownership.foreign(symbol='VCB'))
    run("vietfin", "equity.ownership.prop(VCB)",
        lambda: vf.equity.ownership.prop(symbol='VCB'))
    run("vietfin", "equity.search",
        lambda: vf.equity.search())
    run("vietfin", "equity.calendar.events(HPG)",
        lambda: vf.equity.calendar.events(symbol='HPG'))
    run("vietfin", "index.constituents(vn30)",
        lambda: vf.index.constituents(symbol='vn30'))
    run("vietfin", "index.price.historical(vnindex)",
        lambda: vf.index.price.historical(symbol='vnindex'))
    run("vietfin", "etf.search",
        lambda: vf.etf.search())
    run("vietfin", "funds.search",
        lambda: vf.funds.search())


# ------------------------------------------------------------------
# BLOCK 3: vnquant
# ------------------------------------------------------------------
print("\n=== BLOCK 3: vnquant ===", flush=True)
try:
    import vnquant.data as dt
    VNQUANT_OK = True
except Exception as e:
    VNQUANT_OK = False
    log("vnquant", "import", "FAIL", f"import error: {e}")

if VNQUANT_OK:
    run("vnquant", "DataLoader(VCB, CAFE)",
        lambda: dt.DataLoader(symbols='VCB', start='2025-01-01', end='2025-04-27', data_source='CAFE', minimal=True).download())
    run("vnquant", "DataLoader(VCB, VND)",
        lambda: dt.DataLoader(symbols='VCB', start='2025-01-01', end='2025-04-27', data_source='VND', minimal=True).download())
    run("vnquant", "DataLoader([VCB,FPT,HPG], CAFE)",
        lambda: dt.DataLoader(symbols=['VCB', 'FPT', 'HPG'], start='2025-01-01', end='2025-04-27', data_source='CAFE', minimal=True).download())


# ------------------------------------------------------------------
# BLOCK 4: World Bank API
# ------------------------------------------------------------------
print("\n=== BLOCK 4: World Bank ===", flush=True)
indicators = {
    'GDP growth rate':       'NY.GDP.MKTP.KD.ZG',
    'Inflation CPI':         'FP.CPI.TOTL.ZG',
    'Unemployment rate':     'SL.UEM.TOTL.ZS',
    'Lending interest rate': 'FR.INR.LEND',
    'GDP per capita':        'NY.GDP.PCAP.KD',
    'FDI net inflows':       'BX.KLT.DINV.CD.WD',
}

def wb_test(code):
    def inner():
        url = f"https://api.worldbank.org/v2/country/VN/indicator/{code}?format=json&mrv=5"
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, list) or len(data) < 2:
            raise ValueError("unexpected payload")
        non_null = [e for e in data[1] if e.get('value') is not None]
        if not non_null:
            raise ValueError("no non-null values")
        return {"latest_year": non_null[0]['date'], "latest_value": non_null[0]['value'], "n_non_null": len(non_null)}
    return inner

for name, code in indicators.items():
    run("worldbank", f"{name} ({code})", wb_test(code))


# ------------------------------------------------------------------
# BLOCK 5: RSS feeds
# ------------------------------------------------------------------
print("\n=== BLOCK 5: RSS ===", flush=True)
feeds = {
    'CafeF stocks':       'https://cafef.vn/thi-truong-chung-khoan.rss',
    'CafeF finance':      'https://cafef.vn/tai-chinh-ngan-hang.rss',
    'VnExpress business': 'https://vnexpress.net/rss/kinh-doanh.rss',
    'VnExpress finance':  'https://vnexpress.net/rss/kinh-te.rss',
}

def rss_test(url):
    def inner():
        feed = feedparser.parse(url)
        if not feed.entries:
            raise ValueError("no entries")
        e0 = feed.entries[0]
        if not getattr(e0, 'title', None) or not getattr(e0, 'link', None):
            raise ValueError("missing title/link")
        return {"n_entries": len(feed.entries), "first_title": e0.title[:120]}
    return inner

for name, url in feeds.items():
    run("rss", name, rss_test(url))


# ------------------------------------------------------------------
# BLOCK 6: Google Gemini
# ------------------------------------------------------------------
print("\n=== BLOCK 6: Gemini ===", flush=True)

def gemini_test():
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.messages import HumanMessage
    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-latest",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.2,
    )
    resp = llm.invoke([HumanMessage(content='Name one blue-chip stock on Vietnam HOSE in one word.')])
    if not resp.content or not isinstance(resp.content, str):
        raise ValueError("empty response")
    return {"reply": resp.content.strip()[:120]}

run("gemini", "ChatGoogleGenerativeAI.invoke", gemini_test)


# ------------------------------------------------------------------
# REPORT
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("FINAL REPORT")
print("=" * 70)

by_api = {}
for r in results:
    by_api.setdefault(r["api"], []).append(r)

total = len(results)
passed = sum(1 for r in results if r["status"] == "PASS")
warned = sum(1 for r in results if r["status"] == "WARN")
failed = sum(1 for r in results if r["status"] == "FAIL")

print(f"\nTotal: {total} | PASS: {passed} | WARN: {warned} | FAIL: {failed}\n")

for api, rs in by_api.items():
    p = sum(1 for r in rs if r["status"] == "PASS")
    w = sum(1 for r in rs if r["status"] == "WARN")
    f = sum(1 for r in rs if r["status"] == "FAIL")
    print(f"  {api:12s}  PASS={p:2d}  WARN={w:2d}  FAIL={f:2d}  (of {len(rs)})")

print("\n--- FAILURES ---")
for r in results:
    if r["status"] == "FAIL":
        print(f"  [{r['api']}] {r['endpoint']}")
        print(f"     {r['detail']}")

print("\n--- WARNINGS ---")
for r in results:
    if r["status"] == "WARN":
        print(f"  [{r['api']}] {r['endpoint']}: {r['detail']}")

# Save JSON
with open(os.path.join(os.path.dirname(__file__), "test_apis_results.json"), "w") as fh:
    json.dump(results, fh, indent=2, default=str)
print("\nResults saved to test_apis_results.json")
