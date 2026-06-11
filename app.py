import os
import time
import math
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup
from dateutil import parser as dateparser
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Referenced AI tools for implementations of UI, formatting, and feature components

# -------------------------
# Config & Helpers
# -------------------------
load_dotenv()
st.set_page_config(page_title="Stock Lab: API + Scraping + Simulator", layout="wide")

# Read keys from env
ALPHA_KEY = os.getenv("ALPHA_VANTAGE_KEY", "").strip()
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "").strip()
SEC_UA = os.getenv("SEC_USER_AGENT", "Your Name your.email@example.com").strip()

def _nice_error(msg):
    st.warning(msg)

# -------------------------
# Alpha Vantage - Price Data
# -------------------------
@st.cache_data(show_spinner=False)
def alpha_vantage_daily_adjusted(symbol: str) -> pd.DataFrame:
    """
    API source (Alpha Vantage). Uses TIME_SERIES_DAILY (free tier) instead of DAILY_ADJUSTED.
    Returns DataFrame with columns:
    ['open','high','low','close','adjusted_close','volume','dividend_amount','split_coefficient']
    Index is datetime (UTC, normalized to date).
    """
    if not ALPHA_KEY:
        raise RuntimeError("Missing ALPHA_VANTAGE_KEY env var. Please set it before running.")

    url = "https://www.alphavantage.co/query"
    params = {"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": "full", "apikey": ALPHA_KEY}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    js = r.json()
    
    if "Note" in js:
        raise RuntimeError(f"Alpha Vantage rate limit reached. Free tier: 25 calls/day. Try Yahoo Finance instead or wait.")
    if "Error Message" in js:
        raise RuntimeError(f"Alpha Vantage API error: {js.get('Error Message')}")
    if "Information" in js:
        raise RuntimeError(f"Alpha Vantage requires premium subscription for this endpoint. Using Yahoo Finance fallback.")
    if "Time Series (Daily)" not in js:
        raise RuntimeError(f"Alpha Vantage returned unexpected format. Check API key or try Yahoo Finance. Response keys: {list(js.keys())}")

    df = pd.DataFrame(js["Time Series (Daily)"]).T.rename(columns={
        "1. open":"open","2. high":"high","3. low":"low","4. close":"close"
    })
    if "5. volume" in df.columns:
        df = df.rename(columns={"5. volume":"volume"})
    else:
        df["volume"] = 0.0
    
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()
    df = df.astype({
        "open":float,"high":float,"low":float,"close":float,"volume":float
    })
    
    df["adjusted_close"] = df["close"]
    df["dividend_amount"] = 0.0
    df["split_coefficient"] = 1.0
    
    return df

# -------------------------
# Alpha Vantage - Fundamentals
# -------------------------
@st.cache_data(show_spinner=False)
def _alpha_get(function: str, **params) -> dict:
    if not ALPHA_KEY:
        raise RuntimeError("Missing ALPHA_VANTAGE_KEY env var")
    url = "https://www.alphavantage.co/query"
    q = {"function": function, "apikey": ALPHA_KEY, **params}
    r = requests.get(url, params=q, timeout=30)
    r.raise_for_status()
    js = r.json()
    if "Note" in js or "Error Message" in js:
        raise RuntimeError(js.get("Note") or js.get("Error Message"))
    return js

@st.cache_data(show_spinner=False)
def alpha_overview(symbol: str) -> pd.Series:
    """
    Company fundamentals snapshot from Alpha Vantage OVERVIEW.
    Popular fields: MarketCapitalization, PERatio, EPS, ProfitMargin, ReturnOnEquityTTM, etc.
    """
    js = _alpha_get("OVERVIEW", symbol=symbol)
    if not js:
        raise RuntimeError("No OVERVIEW data")
    return pd.Series(js, dtype="object")

@st.cache_data(show_spinner=False)
def alpha_financial_statements(symbol: str) -> dict:
    """
    Income statement, balance sheet, cash flow (annual).
    Returns dict of dataframes {income, balance, cashflow}
    """
    inc = _alpha_get("INCOME_STATEMENT", symbol=symbol)
    bal = _alpha_get("BALANCE_SHEET", symbol=symbol)
    cf  = _alpha_get("CASH_FLOW", symbol=symbol)

    def _df(key: str, js: dict) -> pd.DataFrame:
        rows = js.get(key) or []
        df = pd.DataFrame(rows)
        if not df.empty and "fiscalDateEnding" in df:
            df["fiscalDateEnding"] = pd.to_datetime(df["fiscalDateEnding"], errors="coerce")
            df = df.sort_values("fiscalDateEnding")
        return df

    return {
        "income": _df("annualReports", inc),
        "balance": _df("annualReports", bal),
        "cashflow": _df("annualReports", cf),
    }

# -------------------------
# Yahoo Finance Fallback
# -------------------------
@st.cache_data(show_spinner=False)
def yfinance_prices(symbol: str) -> pd.DataFrame:
    """
    Fallback/alternative data source via yfinance.
    """
    tk = yf.Ticker(symbol)
    hist = tk.history(period="max", auto_adjust=False)
    if hist.empty:
        raise RuntimeError("No data from yfinance")
    hist.index = pd.to_datetime(hist.index, utc=True)
    hist = hist.rename(columns=str.lower)
    # Build a compatible schema to Alpha Vantage
    hist["adjusted_close"] = hist["close"]
    hist["dividend_amount"] = 0.0
    hist["split_coefficient"] = 1.0
    return hist[["open","high","low","close","adjusted_close","volume","dividend_amount","split_coefficient"]]

# -------------------------
# SEC EDGAR Scraping
# -------------------------
@st.cache_data(show_spinner=False)
def scrape_sec_filings(ticker: str, count: int = 40) -> pd.DataFrame:
    """
    Scrape SEC EDGAR company filings page (HTML). This satisfies the 'scraping' requirement.
    NOTE: comply with SEC rate limits and include a descriptive User-Agent with contact info.
    """
    url = "https://www.sec.gov/cgi-bin/browse-edgar"
    params = {
        "CIK": ticker,
        "owner": "exclude",
        "count": str(count),
        "action": "getcompany"
    }
    headers = {"User-Agent": SEC_UA}
    resp = requests.get(url, params=params, headers=headers, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    table = soup.find("table", {"class": "tableFile2"})
    rows = []
    if table:
        for tr in table.find_all("tr")[1:]:
            tds = tr.find_all("td")
            if len(tds) >= 5:
                f_type = tds[0].get_text(strip=True)
                desc   = tds[2].get_text(strip=True)
                date   = tds[3].get_text(strip=True)
                links  = tds[1].find_all("a", href=True)
                doc_link = ("https://www.sec.gov" + links[0]["href"]) if links else None
                rows.append({
                    "filing_type": f_type,
                    "description": desc,
                    "filing_date": date,
                    "document_link": doc_link
                })
    df = pd.DataFrame(rows)
    if not df.empty:
        with pd.option_context("mode.chained_assignment", None):
            df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    return df

# -------------------------
# NewsAPI + FinBERT Sentiment
# -------------------------
@st.cache_resource(show_spinner=False)
def finbert_pipeline():
    """
    Lazy-load FinBERT sentiment pipeline.
    """
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
    model_name = "ProsusAI/finbert"
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
    return pipeline("sentiment-analysis", model=mdl, tokenizer=tok, truncation=True)

@st.cache_data(show_spinner=False)
def fetch_news(company_or_ticker: str, n: int = 20) -> pd.DataFrame:
    """
    Fetch recent news via NewsAPI. Search by company/ticker keyword.
    """
    if not NEWSAPI_KEY:
        raise RuntimeError("Missing NEWSAPI_KEY env var")
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": company_or_ticker,
        "sortBy": "publishedAt",
        "pageSize": n,
        "language": "en",
        "apiKey": NEWSAPI_KEY
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    js = r.json()
    arts = js.get("articles", [])
    rows = []
    for a in arts:
        rows.append({
            "source": (a.get("source") or {}).get("name"),
            "title": a.get("title"),
            "description": a.get("description"),
            "url": a.get("url"),
            "published_at": pd.to_datetime(a.get("publishedAt"), errors="coerce"),
        })
    return pd.DataFrame(rows)

@st.cache_data(show_spinner=False)
def analyze_sentiment_finbert(texts: list) -> pd.DataFrame:
    """
    Use FinBERT to return full class probabilities and a polarity score.
    Returns columns:
        p_positive, p_neutral, p_negative, label, confidence, signed_score
    where:
        - label/confidence = argmax class and its probability
        - signed_score = p_positive - p_negative  (≈ [-1, +1])
    """
    if not texts:
        return pd.DataFrame()
    pipe = finbert_pipeline()

    raw = pipe(texts, return_all_scores=True, truncation=True)

    rows = []
    for item in raw:
        probs = {d["label"].lower(): float(d["score"]) for d in item}
        p_pos = probs.get("positive", 0.0)
        p_neu = probs.get("neutral", 0.0)
        p_neg = probs.get("negative", 0.0)

        if p_pos >= p_neu and p_pos >= p_neg:
            top_label, top_score = "positive", p_pos
        elif p_neg >= p_pos and p_neg >= p_neu:
            top_label, top_score = "negative", p_neg
        else:
            top_label, top_score = "neutral", p_neu

        rows.append({
            "p_positive": p_pos,
            "p_neutral": p_neu,
            "p_negative": p_neg,
            "label": top_label,
            "confidence": top_score,
            "signed_score": p_pos - p_neg,
        })

    return pd.DataFrame(rows)

# -------------------------
# Technical Indicators
# -------------------------
def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()

def ema(series: pd.Series, window: int) -> pd.Series:
    return series.ewm(span=window, adjust=False).mean()

def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    rs = up.rolling(window).mean() / down.rolling(window).mean()
    return 100 - (100 / (1 + rs))

def macd(series: pd.Series, fast=12, slow=26, signal=9):
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

# -------------------------
# Monte Carlo Simulator
# -------------------------
def monte_carlo_paths(prices: pd.Series, days: int = 252, n_paths: int = 2000, seed: int = None) -> pd.DataFrame:
    """
    Geometric Brownian Motion Monte Carlo simulation. Returns dataframe of sim price paths, drift, volatility, and starting price.
    """
    # Reference the monte carlo implementation from Wikipedia and Investopedia
    # https://en.wikipedia.org/wiki/Monte_Carlo_method (Look at Overview/Simple Monte Carlo sections)
    # https://www.investopedia.com/terms/m/montecarlosimulation.asp

    prices = prices.dropna()
    if prices.empty or len(prices) < 2:
        raise RuntimeError("Not enough price data")
    
    log_returns = np.log(prices/prices.shift(1)).dropna()
    daily_mu = log_returns.mean()
    daily_sigma = log_returns.std()
    annual_mu = daily_mu * 252
    annual_sigma = daily_sigma * np.sqrt(252)
    starting_price = prices.iloc[-1]

    if seed is not None:
        np.random.seed(seed)
    
    # dt is 1 trading day
    dt = 1/252
    random_shocks = np.random.normal(0, 1, (days, n_paths))
    price_paths = np.zeros((days + 1, n_paths))
    price_paths[0, :] = starting_price

    # Simulate paths, this part is a bit mathy, for more details need to reference links above
    # Essentially use GBM formula, fist getting drift and diffusion, then doing the discrete form of GBM
    # S(t + dt) = S(t) * e^(drift + diffusion)
    # In this scenario diffusion = annual_sigma * sqrt(dt) * Z, where Z is the random shock of the normal dist
    # drift = (annual_mu - 0.5 * annual_sigma^2) * dt
    # Brownian motion takes the deterministic trend (drift) and adds the stochastic random noise (diffusion)
    for t in range(1, days + 1):
        drift = (annual_mu - 0.5 * annual_sigma**2) * dt
        diffusion = annual_sigma * np.sqrt(dt) * random_shocks[t - 1, :]
        price_paths[t, :] = price_paths[t - 1, :] * np.exp(drift + diffusion)

    idx = pd.date_range(prices.index[-1], periods = days + 1, freq='B')
    sim_df = pd.DataFrame(price_paths, index=idx)

    return sim_df, annual_mu, annual_sigma, starting_price

def calculate_monte_carlo_stats(final_prices: np.ndarray, starting_price: float) -> dict:
    """
    Get stats from Monte Carlo sim, specifically final price for all sim paths, and starting price
    """
    returns = (final_prices - starting_price) / starting_price
    stats = {
        'mean_final_price': np.mean(final_prices),
        'median_final_price': np.median(final_prices),
        'std_final_price': np.std(final_prices),
        'min_final_price': np.min(final_prices),
        'max_final_price': np.max(final_prices),
        'p05': np.percentile(final_prices, 5),
        'p10': np.percentile(final_prices, 10),
        'p25': np.percentile(final_prices, 25),
        'p75': np.percentile(final_prices, 75),
        'p90': np.percentile(final_prices, 90),
        'p95': np.percentile(final_prices, 95),
        'mean_return': np.mean(returns),
        'median_return': np.median(returns),
        'prob_profit': np.mean(final_prices > starting_price),
        'prob_loss': np.mean(final_prices < starting_price),
    }
    return stats

# -------------------------
# UI
# -------------------------
st.title("📈 Stock Lab: API Data + SEC Scraping + Simulator (Streamlit)")

with st.sidebar:
    st.header("Controls")
    ticker = st.text_input("Ticker (e.g., AAPL, MSFT, TSLA):", value="AAPL").upper().strip()
    data_source = st.selectbox("Price Data Source (API)", ["Alpha Vantage (API)", "Yahoo (yfinance)"])
    st.caption("⚠️ Alpha Vantage free tier: 25 calls/day. Auto-falls back to Yahoo if limit reached.")
    start = st.date_input("Start date", value=(datetime.utcnow().date() - timedelta(days=365*3)))
    end   = st.date_input("End date", value=datetime.utcnow().date())
    show_ind = st.multiselect("Indicators", ["SMA(20)","SMA(50)","EMA(20)","RSI(14)","MACD(12,26,9)"], default=["SMA(20)","SMA(50)"])
    st.divider()
    st.caption("SEC Filings (scraped)")
    sec_count = st.slider("Rows to fetch", 10, 100, 40, 10)
    st.divider()
    st.caption("Monte Carlo Simulation")
    sim_days = st.slider("Horizon (trading days)", 30, 504, 252, 21)
    sim_paths = st.slider("Number of paths", 100, 5000, 1000, 100)

# -------------------------
# Load Price Data
# -------------------------
with st.spinner("Loading price data..."):
    df = pd.DataFrame()
    try:
        if data_source.startswith("Alpha"):
            try:
                df = alpha_vantage_daily_adjusted(ticker)
            except RuntimeError as e:
                error_msg = str(e).lower()
                if "rate limit" in error_msg or "premium" in error_msg or "subscription" in error_msg:
                    st.warning(f"⚠️ Alpha Vantage issue detected. Automatically switching to Yahoo Finance for price data...")
                    df = yfinance_prices(ticker)
                else:
                    raise
        else:
            df = yfinance_prices(ticker)
    except Exception as e:
        _nice_error(f"Price load error: {e}")

if df.empty:
    st.stop()

# Subset date range
mask = (df.index.date >= start) & (df.index.date <= end)
slice_df = df.loc[mask].copy()
if slice_df.empty:
    _nice_error("No data in selected date range.")
    st.stop()

price_col = "adjusted_close" if "adjusted_close" in slice_df.columns else "close"
price_df = slice_df[[price_col]].rename(columns={price_col:"price"}).copy()

# Add indicators
if "SMA(20)" in show_ind: price_df["SMA20"] = sma(price_df["price"], 20)
if "SMA(50)" in show_ind: price_df["SMA50"] = sma(price_df["price"], 50)
if "EMA(20)" in show_ind: price_df["EMA20"] = ema(price_df["price"], 20)

# -------------------------
# Tabs
# -------------------------
tab_prices, tab_fund, tab_news, tab_filings, tab_sim = st.tabs(
    ["💹 Prices", "📊 Fundamentals", "📰 News & Sentiment", "📄 Filings", "🎲 Simulator"]
)

# -------------------------
# Prices Tab
# -------------------------
with tab_prices:
    col1, col2 = st.columns([2,1])
    
    with col1:
        st.subheader(f"{ticker} Price")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=price_df.index, y=price_df["price"], name="Price", mode="lines"))
        for c in ["SMA20","SMA50","EMA20"]:
            if c in price_df.columns:
                fig.add_trace(go.Scatter(x=price_df.index, y=price_df[c], name=c, mode="lines"))
        fig.update_layout(height=420, margin=dict(l=10,r=10,t=40,b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
        st.plotly_chart(fig, use_container_width=True)

        # RSI
        if "RSI(14)" in show_ind:
            rsi_series = rsi(price_df["price"], 14)
            fig_rsi = px.line(rsi_series, labels={"value":"RSI","index":"Date"}, title="RSI(14)")
            fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
            fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
            fig_rsi.update_layout(height=220, margin=dict(l=10,r=10,t=30,b=10))
            st.plotly_chart(fig_rsi, use_container_width=True)

        # MACD
        if "MACD(12,26,9)" in show_ind:
            macd_line, signal_line, hist = macd(price_df["price"], 12, 26, 9)
            fig_macd = go.Figure()
            fig_macd.add_trace(go.Scatter(x=macd_line.index, y=macd_line, name="MACD", mode="lines"))
            fig_macd.add_trace(go.Scatter(x=signal_line.index, y=signal_line, name="Signal", mode="lines"))
            fig_macd.add_trace(go.Bar(x=hist.index, y=hist, name="Histogram"))
            fig_macd.update_layout(title="MACD(12,26,9)", height=260, margin=dict(l=10,r=10,t=30,b=10))
            st.plotly_chart(fig_macd, use_container_width=True)

    with col2:
        st.subheader("Summary")
        last_price = price_df["price"].iloc[-1]
        first_price = price_df["price"].iloc[0]
        cagr = (last_price/first_price)**(252/len(price_df)) - 1 if len(price_df) > 10 else np.nan
        daily_rets = price_df["price"].pct_change().dropna()
        ann_vol = daily_rets.std() * np.sqrt(252)

        st.metric("Last Price", f"${last_price:,.2f}")
        st.metric("Period Return", f"{(last_price/first_price - 1):.2%}")
        st.metric("Est. CAGR", f"{cagr:.2%}" if pd.notna(cagr) else "—")
        st.metric("Ann. Volatility", f"{ann_vol:.2%}")
        st.caption("Tip: Higher volatility means wider range of likely outcomes.")

# -------------------------
# Fundamentals Tab
# -------------------------
with tab_fund:
    st.subheader("Alpha Vantage Fundamentals Snapshot")
    try:
        ov = alpha_overview(ticker)
        key_fields = [
            ("Name", "Name"), ("Sector","Sector"), ("Market Cap","MarketCapitalization"),
            ("P/E","PERatio"), ("EPS TTM","EPS"), ("Profit Margin","ProfitMargin"),
            ("ROE TTM","ReturnOnEquityTTM"), ("ROA TTM","ReturnOnAssetsTTM"),
            ("Debt/Equity","DebtToEquityRatio"), ("Dividend Yield","DividendYield")
        ]
        rows = []
        for label, k in key_fields:
            val = ov.get(k, None)
            rows.append({"Metric": label, "Value": val})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        with st.expander("Beginner explanation"):
            st.write("- **P/E** ≈ how much investors pay per $1 of earnings (lower can be cheaper, but context matters).")
            st.write("- **ROE/ROA** measure profitability vs. equity/assets (higher often better).")
            st.write("- **Debt/Equity** shows leverage (higher = more debt risk).")
            st.write("- **Dividend Yield** is annual dividends ÷ price.")
    except Exception as e:
        _nice_error(f"Alpha Vantage fundamentals error: {e}")

    st.subheader("Statements (Annual)")
    try:
        stmts = alpha_financial_statements(ticker)
        c1, c2, c3 = st.columns(3)
        with c1: 
            st.write("**Income Statement**")
            st.dataframe(stmts["income"].tail(6), use_container_width=True)
        with c2: 
            st.write("**Balance Sheet**")
            st.dataframe(stmts["balance"].tail(6), use_container_width=True)
        with c3: 
            st.write("**Cash Flow**")
            st.dataframe(stmts["cashflow"].tail(6), use_container_width=True)
    except Exception as e:
        _nice_error(f"Alpha Vantage statements error: {e}")

# -------------------------
# News & Sentiment Tab
# -------------------------
with tab_news:
    st.subheader("Recent News & Sentiment")
    try:
        news_df = fetch_news(ticker, n=25)
        if news_df.empty:
            st.info("No recent news found.")
        else:
            # Title/description sentiment
            texts = (news_df["title"].fillna("") + ". " + news_df["description"].fillna("")).tolist()
            sent = analyze_sentiment_finbert(texts)
            if not sent.empty:
                news_df = news_df.reset_index(drop=True).join(sent)

                avg_score = news_df["signed_score"].mean()
                label_counts = news_df["label"].value_counts()

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Avg sentiment (p_pos - p_neg)", f"{avg_score:.3f}")
                    st.caption("Range ≈ [-1, +1]; >0 bullish tilt, <0 bearish tilt")
                with col2:
                    st.write("**Predicted label distribution:**")
                    for label, count in label_counts.items():
                        st.write(f"- {label.capitalize()}: {count} articles ({count/len(news_df)*100:.1f}%)")

                st.dataframe(
                    news_df[[
                        "published_at","source","title",
                        "label","confidence",
                        "p_positive","p_neutral","p_negative",
                        "signed_score","url"
                    ]].sort_values("published_at", ascending=False),
                    use_container_width=True
                )
    except Exception as e:
        _nice_error(f"News/Sentiment error: {e}")
    with st.expander("Beginner explanation"):
        st.write("We classify each article as **positive / neutral / negative** using **FinBERT**, a finance-specific language model.")
        st.write("- **p_positive / p_neutral / p_negative**: Model probabilities for each class.")
        st.write("- **label**: The most likely class (argmax).")
        st.write("- **confidence**: Probability of the predicted label.")
        st.write("- **Signed Score** = p_positive − p_negative. Directional polarity in roughly [-1, +1].")

# -------------------------
# Filings Tab
# -------------------------
with tab_filings:
    st.subheader("Latest SEC Filings (Scraped)")
    with st.spinner("Scraping SEC..."):
        try:
            filings = scrape_sec_filings(ticker, count=sec_count)
            if filings.empty:
                st.info("No filings found (or ticker not recognized).")
            else:
                show_cols = ["filing_date","filing_type","description","document_link"]
                st.dataframe(filings[show_cols].sort_values("filing_date", ascending=False), use_container_width=True)
        except Exception as e:
            _nice_error(f"SEC scraping error: {e}")

# -------------------------
# Simulator Tab
# -------------------------

with tab_sim:
    st.subheader("Monte Carlo Simulation")
    
    # Make seed random!
    col_seed1, col_seed2 = st.columns([3, 1])
    with col_seed1:
        use_random_seed = st.checkbox("Randomize seed each run", value=True)
    with col_seed2:
        if not use_random_seed:
            fixed_seed = st.number_input("Seed", min_value=0, value=42, step=1)
    
    with st.spinner("Simulating..."):
        try:
            # Set seed
            sim_seed = None if use_random_seed else int(fixed_seed)
            
            sim_df, annual_mu, annual_sigma, starting_price = monte_carlo_paths(
                slice_df[price_col], 
                days=sim_days, 
                n_paths=sim_paths,
                seed=sim_seed
            )
            
            q05 = sim_df.quantile(0.05, axis=1)
            q10 = sim_df.quantile(0.10, axis=1)
            q25 = sim_df.quantile(0.25, axis=1)
            q50 = sim_df.quantile(0.50, axis=1)
            q75 = sim_df.quantile(0.75, axis=1)
            q90 = sim_df.quantile(0.90, axis=1)
            q95 = sim_df.quantile(0.95, axis=1)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Starting Price", f"${starting_price:,.2f}")
            with col2:
                st.metric("Annual Drift (μ)", f"{annual_mu:.2%}")
            with col3:
                st.metric("Annual Volatility (σ)", f"{annual_sigma:.2%}")
            with col4:
                st.metric("Simulations", f"{sim_paths:,}")

            base_fig = go.Figure()
            
            base_fig.add_trace(go.Scatter(
                x=price_df.index, 
                y=price_df["price"], 
                name="History", 
                mode="lines",
                line=dict(color="pink", width=2)
            ))
            
            base_fig.add_trace(go.Scatter(
                x=sim_df.index, 
                y=q95, 
                name="P95", 
                mode="lines", 
                line=dict(dash="dot", color="lightcoral", width=1)
            ))
            base_fig.add_trace(go.Scatter(
                x=sim_df.index, 
                y=q90, 
                name="P90", 
                mode="lines", 
                line=dict(dash="dash", color="coral", width=1.5)
            ))
            base_fig.add_trace(go.Scatter(
                x=sim_df.index, 
                y=q75, 
                name="P75", 
                mode="lines", 
                line=dict(dash="dash", color="orange", width=1)
            ))
            base_fig.add_trace(go.Scatter(
                x=sim_df.index, 
                y=q50, 
                name="Median (P50)", 
                mode="lines",
                line=dict(color="green", width=2)
            ))
            base_fig.add_trace(go.Scatter(
                x=sim_df.index, 
                y=q25, 
                name="P25", 
                mode="lines", 
                line=dict(dash="dash", color="lightblue", width=1)
            ))
            base_fig.add_trace(go.Scatter(
                x=sim_df.index, 
                y=q10, 
                name="P10", 
                mode="lines", 
                line=dict(dash="dash", color="steelblue", width=1.5)
            ))
            base_fig.add_trace(go.Scatter(
                x=sim_df.index, 
                y=q05, 
                name="P05", 
                mode="lines", 
                line=dict(dash="dot", color="blue", width=1)
            ))
            
            base_fig.update_layout(
                height=420, 
                margin=dict(l=10,r=10,t=30,b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                hovermode="x unified"
            )
            st.plotly_chart(base_fig, use_container_width=True)

            final_prices = sim_df.iloc[-1].values
            stats = calculate_monte_carlo_stats(final_prices, starting_price)
            
            st.subheader("Custom Threshold Analysis")
            
            col_calc1, col_calc2 = st.columns(2)
            
            with col_calc1:
                st.write("*Calculate probability of falling below a price:*")
                target_below = st.number_input(
                    "Target price level", 
                    min_value=0.0, 
                    value=float(starting_price * 0.90),
                    step=1.0,
                    key="below"
                )
                if target_below > 0:
                    prob_below = (final_prices <= target_below).mean()
                    loss_amount = starting_price - target_below
                    loss_pct = loss_amount / starting_price
                    
                    st.metric("Probability of reaching ≤ target", f"{prob_below:.2%}")
                    if target_below < starting_price:
                        st.caption(f"This represents a loss of ${loss_amount:,.2f} ({loss_pct:.1%})")
                    elif target_below > starting_price:
                        gain_amount = target_below - starting_price
                        gain_pct = gain_amount / starting_price
                        st.caption(f"This represents a gain of ${gain_amount:,.2f} ({gain_pct:.1%})")
                    else:
                        st.caption("This is the starting price (breakeven)")
            
            with col_calc2:
                st.write("*Calculate probability of exceeding a price:*")
                target_above = st.number_input(
                    "Target price level", 
                    min_value=0.0, 
                    value=float(starting_price * 1.10),
                    step=1.0,
                    key="above"
                )
                if target_above > 0:
                    prob_above = (final_prices >= target_above).mean()
                    gain_amount = target_above - starting_price
                    gain_pct = gain_amount / starting_price
                    
                    st.metric("Probability of reaching ≥ target", f"{prob_above:.2%}")
                    if target_above > starting_price:
                        st.caption(f"This represents a gain of ${gain_amount:,.2f} ({gain_pct:.1%})")
                    elif target_above < starting_price:
                        loss_amount = starting_price - target_above
                        loss_pct = loss_amount / starting_price
                        st.caption(f"This represents a loss of ${loss_amount:,.2f} ({loss_pct:.1%})")
                    else:
                        st.caption("This is the starting price (breakeven)")
            
            st.subheader("Final Price Distribution Statistics")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean", f"${stats['mean_final_price']:,.2f}")
                st.metric("Median", f"${stats['median_final_price']:,.2f}")
            with col2:
                st.metric("Std Dev", f"${stats['std_final_price']:,.2f}")
                st.metric("Min", f"${stats['min_final_price']:,.2f}")
            with col3:
                st.metric("Max", f"${stats['max_final_price']:,.2f}")
                st.metric("P05", f"${stats['p05']:,.2f}")
            with col4:
                st.metric("P95", f"${stats['p95']:,.2f}")
                st.metric("Prob Profit", f"{stats['prob_profit']:.1%}")
            
            st.subheader("Return Metrics")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Mean Return", f"{stats['mean_return']:.2%}")
            with col2:
                st.metric("Median Return", f"{stats['median_return']:.2%}")
            with col3:
                st.metric("Prob Loss", f"{stats['prob_loss']:.1%}")

        except Exception as e:
            _nice_error(f"Simulation error: {e}")
            import traceback
            st.code(traceback.format_exc())

st.caption("Notes: Alpha Vantage has rate limits; if you see an API note, try again or use yfinance. Be considerate with SEC scraping (add a descriptive User-Agent, keep requests modest). This app is educational, not investment advice.")