from datetime import datetime, timedelta
import re
import time
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from google import genai
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import yfinance as yf

# ==========================================
# 全域頁面設定（僅能呼叫一次）
# ==========================================
st.set_page_config(
    page_title="自主學習股票系統｜AI 量化 × 基本面 × 三大法人 × 當日波動",
    page_icon="📈",
    layout="wide",
)

# ==========================================
# 初始化 Session State
# ==========================================
if "ticker_input" not in st.session_state:
    st.session_state["ticker_input"] = "2454"
if "ai_report" not in st.session_state:
    st.session_state["ai_report"] = ""
if "ai_report_meta" not in st.session_state:
    st.session_state["ai_report_meta"] = ""
if "multi_run_active" not in st.session_state:
    st.session_state["multi_run_active"] = False


def set_ticker(code: str):
    st.session_state["ticker_input"] = code
    st.session_state["ai_report"] = ""


# ==========================================
# 模組 A：單股 AI 量化系統資料函式（原第二段）
# ==========================================
@st.cache_data(ttl=600, show_spinner=False)
def fetch_stock_data(raw_code: str, period: str):
    code_clean = raw_code.strip().upper()
    if code_clean.endswith(".TW") or code_clean.endswith(".TWO") or code_clean.startswith("^"):
        candidates = [code_clean]
    elif code_clean and code_clean[0].isdigit():
        candidates = [f"{code_clean}.TW", f"{code_clean}.TWO"]
    else:
        candidates = [code_clean]

    for code in candidates:
        ticker = yf.Ticker(code)
        df = ticker.history(period=period)
        if df is not None and not df.empty:
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            try:
                info = ticker.info or {}
            except Exception:
                info = {}
            return code, df, info
    return None, None, {}


@st.cache_data(ttl=600, show_spinner=False)
def fetch_news(stock_id: str):
    news_list = []
    stock_name = stock_id

    if stock_id.endswith(".TW") or stock_id.endswith(".TWO"):
        base_url = "https://tw.stock.yahoo.com"
        url = f"{base_url}/quote/{stock_id}/news"
        headers = {"User-Agent": "Mozilla/5.0"}
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            soup = BeautifulSoup(resp.text, "html.parser")
            if soup.title and "(" in soup.title.text:
                stock_name = soup.title.text.split("(")[0].strip()

            seen = set()
            for tag in soup.find_all("h3"):
                title = tag.get_text(strip=True)
                if len(title) > 8 and "個股相關新聞與公告" not in title and title not in seen:
                    link_tag = tag.find("a") or tag.find_parent("a")
                    href = link_tag.get("href", "") if link_tag else ""
                    full_url = urljoin(base_url, href) if href else ""
                    news_list.append((title, full_url))
                    seen.add(title)
                    if len(news_list) >= 5:
                        break
        except Exception:
            pass
    else:
        try:
            ticker = yf.Ticker(stock_id)
            raw_news = ticker.news or []
            for item in raw_news[:5]:
                content = item.get("content", item)
                title = content.get("title", "")
                link = ""
                if isinstance(content.get("canonicalUrl"), dict):
                    link = content["canonicalUrl"].get("url", "")
                elif isinstance(content.get("clickThroughUrl"), dict):
                    link = content["clickThroughUrl"].get("url", "")
                else:
                    link = item.get("link", "")
                if title:
                    news_list.append((title, link))
        except Exception:
            pass

    return stock_name, news_list


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["MA5"] = df["Close"].rolling(window=5).mean()
    df["MA20"] = df["Close"].rolling(window=20).mean()
    df["MA60"] = df["Close"].rolling(window=60).mean()

    std20 = df["Close"].rolling(window=20).std()
    df["BB_Upper"] = df["MA20"] + 2 * std20
    df["BB_Lower"] = df["MA20"] - 2 * std20

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, pd.NA)
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["DIF"] = ema12 - ema26
    df["DEA"] = df["DIF"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["DIF"] - df["DEA"]

    low_min = df["Low"].rolling(window=9).min()
    high_max = df["High"].rolling(window=9).max()
    rsv = ((df["Close"] - low_min) / (high_max - low_min).replace(0, pd.NA) * 100).fillna(50.0)
    k_vals, d_vals = [50.0], [50.0]
    for val in rsv.iloc[1:]:
        k = (2 / 3) * k_vals[-1] + (1 / 3) * float(val)
        d = (2 / 3) * d_vals[-1] + (1 / 3) * k
        k_vals.append(k)
        d_vals.append(d)
    df["K"] = k_vals
    df["D"] = d_vals
    return df


def run_backtest(df: pd.DataFrame, strategy_name: str):
    bt = calculate_indicators(df).dropna(subset=["MA20", "RSI"]).copy()
    if len(bt) < 20:
        return None

    positions = []
    pos = 0
    trade_returns = []
    entry_price = 0.0

    for i in range(len(bt)):
        close = bt["Close"].iloc[i]
        ma20 = bt["MA20"].iloc[i]
        rsi = bt["RSI"].iloc[i]

        if strategy_name == "MA20 均線突破策略":
            if pos == 0 and close > ma20:
                pos = 1
                entry_price = close
            elif pos == 1 and close < ma20:
                pos = 0
                trade_returns.append((close - entry_price) / entry_price)
        else:
            if pos == 0 and rsi < 30:
                pos = 1
                entry_price = close
            elif pos == 1 and rsi > 70:
                pos = 0
                trade_returns.append((close - entry_price) / entry_price)

        positions.append(pos)

    if pos == 1 and entry_price > 0:
        trade_returns.append((bt["Close"].iloc[-1] - entry_price) / entry_price)

    bt["Position"] = pd.Series(positions, index=bt.index).shift(1).fillna(0)
    bt["Daily_Ret"] = bt["Close"].pct_change().fillna(0)
    bt["Strat_Ret"] = bt["Position"] * bt["Daily_Ret"]

    bt["BuyHold_Equity"] = (1 + bt["Daily_Ret"]).cumprod()
    bt["Strat_Equity"] = (1 + bt["Strat_Ret"]).cumprod()

    strat_total_ret = (bt["Strat_Equity"].iloc[-1] - 1) * 100
    bh_total_ret = (bt["BuyHold_Equity"].iloc[-1] - 1) * 100

    rolling_max = bt["Strat_Equity"].cummax()
    drawdown = (bt["Strat_Equity"] - rolling_max) / rolling_max
    max_dd = drawdown.min() * 100

    total_trades = len(trade_returns)
    win_rate = (sum(1 for r in trade_returns if r > 0) / total_trades * 100) if total_trades > 0 else 0.0

    return {
        "df": bt,
        "strat_ret": strat_total_ret,
        "bh_ret": bh_total_ret,
        "max_dd": max_dd,
        "win_rate": win_rate,
        "trades": total_trades,
    }


# ==========================================
# 模組 B：多股基本面 × 布林 × 三大法人 × 分時波動（原第一段）
# ==========================================
@st.cache_data(ttl=3600, show_spinner=False)
def download_history_with_retry(
    symbol: str, start: str, end: str, retries: int = 3
) -> pd.DataFrame:
    """安全下載歷史股價，含重試與 MultiIndex 欄位處理"""
    for attempt in range(1, retries + 1):
        try:
            data = yf.download(
                symbol,
                start=start,
                end=end,
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            if data is not None and not data.empty:
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = data.columns.get_level_values(0)
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    if col in data.columns:
                        data[col] = pd.to_numeric(data[col], errors="coerce")
                data = data.dropna(subset=["High", "Low", "Close"])
                if not data.empty:
                    if data.index.tz is not None:
                        data.index = data.index.tz_localize(None)
                    return data
        except Exception:
            pass
        if attempt < retries:
            time.sleep(2)
    return pd.DataFrame()


@st.cache_data(ttl=60, show_spinner=False)
def download_intraday_data(
    symbol: str, interval: str = "5m"
) -> tuple[pd.DataFrame, str]:
    """下載當日分時波動資料；若無當日資料則自動改抓近 5 日分時作備援"""
    attempts = [
        ("1d", interval, "當日盤中/最近交易日分時"),
        ("5d", "15m" if interval in ("1m", "5m") else interval, "近 5 日分時（備援）"),
    ]
    for period, iv, label in attempts:
        try:
            df = yf.download(
                symbol,
                period=period,
                interval=iv,
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df.dropna(subset=["High", "Low", "Close"])
                if not df.empty:
                    if period == "1d":
                        last_day = df.index[-1].date()
                        day_df = df[df.index.date == last_day]
                        if not day_df.empty:
                            return day_df, f"{label}（{last_day}，間隔 {iv}）"
                    return df, f"{label}（間隔 {iv}）"
        except Exception:
            continue
    return pd.DataFrame(), "無分時資料"


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_wikipedia_company_nature(
    ticker_symbol: str, short_name: str = "", long_name: str = ""
) -> str | None:
    """透過維基百科 MediaWiki API 抓取公司性質與業務簡介"""
    headers = {"User-Agent": "StockAnalysisApp/1.0 (Streamlit Financial Dashboard)"}
    upper_sym = ticker_symbol.strip().upper()
    is_tw = upper_sym.endswith(".TW") or upper_sym.endswith(".TWO")
    clean_code = upper_sym.split(".")[0]

    suffix_pattern = r"(股份有限公司|有限公司|控股|集團|,?\s*Inc\.?|,?\s*Corp\.?|,?\s*Corporation|,?\s*Ltd\.?|,?\s*Limited|,?\s*Co\.?|,?\s*PLC|,?\s*N\.V\.?)"

    def clean_company_name(raw_name: str) -> str:
        if not raw_name:
            return ""
        cleaned = re.sub(suffix_pattern, "", raw_name, flags=re.IGNORECASE)
        return cleaned.strip(" ,.-")

    def query_wiki_extract(lang: str, keyword: str) -> str | None:
        if not keyword:
            return None
        api_url = f"https://{lang}.wikipedia.org/w/api.php"
        try:
            search_params = {
                "action": "query",
                "list": "search",
                "srsearch": keyword,
                "srlimit": 2,
                "format": "json",
            }
            if lang == "zh":
                search_params["variant"] = "zh-tw"

            s_resp = requests.get(api_url, params=search_params, headers=headers, timeout=8)
            s_resp.raise_for_status()
            search_hits = s_resp.json().get("query", {}).get("search", [])
            if not search_hits:
                return None

            page_title = search_hits[0]["title"]
            extract_params = {
                "action": "query",
                "prop": "extracts",
                "exintro": True,
                "explaintext": True,
                "exsentences": 2,
                "titles": page_title,
                "redirects": 1,
                "format": "json",
            }
            if lang == "zh":
                extract_params["variant"] = "zh-tw"

            e_resp = requests.get(api_url, params=extract_params, headers=headers, timeout=8)
            e_resp.raise_for_status()
            pages = e_resp.json().get("query", {}).get("pages", {})

            for page_id, page_data in pages.items():
                if str(page_id) == "-1":
                    continue
                extract_text = page_data.get("extract", "").strip()
                if not extract_text:
                    continue
                if "可能是指" in extract_text or "may refer to" in extract_text.lower():
                    continue
                extract_text = re.sub(r"\s+", " ", extract_text)
                max_len = 95 if lang == "zh" else 160
                if len(extract_text) > max_len:
                    extract_text = extract_text[:max_len].rstrip("，,、 ") + "..."
                return f"【Wiki｜{page_title}】{extract_text}"
        except Exception:
            return None
        return None

    base_short = clean_company_name(short_name)
    base_long = clean_company_name(long_name)

    queries = []
    if is_tw:
        if base_long:
            queries.append(("zh", base_long))
        if base_short and base_short != base_long:
            queries.append(("zh", base_short))
        queries.append(("zh", f"台股 {clean_code}"))
        if base_long:
            queries.append(("en", base_long))
        if base_short:
            queries.append(("en", base_short))
    else:
        if base_long:
            queries.append(("en", base_long))
        if base_short and base_short != base_long:
            queries.append(("en", base_short))
        queries.append(("en", f"{clean_code} stock"))
        if base_short:
            queries.append(("zh", base_short))

    for lang, kw in queries:
        result = query_wiki_extract(lang, kw)
        if result:
            return result

    return None


@st.cache_data(ttl=3600, show_spinner=False)
def get_institutional_investors(
    ticker_symbol: str, lookback_days: int = 20
) -> tuple[pd.DataFrame, str]:
    """串接 FinMind API 抓取台股三大法人買賣超資訊（單位：張）"""
    upper_sym = ticker_symbol.strip().upper()
    if not (upper_sym.endswith(".TW") or upper_sym.endswith(".TWO")):
        return pd.DataFrame(), "非台股代號（僅 .TW / .TWO 支援三大法人查詢）"

    stock_id = upper_sym.split(".")[0]
    query_start = (
        datetime.today() - timedelta(days=int(lookback_days * 2.2) + 10)
    ).strftime("%Y-%m-%d")

    url = "https://api.finmindtrade.com/api/v4/data"
    params = {
        "dataset": "TaiwanStockInstitutionalInvestorsBuySell",
        "data_id": stock_id,
        "start_date": query_start,
    }

    try:
        resp = requests.get(url, params=params, timeout=12)
        resp.raise_for_status()
        payload = resp.json()
        raw_data = payload.get("data", [])
        if not raw_data:
            return (
                pd.DataFrame(),
                f"查無 {stock_id} 近期三大法人資料（可能為 ETF 特殊格式或 API 暫無回傳）",
            )

        raw_df = pd.DataFrame(raw_data)
        raw_df["net_shares"] = pd.to_numeric(raw_df["buy"], errors="coerce").fillna(0) - pd.to_numeric(
            raw_df["sell"], errors="coerce"
        ).fillna(0)

        def map_investor_group(name: str) -> str:
            if "Foreign" in name:
                return "外資"
            if "Investment_Trust" in name:
                return "投信"
            if "Dealer" in name:
                return "自營商"
            return "其他"

        raw_df["法人類別"] = raw_df["name"].apply(map_investor_group)
        pivot_df = raw_df.pivot_table(
            index="date",
            columns="法人類別",
            values="net_shares",
            aggfunc="sum",
            fill_value=0,
        ).sort_index()

        for col in ["外資", "投信", "自營商"]:
            if col not in pivot_df.columns:
                pivot_df[col] = 0.0

        result_df = (pivot_df[["外資", "投信", "自營商"]] / 1000.0).round(1)
        result_df["三大法人合計"] = result_df.sum(axis=1).round(1)
        result_df = result_df.tail(lookback_days)
        result_df.index.name = "日期"

        return result_df, f"資料來源：FinMind（單位：張，近 {len(result_df)} 個交易日）"
    except Exception as e:
        return pd.DataFrame(), f"三大法人資料連線異常：{e}"


@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamental_info(ticker_symbol: str) -> dict | None:
    """抓取單一股票基本面指標（公司性質改從維基百科抓取）"""
    try:
        stock = yf.Ticker(ticker_symbol)
        info = stock.info or {}
        bs = stock.balance_sheet

        if not info and (bs is None or bs.empty):
            return None

        currency = info.get("currency", "")
        short_name = info.get("shortName", "")
        long_name = info.get("longName", "")
        display_name = short_name or long_name or ticker_symbol

        wiki_nature = fetch_wikipedia_company_nature(ticker_symbol, short_name, long_name)
        sector = info.get("sector", "")
        industry = info.get("industry", "")
        fallback_nature = " / ".join(x for x in [sector, industry] if x) or "N/A"
        company_nature = wiki_nature if wiki_nature else fallback_nature

        # 計算負債比率（從資產負債表）
        debt_ratio = None
        if bs is not None and not bs.empty:
            try:
                latest_col = bs.columns[0]
                total_assets = None
                total_liab = None
                for key in ["Total Assets"]:
                    if key in bs.index:
                        total_assets = bs.loc[key, latest_col]
                        break
                for key in ["Total Liabilities Net Minority Interest", "Total Liab"]:
                    if key in bs.index:
                        total_liab = bs.loc[key, latest_col]
                        break
                if pd.notna(total_assets) and pd.notna(total_liab) and float(total_assets) > 0:
                    debt_ratio = float(total_liab) / float(total_assets) * 100
            except Exception:
                debt_ratio = None

        dy_raw = info.get("trailingAnnualDividendYield")
        if dy_raw is None:
            dy_raw = info.get("dividendYield")
        if isinstance(dy_raw, (int, float)):
            dy_str = f"{dy_raw:.2f}%" if dy_raw > 1 else f"{dy_raw * 100:.2f}%"
        else:
            dy_str = "N/A"

        roe_raw = info.get("returnOnEquity")
        roe_str = f"{roe_raw * 100:.2f}%" if isinstance(roe_raw, (int, float)) else "N/A"

        pe_val = info.get("trailingPE")
        pb_val = info.get("priceToBook")
        eps_val = info.get("trailingEps")
        mcap_val = info.get("marketCap")

        return {
            "股票代號": ticker_symbol,
            "名稱": display_name,
            "幣別": currency or ("TWD" if ".TW" in ticker_symbol else "USD"),
            "EPS": f"{eps_val:.2f}" if isinstance(eps_val, (int, float)) else "N/A",
            "本益比 (P/E)": f"{pe_val:.2f}" if isinstance(pe_val, (int, float)) else "N/A",
            "股價淨值比 (P/B)": f"{pb_val:.2f}" if isinstance(pb_val, (int, float)) else "N/A",
            "ROE": roe_str,
            "殖利率": dy_str,
            "負債比": f"{debt_ratio:.1f}%" if debt_ratio is not None else "N/A",
            "市值": f"{mcap_val / 1e8:,.1f} 億" if isinstance(mcap_val, (int, float)) else "N/A",
            "公司性質（Wiki/產業）": company_nature,
        }
    except Exception:
        return None


# ==========================================
# 左側邊欄：整合兩套系統設定（分區收納不雜亂）
# ==========================================
with st.sidebar:
    st.header("⚙️ 單股 AI 看盤設定（分頁 1–3）")

    st.subheader("⭐ 快捷區")
    watchlist = [
        ("2330", "台積電"),
        ("2454", "聯發科"),
        ("0050", "台灣50"),
        ("^TWII", "加權指數"),
        ("^SOX", "費城半導體"),
        ("NVDA", "NVIDIA"),
        ("TSM", "台積電ADR"),
    ]
    cols = st.columns(2)
    for idx, (code, label) in enumerate(watchlist):
        cols[idx % 2].button(
            f"{code} {label}",
            key=f"wl_{code}",
            use_container_width=True,
            on_click=set_ticker,
            args=(code,),
        )

    period_map = {
        "1 個月": "1mo",
        "3 個月": "3mo",
        "6 個月": "6mo",
        "1 年": "1y",
        "3 年": "3y",
    }
    selected_period_label = st.selectbox("📅 單股時間區間", list(period_map.keys()), index=2)
    selected_period = period_map[selected_period_label]

    with st.expander("📊 技術指標開關（主圖 / 副圖）", expanded=True):
        show_ma5 = st.checkbox("MA5 (週線)", value=True)
        show_ma20 = st.checkbox("MA20 (月線)", value=True)
        show_ma60 = st.checkbox("MA60 (季線)", value=False)
        show_bb = st.checkbox("布林通道 (BBands)", value=False)
        st.divider()
        show_rsi = st.checkbox("RSI (14)", value=True)
        show_macd = st.checkbox("MACD (12,26,9)", value=False)
        show_kd = st.checkbox("KD (9,3,3)", value=False)

    st.divider()
    st.header("🏢 多股基本面 × 三大法人 × 波動設定（分頁 4）")
    tickers_input = st.text_input(
        "股票代號（以逗號分隔）",
        value="2330.TW, 2454.TW, SPY, NVDA",
        help="台股上市請加 .TW、上櫃請加 .TWO（支援三大法人查詢）；美股請直接輸入代號。",
    )
    start_date = st.date_input("歷史區間開始日期", value=datetime(2024, 1, 1))
    use_today = st.checkbox("歷史區間結束日期使用今天", value=True)
    custom_end_date = st.date_input(
        "自訂歷史區間結束日期",
        value=datetime.today(),
        disabled=use_today,
    )
    window = st.number_input(
        "移動平均天數 (Window)",
        min_value=5,
        max_value=500,
        value=252,
    )
    chart_style = st.radio(
        "互動圖表價格呈現方式",
        options=["K線圖 (Candlestick)", "收盤價折線圖 (Line)"],
        index=0,
        horizontal=False,
    )
    intraday_interval = st.selectbox(
        "當日波動圖時間顆粒",
        options=["5m", "1m", "15m", "30m"],
        index=0,
        help="5m 適合觀察全日波動節奏；1m 細節最細但資料點較多。",
    )
    amplitude_threshold = st.number_input(
        "當日振幅提醒門檻 (%)",
        min_value=0.5,
        max_value=30.0,
        value=3.0,
        step=0.5,
        help="當（當日最高價 - 當日最低價）/ 當日最低價 達此百分比時，顯示盤中波動提醒。",
    )
    inst_days = st.slider(
        "三大法人查詢天數（僅台股）",
        min_value=5,
        max_value=60,
        value=20,
        step=5,
    )
    run_btn = st.button(
        "🚀 開始多股分析（分頁 4）",
        type="primary",
        use_container_width=True,
    )
    if run_btn:
        st.session_state["multi_run_active"] = True

    st.divider()
    st.header("⏱️ 盤中自動刷新")
    auto_refresh = st.checkbox(
        "啟用自動刷新（定期更新當日波動圖）",
        value=False,
        help="開啟後會依設定間隔自動重新抓取各檔股票當日分時資料並更新畫面。",
    )
    refresh_interval = st.number_input(
        "刷新間隔（秒）",
        min_value=15,
        max_value=600,
        value=60,
        step=15,
        disabled=not auto_refresh,
    )


# ==========================================
# 主畫面標題與單股輸入列
# ==========================================
st.title("📈 自主學習股票系統｜AI 量化 × 基本面 × 三大法人 × 當日波動")
st.caption("支援台股上市櫃、美股與大盤指數｜多指標互動 K 線、AI 短評、策略回測、雙股對比、多股基本面、布林預估、三大法人與盤中分時波動")

col_in, col_btn = st.columns([4, 1])
with col_in:
    raw_code = st.text_input(
        "單股查詢代號（台股如 2330、0050；美股如 NVDA、TSM；指數如 ^TWII、^SOX）",
        key="ticker_input",
    )
with col_btn:
    st.write("")
    st.write("")
    if st.button("🔄 重新整理全部資料", use_container_width=True):
        fetch_stock_data.clear()
        fetch_news.clear()
        download_history_with_retry.clear()
        download_intraday_data.clear()
        get_institutional_investors.clear()
        get_fundamental_info.clear()
        st.rerun()

# 建立四大功能分頁
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 綜合看盤與 AI 分析",
    "🧪 簡易策略回測",
    "⚖️ 雙股強弱對比",
    "🏢 多股基本面 × 布林預估 × 三大法人 × 當日波動",
])

# 抓取單股主標的資料（供分頁 1–3 使用）
with st.spinner(f"正在載入 {raw_code} 市場資料..."):
    stock_id, raw_df, info = fetch_stock_data(raw_code, selected_period)

if raw_df is not None:
    df = calculate_indicators(raw_df)
    stock_name_news, news_list = fetch_news(stock_id)
    display_name = stock_name_news if stock_name_news != stock_id else info.get("shortName", stock_id)
else:
    df, news_list, display_name = None, [], raw_code


# ==========================================
# 分頁 1：綜合看盤、基本面、新聞與 AI 報告
# ==========================================
with tab1:
    if df is None:
        st.error(f"找不到代號「{raw_code}」的股價資料，請確認代號是否正確。")
    else:
        latest_date = df.index[-1].strftime("%Y-%m-%d")
        latest_close = df["Close"].iloc[-1]
        prev_close = df["Close"].iloc[-2] if len(df) > 1 else latest_close
        price_diff = latest_close - prev_close
        pct_diff = (price_diff / prev_close * 100) if prev_close else 0.0
        latest_ma20 = df["MA20"].iloc[-1]
        latest_rsi = df["RSI"].iloc[-1]
        currency = info.get("currency", "TWD" if ".TW" in stock_id else "USD")

        st.subheader(f"{display_name} ({stock_id})｜最新資料日期：{latest_date}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("最新收盤價", f"{latest_close:.2f} {currency}", f"{price_diff:+.2f} ({pct_diff:+.2f}%)")
        m2.metric("20 日均線 (MA20)", f"{latest_ma20:.2f}" if pd.notna(latest_ma20) else "N/A")
        m3.metric("RSI (14)", f"{latest_rsi:.2f}" if pd.notna(latest_rsi) else "N/A")
        m4.metric("最新 K / D 值", f"{df['K'].iloc[-1]:.1f} / {df['D'].iloc[-1]:.1f}")

        pe_ratio = info.get("trailingPE")
        dy_raw = info.get("trailingAnnualDividendYield")
        if dy_raw is None:
            dy_raw = info.get("dividendYield")
        if dy_raw is not None:
            dy_str = f"{dy_raw:.2f}%" if dy_raw > 1 else f"{dy_raw * 100:.2f}%"
        else:
            dy_str = "N/A"
        high_52w = info.get("fiftyTwoWeekHigh")
        low_52w = info.get("fiftyTwoWeekLow")

        f1, f2, f3, f4 = st.columns(4)
        f1.metric("本益比 (P/E)", f"{pe_ratio:.2f}" if isinstance(pe_ratio, (int, float)) else "N/A")
        f2.metric("殖利率", dy_str)
        f3.metric("52 週最高", f"{high_52w:.2f}" if isinstance(high_52w, (int, float)) else "N/A")
        f4.metric("52 週最低", f"{low_52w:.2f}" if isinstance(low_52w, (int, float)) else "N/A")

        sub_panels = []
        if show_rsi:
            sub_panels.append("RSI (14)")
        if show_macd:
            sub_panels.append("MACD (12,26,9)")
        if show_kd:
            sub_panels.append("KD (9,3,3)")

        total_rows = 2 + len(sub_panels)
        if len(sub_panels) == 0:
            row_heights = [0.78, 0.22]
            chart_height = 560
        elif len(sub_panels) == 1:
            row_heights = [0.58, 0.18, 0.24]
            chart_height = 700
        elif len(sub_panels) == 2:
            row_heights = [0.48, 0.14, 0.19, 0.19]
            chart_height = 840
        else:
            row_heights = [0.42, 0.13, 0.15, 0.15, 0.15]
            chart_height = 960

        subplot_titles = [f"{display_name} ({stock_id}) K 線圖", "成交量"] + sub_panels
        dates = df.index.strftime("%Y-%m-%d")
        vol_colors = ["#e74c3c" if c >= o else "#2ecc71" for c, o in zip(df["Close"], df["Open"])]

        fig = make_subplots(
            rows=total_rows,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.035,
            row_heights=row_heights,
            subplot_titles=subplot_titles,
        )

        fig.add_trace(
            go.Candlestick(
                x=dates,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="K 線",
                increasing_line_color="#e74c3c",
                increasing_fillcolor="#e74c3c",
                decreasing_line_color="#2ecc71",
                decreasing_fillcolor="#2ecc71",
            ),
            row=1, col=1,
        )

        if show_ma5:
            fig.add_trace(go.Scatter(x=dates, y=df["MA5"], mode="lines", name="MA5", line=dict(color="#3498db", width=1.4)), row=1, col=1)
        if show_ma20:
            fig.add_trace(go.Scatter(x=dates, y=df["MA20"], mode="lines", name="MA20", line=dict(color="#ff7f0e", width=1.8)), row=1, col=1)
        if show_ma60:
            fig.add_trace(go.Scatter(x=dates, y=df["MA60"], mode="lines", name="MA60", line=dict(color="#9b59b6", width=1.8)), row=1, col=1)
        if show_bb:
            fig.add_trace(go.Scatter(x=dates, y=df["BB_Upper"], mode="lines", name="布林上軌", line=dict(color="rgba(128,128,128,0.6)", width=1, dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=dates, y=df["BB_Lower"], mode="lines", name="布林下軌", line=dict(color="rgba(128,128,128,0.6)", width=1, dash="dot"), fill="tonexty", fillcolor="rgba(128,128,128,0.08)"), row=1, col=1)

        fig.add_trace(
            go.Bar(x=dates, y=df["Volume"], name="成交量", marker_color=vol_colors, opacity=0.8),
            row=2, col=1,
        )

        current_row = 3
        if show_rsi:
            fig.add_trace(go.Scatter(x=dates, y=df["RSI"], mode="lines", name="RSI(14)", line=dict(color="#9467bd", width=1.6)), row=current_row, col=1)
            fig.add_hline(y=70, line_dash="dot", line_color="red", opacity=0.6, row=current_row, col=1)
            fig.add_hline(y=30, line_dash="dot", line_color="green", opacity=0.6, row=current_row, col=1)
            fig.update_yaxes(title_text="RSI", range=[0, 100], row=current_row, col=1)
            current_row += 1

        if show_macd:
            macd_colors = ["#e74c3c" if v >= 0 else "#2ecc71" for v in df["MACD_Hist"]]
            fig.add_trace(go.Bar(x=dates, y=df["MACD_Hist"], name="MACD柱", marker_color=macd_colors, opacity=0.65), row=current_row, col=1)
            fig.add_trace(go.Scatter(x=dates, y=df["DIF"], mode="lines", name="DIF", line=dict(color="#ff7f0e", width=1.5)), row=current_row, col=1)
            fig.add_trace(go.Scatter(x=dates, y=df["DEA"], mode="lines", name="DEA", line=dict(color="#3498db", width=1.5)), row=current_row, col=1)
            fig.update_yaxes(title_text="MACD", row=current_row, col=1)
            current_row += 1

        if show_kd:
            fig.add_trace(go.Scatter(x=dates, y=df["K"], mode="lines", name="K 值", line=dict(color="#e67e22", width=1.5)), row=current_row, col=1)
            fig.add_trace(go.Scatter(x=dates, y=df["D"], mode="lines", name="D 值", line=dict(color="#2980b9", width=1.5)), row=current_row, col=1)
            fig.add_hline(y=80, line_dash="dot", line_color="red", opacity=0.6, row=current_row, col=1)
            fig.add_hline(y=20, line_dash="dot", line_color="green", opacity=0.6, row=current_row, col=1)
            fig.update_yaxes(title_text="KD", range=[0, 100], row=current_row, col=1)

        fig.update_layout(
            height=chart_height,
            xaxis_rangeslider_visible=False,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=10, r=10, t=55, b=10),
        )
        fig.update_xaxes(type="category", nticks=8)
        fig.update_yaxes(title_text=f"價格 ({currency})", row=1, col=1)
        fig.update_yaxes(title_text="量能", row=2, col=1)

        st.plotly_chart(fig, use_container_width=True)

        with st.expander("📰 查看近期相關財經新聞（點擊標題看原文）", expanded=True):
            if news_list:
                for i, (title, link) in enumerate(news_list, 1):
                    if link:
                        st.markdown(f"{i}. [{title}]({link})")
                    else:
                        st.write(f"{i}. {title}")
            else:
                st.write("暫時沒有抓到相關新聞標題，將改以技術面與基本面進行分析。")

        st.divider()
        st.subheader("🤖 Gemini AI 量化分析報告")
        col_style, col_ai_btn = st.columns([3, 1])
        with col_style:
            ai_style = st.selectbox(
                "選擇分析視角",
                ["綜合基本面與消息面", "短線技術面操作視角", "波段趨勢與風險評估"],
            )
        with col_ai_btn:
            st.write("")
            st.write("")
            gen_ai_btn = st.button("✨ 產生 AI 短評", type="primary", use_container_width=True)

        if gen_ai_btn:
            with st.spinner("正在請 Gemini AI 撰寫量化短評..."):
                try:
                    api_key = st.secrets["GEMINI_API_KEY"]
                    client = genai.Client(api_key=api_key)
                    news_text = "\n".join(f"- {t}" for t, _ in news_list) if news_list else "（無最新新聞）"
                    ma20_txt = f"{latest_ma20:.2f}" if pd.notna(latest_ma20) else "N/A"
                    rsi_txt = f"{latest_rsi:.2f}" if pd.notna(latest_rsi) else "N/A"

                    style_instruction = {
                        "綜合基本面與消息面": "請平衡整合技術面、本益比/殖利率等基本面與新聞面，給出約 180 字的客觀總評與觀察重點。",
                        "短線技術面操作視角": "請聚焦於均線排列、RSI、KD、MACD 動能與支撐壓力區，撰寫約 180 字的短線技術面重點觀察。",
                        "波段趨勢與風險評估": "請從中長線波段角度切入，重點分析目前位階（對照 52 週高低點）、潛在利空風險與防守點位，約 180 字。",
                    }[ai_style]

                    prompt = f"""
以下是 {stock_id} {display_name} 的最新資訊（資料日期：{latest_date}）：
- 最新收盤價：{latest_close:.2f} {currency}（單日漲跌：{pct_diff:+.2f}%）
- MA5：{df['MA5'].iloc[-1]:.2f} / MA20：{ma20_txt}
- RSI(14)：{rsi_txt} / KD：{df['K'].iloc[-1]:.1f}, {df['D'].iloc[-1]:.1f}
- 本益比：{pe_ratio if pe_ratio else 'N/A'} / 殖利率：{dy_str}
- 52 週最高 / 最低：{high_52w if high_52w else 'N/A'} / {low_52w if low_52w else 'N/A'}

近期相關新聞：
{news_text}

請扮演專業的量化分析師，依照以下風格撰寫繁體中文分析報告：
{style_instruction}
"""
                    ai_response = client.models.generate_content(
                        model="models/gemini-3.1-flash-lite",
                        contents=prompt,
                    )
                    st.session_state["ai_report"] = ai_response.text
                    st.session_state["ai_report_meta"] = f"{stock_id} ({display_name})｜{latest_date}｜視角：{ai_style}"
                except Exception as e:
                    st.error(f"AI 分析發生錯誤：{e}")

        if st.session_state["ai_report"]:
            st.caption(st.session_state["ai_report_meta"])
            st.info(st.session_state["ai_report"])

            download_content = (
                f"標的：{display_name} ({stock_id})\n"
                f"資料日期：{latest_date}\n"
                f"收盤價：{latest_close:.2f} {currency} ({pct_diff:+.2f}%)\n"
                f"MA20：{latest_ma20:.2f}｜RSI(14)：{latest_rsi:.2f}\n"
                f"本益比：{pe_ratio if pe_ratio else 'N/A'}｜殖利率：{dy_str}\n"
                f"分析視角：{ai_style}\n"
                f"{'='*40}\n"
                f"{st.session_state['ai_report']}\n"
            )
            st.download_button(
                label="📥 下載本次觀察報告 (.txt)",
                data=download_content,
                file_name=f"{stock_id}_{latest_date}_AI報告.txt",
                mime="text/plain",
            )


# ==========================================
# 分頁 2：簡易策略回測
# ==========================================
with tab2:
    if df is None:
        st.error(f"找不到代號「{raw_code}」的股價資料，無法進行回測。")
    else:
        st.subheader(f"🧪 {display_name} ({stock_id}) 簡易量化策略回測")
        st.caption("以收盤訊號於次一交易日進出場模擬（未計入手續費與滑價），並與「買進持有 (Buy & Hold)」對照。")

        c_strat, c_bt_period = st.columns(2)
        with c_strat:
            strat_choice = st.selectbox("選擇回測策略", ["MA20 均線突破策略", "RSI 超買超賣策略 (30買 / 70賣)"])
        with c_bt_period:
            bt_period_map = {"近 6 個月": "6mo", "近 1 年": "1y", "近 3 年": "3y"}
            bt_period_label = st.selectbox("回測區間", list(bt_period_map.keys()), index=1)

        _, bt_raw_df, _ = fetch_stock_data(stock_id, bt_period_map[bt_period_label])
        bt_res = run_backtest(bt_raw_df, strat_choice) if bt_raw_df is not None else None

        if bt_res is None:
            st.warning("歷史資料筆數不足，無法進行回測，請嘗試切換較長區間。")
        else:
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("策略累積報酬率", f"{bt_res['strat_ret']:+.2f}%")
            b2.metric("買進持有報酬率", f"{bt_res['bh_ret']:+.2f}%")
            b3.metric("交易勝率 (次數)", f"{bt_res['win_rate']:.1f}% ({bt_res['trades']} 次)")
            b4.metric("策略最大回撤 (MDD)", f"{bt_res['max_dd']:.2f}%")

            bt_df = bt_res["df"]
            bt_dates = bt_df.index.strftime("%Y-%m-%d")
            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(x=bt_dates, y=(bt_df["Strat_Equity"] - 1) * 100, mode="lines", name=strat_choice, line=dict(color="#e74c3c", width=2.2)))
            fig_bt.add_trace(go.Scatter(x=bt_dates, y=(bt_df["BuyHold_Equity"] - 1) * 100, mode="lines", name="買進持有 (Buy & Hold)", line=dict(color="#7f8c8d", width=1.8, dash="dash")))
            fig_bt.update_layout(
                title=f"{stock_id} 累積報酬率走勢對比 (%)",
                height=450,
                hovermode="x unified",
                yaxis_title="累積報酬率 (%)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=10, r=10, t=50, b=10),
            )
            fig_bt.update_xaxes(type="category", nticks=8)
            st.plotly_chart(fig_bt, use_container_width=True)


# ==========================================
# 分頁 3：雙股強弱對比圖
# ==========================================
with tab3:
    st.subheader("⚖️ 雙股相對強弱對比（起點歸零漲跌幅 %）")
    st.caption("可輸入台股對照大盤（如 2330 vs 0050），或跨市場對照美台連動（如 2330 vs TSM、^TWII vs ^SOX）。")

    cc1, cc2, cc3 = st.columns([2, 2, 1.5])
    with cc1:
        comp_a = st.text_input("標的 A", value=raw_code).strip().upper()
    with cc2:
        default_b = "0050" if raw_code != "0050" else "2330"
        comp_b = st.text_input("標的 B", value=default_b).strip().upper()
    with cc3:
        comp_period_map = {"3 個月": "3mo", "6 個月": "6mo", "1 年": "1y", "3 年": "3y"}
        comp_period_label = st.selectbox("對比區間", list(comp_period_map.keys()), index=1)

    if comp_a and comp_b:
        id_a, df_a, _ = fetch_stock_data(comp_a, comp_period_map[comp_period_label])
        id_b, df_b, _ = fetch_stock_data(comp_b, comp_period_map[comp_period_label])

        if df_a is None or df_b is None:
            st.error("其中一檔標的找不到資料，請檢查代號是否正確。")
        else:
            merged = pd.DataFrame({
                id_a: df_a["Close"],
                id_b: df_b["Close"],
            }).sort_index().ffill().dropna()

            if len(merged) < 2:
                st.warning("兩檔標的沒有足夠的重疊交易日資料。")
            else:
                norm_a = (merged[id_a] / merged[id_a].iloc[0] - 1) * 100
                norm_b = (merged[id_b] / merged[id_b].iloc[0] - 1) * 100
                spread = norm_a.iloc[-1] - norm_b.iloc[-1]

                k1, k2, k3 = st.columns(3)
                k1.metric(f"{id_a} 區間漲跌幅", f"{norm_a.iloc[-1]:+.2f}%")
                k2.metric(f"{id_b} 區間漲跌幅", f"{norm_b.iloc[-1]:+.2f}%")
                k3.metric("相對強弱差 (A - B)", f"{spread:+.2f}%")

                m_dates = merged.index.strftime("%Y-%m-%d")
                fig_comp = go.Figure()
                fig_comp.add_trace(go.Scatter(x=m_dates, y=norm_a, mode="lines", name=id_a, line=dict(color="#e74c3c", width=2.2)))
                fig_comp.add_trace(go.Scatter(x=m_dates, y=norm_b, mode="lines", name=id_b, line=dict(color="#3498db", width=2.2)))
                fig_comp.add_hline(y=0, line_dash="dot", line_color="gray", opacity=0.6)
                fig_comp.update_layout(
                    title=f"{id_a} vs {id_b} 相對強弱走勢 (%)",
                    height=460,
                    hovermode="x unified",
                    yaxis_title="累計漲跌幅 (%)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    margin=dict(l=10, r=10, t=50, b=10),
                )
                fig_comp.update_xaxes(type="category", nticks=8)
                st.plotly_chart(fig_comp, use_container_width=True)


# ==========================================
# 分頁 4：多股基本面 × 布林通道預估 × 三大法人 × 當日波動
# ==========================================
with tab4:
    st.subheader("🏢 股票基本面 × 布林通道預估 × 三大法人 × 當日互動波動圖")
    st.caption(f"請在左側邊欄調整多股參數後，點擊「🚀 開始多股分析（分頁 4）」。最後更新時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    tickers_list = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    end_dt = datetime.today() if use_today else datetime.combine(custom_end_date, datetime.min.time())
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")

    if not st.session_state["multi_run_active"] and not auto_refresh:
        st.info("👈 請點選左側邊欄的 **「🚀 開始多股分析（分頁 4）」** 載入多股基本面、布林通道預估、三大法人與盤中波動圖。")
    elif not tickers_list:
        st.warning("請在左側邊欄輸入至少一檔股票代號（以逗號分隔）。")
    else:
        # 1. 多股基本面總表（含維基百科公司性質）
        st.markdown("### 📋 多股基本面總覽（含維基百科公司性質）")
        fundamental_rows = []
        with st.spinner("正在抓取各檔股票基本面與維基百科簡介..."):
            for sym in tickers_list:
                f_info = get_fundamental_info(sym)
                if f_info:
                    fundamental_rows.append(f_info)

        if fundamental_rows:
            st.dataframe(pd.DataFrame(fundamental_rows), use_container_width=True, hide_index=True)
        else:
            st.warning("暫時無法取得基本面資料。")

        st.divider()

        # 2. 逐檔顯示：布林通道預估、當日互動波動圖、三大法人買賣超
        for sym in tickers_list:
            st.markdown(f"## 📌 {sym} 深度分析")

            # --- 歷史布林通道預估圖 ---
            hist_df = download_history_with_retry(sym, start=start_str, end=end_str)
            if hist_df.empty:
                st.error(f"{sym} 查無歷史股價資料，請確認代號與日期區間。")
            else:
                eff_window = min(int(window), len(hist_df))
                hist_df["MA"] = hist_df["Close"].rolling(window=eff_window).mean()
                hist_df["STD"] = hist_df["Close"].rolling(window=eff_window).std()
                hist_df["Upper"] = hist_df["MA"] + 2 * hist_df["STD"]
                hist_df["Lower"] = hist_df["MA"] - 2 * hist_df["STD"]

                last_close = hist_df["Close"].iloc[-1]
                last_ma = hist_df["MA"].iloc[-1]
                last_upper = hist_df["Upper"].iloc[-1]
                last_lower = hist_df["Lower"].iloc[-1]

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("最新收盤價", f"{last_close:.2f}")
                c2.metric(f"布林上軌 (+2σ, {eff_window}日)", f"{last_upper:.2f}" if pd.notna(last_upper) else "資料不足")
                c3.metric(f"中軌均線 ({eff_window}日)", f"{last_ma:.2f}" if pd.notna(last_ma) else "資料不足")
                c4.metric(f"布林下軌 (-2σ, {eff_window}日)", f"{last_lower:.2f}" if pd.notna(last_lower) else "資料不足")

                h_dates = hist_df.index.strftime("%Y-%m-%d")
                fig_bb = make_subplots(
                    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                    row_heights=[0.75, 0.25],
                    subplot_titles=(f"{sym} 歷史走勢與 {eff_window} 日布林通道預估區間", "成交量"),
                )

                if chart_style == "K線圖 (Candlestick)":
                    fig_bb.add_trace(
                        go.Candlestick(
                            x=h_dates,
                            open=hist_df["Open"],
                            high=hist_df["High"],
                            low=hist_df["Low"],
                            close=hist_df["Close"],
                            name="K 線",
                            increasing_line_color="#e74c3c",
                            decreasing_line_color="#2ecc71",
                        ),
                        row=1, col=1,
                    )
                else:
                    fig_bb.add_trace(
                        go.Scatter(x=h_dates, y=hist_df["Close"], mode="lines", name="收盤價", line=dict(color="#1f77b4", width=2)),
                        row=1, col=1,
                    )

                fig_bb.add_trace(go.Scatter(x=h_dates, y=hist_df["MA"], mode="lines", name=f"MA{eff_window}", line=dict(color="#ff7f0e", width=1.6)), row=1, col=1)
                fig_bb.add_trace(go.Scatter(x=h_dates, y=hist_df["Upper"], mode="lines", name="布林上軌 (+2σ)", line=dict(color="#e74c3c", width=1.2, dash="dot")), row=1, col=1)
                fig_bb.add_trace(
                    go.Scatter(
                        x=h_dates, y=hist_df["Lower"], mode="lines", name="布林下軌 (-2σ)",
                        line=dict(color="#2ecc71", width=1.2, dash="dot"),
                        fill="tonexty", fillcolor="rgba(128,128,128,0.08)",
                    ),
                    row=1, col=1,
                )

                v_colors = ["#e74c3c" if c >= o else "#2ecc71" for c, o in zip(hist_df["Close"], hist_df["Open"])]
                fig_bb.add_trace(go.Bar(x=h_dates, y=hist_df["Volume"], name="成交量", marker_color=v_colors, opacity=0.75), row=2, col=1)

                fig_bb.update_layout(
                    height=520,
                    xaxis_rangeslider_visible=False,
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    margin=dict(l=10, r=10, t=50, b=10),
                )
                fig_bb.update_xaxes(type="category", nticks=8)
                st.plotly_chart(fig_bb, use_container_width=True)

            # --- 當日互動波動圖 ＋ 三大法人（左右並排）---
            col_intra, col_inst = st.columns(2)

            with col_intra:
                st.markdown(f"#### ⚡ {sym} 當日互動波動圖")
                intra_df, intra_label = download_intraday_data(sym, interval=intraday_interval)
                if intra_df.empty:
                    st.info(f"{sym}：{intra_label}")
                else:
                    st.caption(intra_label)
                    day_high = float(intra_df["High"].max())
                    day_low = float(intra_df["Low"].min())
                    amplitude = ((day_high - day_low) / day_low * 100) if day_low > 0 else 0.0

                    if amplitude >= amplitude_threshold:
                        st.warning(f"🚨 盤中波動提醒：{sym} 區間振幅達 **{amplitude:.2f}%**（門檻 {amplitude_threshold:.1f}%｜高 {day_high:.2f} / 低 {day_low:.2f}）")
                    else:
                        st.caption(f"區間振幅：{amplitude:.2f}%（高 {day_high:.2f} / 低 {day_low:.2f}）")

                    i_times = intra_df.index.strftime("%m-%d %H:%M")
                    fig_intra = go.Figure()
                    if chart_style == "K線圖 (Candlestick)":
                        fig_intra.add_trace(
                            go.Candlestick(
                                x=i_times,
                                open=intra_df["Open"],
                                high=intra_df["High"],
                                low=intra_df["Low"],
                                close=intra_df["Close"],
                                name="分時 K 線",
                                increasing_line_color="#e74c3c",
                                decreasing_line_color="#2ecc71",
                            )
                        )
                    else:
                        fig_intra.add_trace(
                            go.Scatter(x=i_times, y=intra_df["Close"], mode="lines+markers", name="分時走勢", line=dict(color="#2980b9", width=1.8), marker=dict(size=3))
                        )
                    fig_intra.update_layout(
                        height=380,
                        xaxis_rangeslider_visible=False,
                        hovermode="x unified",
                        margin=dict(l=10, r=10, t=20, b=10),
                    )
                    fig_intra.update_xaxes(type="category", nticks=6)
                    st.plotly_chart(fig_intra, use_container_width=True)

            with col_inst:
                st.markdown(f"#### 🏛️ {sym} 三大法人買賣超（張）")
                inst_df, inst_msg = get_institutional_investors(sym, lookback_days=inst_days)
                st.caption(inst_msg)
                if not inst_df.empty:
                    fig_inst = go.Figure()
                    fig_inst.add_trace(go.Bar(x=inst_df.index, y=inst_df["外資"], name="外資", marker_color="#3498db"))
                    fig_inst.add_trace(go.Bar(x=inst_df.index, y=inst_df["投信"], name="投信", marker_color="#e67e22"))
                    fig_inst.add_trace(go.Bar(x=inst_df.index, y=inst_df["自營商"], name="自營商", marker_color="#9b59b6"))
                    fig_inst.add_trace(go.Scatter(x=inst_df.index, y=inst_df["三大法人合計"], mode="lines+markers", name="合計", line=dict(color="#2c3e50", width=2)))
                    fig_inst.update_layout(
                        barmode="relative",
                        height=380,
                        hovermode="x unified",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                        margin=dict(l=10, r=10, t=35, b=10),
                    )
                    fig_inst.update_xaxes(type="category", nticks=6)
                    st.plotly_chart(fig_inst, use_container_width=True)
                    with st.expander(f"查看 {sym} 三大法人明細表"):
                        st.dataframe(inst_df.sort_index(ascending=False), use_container_width=True)

            st.divider()

# ==========================================
# 盤中自動刷新（放在最後，確保所有畫面都繪製完成再計時重跑）
# ==========================================
if auto_refresh:
    st.sidebar.success(f"⏱️ 自動刷新運作中（每 {int(refresh_interval)} 秒更新一次）")
    time.sleep(int(refresh_interval))
    download_intraday_data.clear()
    st.rerun()
