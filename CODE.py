import os
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from scipy import stats

# ----------------- CONFIG -----------------
st.set_page_config(page_title="HNX30 Dashboard", layout="wide")
OUT_DIR = "hnx30_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- NHẬP FILE ----------
PATH_STOCKS = r"C:\GOI PHAN MEM UNG DUNG CHO TAI CHINH 1\THU THAP DATA\CafeFHNXUpto191125.csv"
PATH_INDEX  = r"C:\GOI PHAN MEM UNG DUNG CHO TAI CHINH 1\THU THAP DATA\CafeF.INDEX.Upto20.11.2025.csv"

# ---------- DS 30 MÃ & GIỚI HẠN THỜI GIAN ----------
HNX30 = [
    "BVS","CAP","CEO","DHT","DP3","DTD","DVM","DXP","HGM","HUT",
    "IDC","IDV","L14","L18","LAS","LHC","MBS","NTP","PLC","PSD",
    "PVB","PVC","PVI","PVS","SHS","SLS","TMB","TNG","VC3","VCS"
]

DATE_START = "2020-01-01"
DATE_END   = "2025-11-18"

# default Rf (can change in sidebar)
rf_annual = 0.0853

# ---------- ĐỌC CSV VÀ LÀM SẠCH TÊN CỘT ----------
def safe_read_csv(path):
    df = pd.read_csv(path)
    # clean header like "<Ticker>" -> "Ticker"
    df.columns = df.columns.str.replace("<","", regex=False).str.replace(">","", regex=False).str.strip()
    return df
# CHUẨN BỊ DỮ LIỆU THÔ
def prepare_raw(df_stocks, df_index):
    #chuyển cột DTYYYYMMDD -> Date
    if "DTYYYYMMDD" in df_stocks.columns:
        df_stocks.loc[:, "Date"] = pd.to_datetime(df_stocks["DTYYYYMMDD"].astype(str), format="%Y%m%d", errors="coerce")
    elif "Date" in df_stocks.columns:
        df_stocks.loc[:, "Date"] = pd.to_datetime(df_stocks["Date"], errors="coerce")
    else:
        raise ValueError("Stock file missing DTYYYYMMDD/Date column")

    if "DTYYYYMMDD" in df_index.columns:
        df_index.loc[:, "Date"] = pd.to_datetime(df_index["DTYYYYMMDD"].astype(str), format="%Y%m%d", errors="coerce")
    elif "Date" in df_index.columns:
        df_index.loc[:, "Date"] = pd.to_datetime(df_index["Date"], errors="coerce")
    else:
        raise ValueError("Index file missing DTYYYYMMDD/Date column")

    # filter index to HNX-INDEX row
    df_index = df_index[df_index["Ticker"] == "HNX-INDEX"].copy()
    # lọc chỉ cổ phiếu HNX30 và HNX-INDEX
    df_stocks = df_stocks[df_stocks["Ticker"].isin(HNX30)].copy()

    # time window
    df_stocks = df_stocks[(df_stocks["Date"] >= DATE_START) & (df_stocks["Date"] <= DATE_END)].copy()
    df_index  = df_index[(df_index["Date"] >= DATE_START) & (df_index["Date"] <= DATE_END)].copy()

    # sort
    df_stocks = df_stocks.sort_values(["Ticker","Date"]).reset_index(drop=True)
    df_index  = df_index.sort_values("Date").reset_index(drop=True)
    return df_stocks, df_index

#Tính lợi nhuận và dữ liệu theo tháng
def compute_returns(df_stocks, df_index, rf_annual):
    # daily simple returns
    df_stocks.loc[:, "Daily_Return"] = df_stocks.groupby("Ticker")["Close"].pct_change()
    df_index.loc[:, "Market_Return"] = df_index["Close"].pct_change()

    # daily log
    df_stocks.loc[:, "Daily_Log"] = np.log1p(df_stocks["Daily_Return"])
    df_index.loc[:, "Market_Log"] = np.log1p(df_index["Market_Return"])

    # daily excess
    rf_daily = rf_annual / 252
    df_stocks.loc[:, "Daily_Excess"] = df_stocks["Daily_Return"] - rf_daily
    df_index.loc[:, "Market_Excess_Daily"] = df_index["Market_Return"] - rf_daily

    # monthly panel via log-sum (compound)
    monthly_list = []
    for tk in HNX30:
        dft = df_stocks[df_stocks["Ticker"] == tk].dropna(subset=["Daily_Log"]).copy()
        if dft.shape[0] < 60: continue
        dft = dft.set_index("Date").sort_index()
        monthly_close = dft["Close"].resample("ME").last()
        monthly_ret = (dft["Daily_Return"].add(1).resample("ME").prod() - 1).rename("Monthly_Return")
        monthly_excess = (dft["Daily_Excess"].add(1).resample("ME").prod() - 1).rename("Monthly_Excess")
        dfm = pd.concat([monthly_ret, monthly_excess, monthly_close], axis=1)
        dfm.columns = ["Monthly_Return", "Monthly_Excess_Return", "Close_MonthEnd"]
        # drop partial last month if too few days
        last_m = dft.index.max().to_period("M")
        days_in_last = dft[dft.index.to_period("M") == last_m].shape[0]
        if days_in_last < 15:
            dfm = dfm[dfm.index.to_period("M") < last_m]
        dfm["Ticker"] = tk
        dfm = dfm.reset_index().rename(columns={"index":"Date"})
        monthly_list.append(dfm)

    df_all_monthly = pd.concat(monthly_list, ignore_index=True)

    # index monthly
    df_index_m = df_index.set_index("Date")
    idx_close = df_index_m["Close"].resample("ME").last()
    idx_ret = idx_close.pct_change().rename("Market_Monthly_Return")
    # or compound from market excess daily if present:
    if "Market_Excess_Daily" in df_index_m.columns:
        market_monthly_excess = (df_index_m["Market_Excess_Daily"].add(1).resample("ME").prod() - 1).rename("Market_Monthly_Excess")
        df_index_monthly = pd.concat([idx_ret, market_monthly_excess], axis=1).reset_index()
    else:
        df_index_monthly = idx_ret.reset_index()

    # merge market monthly to df_all_monthly
    df_all_monthly = df_all_monthly.merge(df_index_monthly, on="Date", how="left")

    # compute monthly risk-free and excess if needed
    rf_monthly = (1 + rf_annual)**(1/12) - 1
    if "Monthly_Excess_Return" not in df_all_monthly.columns:
        df_all_monthly["Monthly_Excess_Return"] = df_all_monthly["Monthly_Return"] - rf_monthly
    if "Market_Monthly_Excess" not in df_all_monthly.columns and "Market_Monthly_Return" in df_all_monthly.columns:
        df_all_monthly["Market_Monthly_Excess"] = df_all_monthly["Market_Monthly_Return"] - rf_monthly

    return df_stocks, df_index, df_all_monthly, df_index_monthly

#Ước lượng CAPM
def estimate_capm(df_all_monthly, min_months=36):
    results = []
    for tk in df_all_monthly["Ticker"].unique():
        sub = df_all_monthly[df_all_monthly["Ticker"] == tk].dropna(subset=["Monthly_Excess_Return","Market_Monthly_Return"])
        N = len(sub)
        if N < min_months: continue
        X = sm.add_constant(sub["Market_Monthly_Excess"].values)
        y = sub["Monthly_Excess_Return"].values
        model = sm.OLS(y, X).fit()
        beta = float(model.params[1])
        alpha = float(model.params[0])
        r2 = float(model.rsquared)
        pval = float(model.pvalues[1]) if len(model.params)>1 else np.nan
        mean_excess = sub["Monthly_Excess_Return"].mean()
        std_excess = sub["Monthly_Excess_Return"].std()
        sharpe = (mean_excess / std_excess * np.sqrt(12)) if std_excess>0 else np.nan
        results.append({
            "Ticker": tk,
            "Beta": beta,
            "Alpha": alpha,
            "R_squared": r2,
            "Beta_pval": pval,
            "Sharpe_annual": sharpe,
            "Mean_Return_Annual": sub["Monthly_Return"].mean()*12,
            "Std_Annual": std_excess * np.sqrt(12),
            "N_months": N
        })
    df_capm = pd.DataFrame(results).sort_values("Beta", ascending=False).reset_index(drop=True)
    return df_capm

# ---------------- LOAD data ----------------
try:
    df_stocks_raw = safe_read_csv(PATH_STOCKS)
    df_index_raw  = safe_read_csv(PATH_INDEX)
except Exception as e:
    st.error(f"Cannot read input files: {e}")
    st.stop()

# prepare & clean
try:
    df_stocks_clean, df_index_clean = prepare_raw(df_stocks_raw, df_index_raw)
except Exception as e:
    st.error(f"Error during prepare_raw: {e}")
    st.stop()

# Sidebar controls
st.sidebar.header("Configuration")
rf_annual = st.sidebar.number_input("Risk-free rate (annual, decimal)", value=float(rf_annual), step=0.001, format="%.4f")
min_months = st.sidebar.slider("Minimum months to estimate Beta", min_value=12, max_value=60, value=36, step=6)
ticker_default = st.sidebar.selectbox("Default ticker for ARIMA/inspection", HNX30, index=HNX30.index("SHS") if "SHS" in HNX30 else 0)

# compute returns and monthly panel
df_stocks_proc, df_index_proc, df_all_monthly, df_index_monthly = compute_returns(df_stocks_clean, df_index_clean, rf_annual)

# save intermediate outputs for inspection
df_stocks_proc.to_csv(os.path.join(OUT_DIR, "df_stocks_processed.csv"), index=False, encoding="utf-8-sig")

# CAPM
df_capm = estimate_capm(df_all_monthly, min_months=min_months)
df_capm.to_csv(os.path.join(OUT_DIR, "HNX30_CAPM_monthly.csv"), index=False, encoding="utf-8-sig")

# ----------------- DASHBOARD TABS -----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "EDA",
    "ARIMA",
    "CAPM & Danh mục Beta",
    "Danh mục đầu tư"
])
# ---------------- TAB 1: EDA & Correlation ----------------
with tab1:

    # Chọn ticker
    ticker_sel = st.multiselect("Chọn mã cổ phiếu", df_stocks_proc["Ticker"].unique(), default=df_stocks_proc["Ticker"].unique()[:5])

    # Lọc dữ liệu clean
    df_daily = df_stocks_proc[df_stocks_proc["Ticker"].isin(ticker_sel)].dropna(subset=["Daily_Return"])
    df_index_daily = df_index_proc.sort_values("Date").dropna(subset=["Close"])
    df_monthly = df_all_monthly[df_all_monthly["Ticker"].isin(ticker_sel)].dropna(subset=["Monthly_Return"])
    # --- Biểu đồ tương tác giá Close so với Index ---
    st.subheader(f"📈 Biến động giá")
    fig_compare = go.Figure()
    # Thêm các mã cổ phiếu vào biểu đồ
    for ticker in ticker_sel:
        df_ticker = df_daily[df_daily["Ticker"] == ticker]
        fig_compare.add_trace(go.Scatter(x=df_ticker["Date"], y=df_ticker["Close"],
                                         mode='lines', name=ticker))

    fig_compare.add_trace(go.Scatter(x=df_index_daily["Date"], y=df_index_daily["Close"],
                                     mode='lines', name='HNX-INDEX', line=dict(dash='dash')))
    fig_compare.update_layout(xaxis_title="Thời gian", yaxis_title="Giá đóng cửa")
    st.plotly_chart(fig_compare, use_container_width=True)
    # --- Monthly Return Line Chart & Cumulative Growth ---
    st.subheader("📊 Lợi suất tháng")

    # Chuyển Date → Period để chuẩn hóa tháng
    df_monthly_fix = df_monthly.copy()
    df_monthly_fix["Month"] = df_monthly_fix["Date"].dt.to_period("M").astype(str)

    fig = go.Figure()

    # --- TÍNH TOÁN TOP 5 TĂNG ---
    df_top = (
        df_monthly_fix.groupby("Ticker")["Monthly_Return"]
        .mean()
        .reset_index()
    )

    df_top5 = df_top.nlargest(5, "Monthly_Return")

    # --- BIỂU ĐỒ CỘT  ---
    st.set_page_config(layout="wide")
    col1, = st.columns(1)

    # Biểu đồ 1: Top 5 cao nhất
    with col1:
        fig1 = go.Figure()
        fig1.add_trace(go.Bar(
            x=df_top5["Ticker"],
            y=df_top5["Monthly_Return"],
            text=df_top5["Monthly_Return"].apply(lambda x: f"{x:.2%}"),
            textposition="outside",

            # 🌟 Gradient màu từ xanh sáng đến xanh đậm
            marker=dict(
                color=df_top5["Monthly_Return"],
                colorscale="Blues",  # Màu gradient từ sáng đến đậm (Xanh Dương)
                showscale=True,  # Hiển thị thanh màu
                colorbar=dict(title="Lợi suất tháng", tickformat=".1%")
            )
        ))
        fig1.update_layout(
            title="Top 5 lợi suất tháng cao nhất",
            yaxis_title="Lợi suất",
            yaxis_tickformat=".1%",
            template="plotly_dark",
            plot_bgcolor = "rgba(0,0,0,0)",
            paper_bgcolor = "rgba(0,0,0,0)"
        )

        st.plotly_chart(fig1, use_container_width=True)



    st.subheader("Thống kê chi tiết lợi suất hàng tháng")

    # Pivot dữ liệu cho từng cổ phiếu
    pivot_monthly = df_all_monthly.pivot(index="Date", columns="Ticker", values="Monthly_Return")
    desc_list = []

    for tk in HNX30:
        if tk in pivot_monthly.columns:
            ser = pivot_monthly[tk].dropna()
            desc_list.append({
                "Ticker": tk,
                "Mean": ser.mean(),
                "Median": ser.median(),
                "Min": ser.min(),
                "Max": ser.max(),
                "Std": ser.std(),
                "Skew": ser.skew(),
                "Kurtosis": ser.kurtosis()
            })

    df_desc = pd.DataFrame(desc_list).sort_values("Mean", ascending=False)
    st.dataframe(df_desc.style.format({
        "Mean": "{:.4%}", "Median": "{:.4%}", "Min": "{:.4%}", "Max": "{:.4%}",
        "Std": "{:.4%}", "Skew": "{:.3f}", "Kurtosis": "{:.3f}"
    }))


# ---------------- TAB 2: ARIMA ----------------
with tab2:
    st.header("ARIMA Forecast - Dự báo lợi suất hàng tháng")

    ticker_arima = st.selectbox("Chọn ticker dự báo:", df_all_monthly["Ticker"].unique(), index=0)
    steps_month = st.number_input("Số tháng dự báo", 1, 12, 1)

    # Lấy series Monthly_Return
    ser_ret = df_all_monthly[df_all_monthly["Ticker"] == ticker_arima].set_index("Date")[
        "Monthly_Return"].dropna()
    st.write(f"**Min/Max Monthly Return:** {ser_ret.min():.4f} / {ser_ret.max():.4f}")

    # Kiểm định ADF
    adf_res = adfuller(ser_ret)
    col_metric1, col_metric2 = st.columns(2)
    col_metric1.metric("ADF p-value", f"{adf_res[1]:.4f}")
    col_metric2.metric("Kết luận", "Stationary" if adf_res[1] < 0.05 else "Non-Stationary")

    try:
        # ARIMA cố định (0,0,1)
        model = ARIMA(ser_ret, order=(0, 0, 1))
        res = model.fit()
        st.write(f"AIC: {res.aic:.2f}, BIC: {res.bic:.2f}")
        # Forecast
        fc = res.get_forecast(steps=steps_month)
        pred = fc.predicted_mean
        conf_int = fc.conf_int()

        # Index cho forecast
        future_idx = [ser_ret.index[-1] + pd.DateOffset(months=i + 1) for i in range(steps_month)]

        # Biểu đồ Forecast + CI
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ser_ret.index, y=ser_ret, mode='lines+markers', name='History'))
        fig.add_trace(go.Scatter(x=future_idx, y=pred, mode='lines+markers', name='Forecast', line=dict(color='red')))
        fig.add_trace(go.Scatter(x=future_idx, y=conf_int.iloc[:, 0], mode='lines', name='Lower CI',
                                 line=dict(color='pink', dash='dash')))
        fig.add_trace(go.Scatter(x=future_idx, y=conf_int.iloc[:, 1], mode='lines', name='Upper CI',
                                 line=dict(color='pink', dash='dash')))
        fig.update_layout(title=f"ARIMA Forecast - {ticker_arima} Monthly Return",
                          xaxis_title="Date", yaxis_title="Monthly Return")
        st.plotly_chart(fig, use_container_width=True)
        lower = conf_int.iloc[0, 0] * 100
        upper = conf_int.iloc[0, 1] * 100
        forecast_val = pred.iloc[0] * 100
        # Forecast tháng đầu
        st.success(f"🔮 Dự báo lợi suất tháng tới: {pred.iloc[0] * 100:.2f}%")
        st.caption(f"Khoảng tin cậy 95%: Từ {lower:.2f}% đến {upper:.2f}%")
    except Exception as e: st.error(f"Lỗi mô hình ARIMA: {e}")
# ---------------- TAB 3: CAPM & Beta ----------------
with tab3:
    st.header("CAPM Analysis & Beta - Danh mục")

    if df_capm.empty:
        st.info("Not enough data to compute CAPM. Decrease min_months.")
    else:
        # Phân loại Beta theo CAPM: Low <0.8, High >1.2, còn lại Medium
        df_capm["Category"] = df_capm["Beta"].apply(
            lambda x: "Low" if x < 0.8 else ("High" if x > 1.2 else "Medium")
        )

        # Hiển thị bảng CAPM
        st.subheader("CAPM Overview")
        st.dataframe(
            df_capm.style.format({
                "Beta": "{:.3f}",
                "Alpha": "{:.4f}",
                "R_squared": "{:.3f}",
                "Sharpe_annual": "{:.3f}",
                "Mean_Return_Annual": "{:.2%}",
                "Std_Annual": "{:.2%}"
            })
        )
        st.subheader("Trực quan hóa hồi quy CAPM")
        ticker_reg = st.selectbox("Select ticker for regression", df_capm["Ticker"].tolist(), index=0)
        sub = df_all_monthly[df_all_monthly["Ticker"] == ticker_reg].dropna(
            subset=["Monthly_Excess_Return", "Market_Monthly_Return"])
        X = sub["Market_Monthly_Return"]
        y = sub["Monthly_Excess_Return"]
        slope, intercept, r_value, p_value, _ = stats.linregress(X, y)

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.regplot(x=X, y=y, line_kws={"color": "red"}, scatter_kws={"alpha": 0.5})
        # --- Thêm chú thích ---
        ax.annotate("Data points: Monthly Excess Returns", xy=(X.mean(), y.mean()),
                    xytext=(0.6, 0.8), textcoords='axes fraction',
                    arrowprops=dict(facecolor='blue', arrowstyle='->', alpha=0.3),
                    fontsize=10)

        ax.annotate(f"Regression line (SML)\nα={intercept:.4f}, β={slope:.2f}\nR²={r_value ** 2:.3f}",
                    xy=(0.05, 0.15), xycoords='axes fraction',
                    bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.3),
                    fontsize=10)

        ax.set_title(f"CAPM Regression - {ticker_reg}\ny={slope:.2f}x + {intercept:.4f}")
        ax.set_xlabel("Market Monthly Return")
        ax.set_ylabel(f"{ticker_reg} Monthly Excess Return")
        st.pyplot(fig)
        # Scatter Beta vs Alpha
        fig_scatter = px.scatter(
            df_capm, x="Beta", y="Alpha", size=df_capm["Sharpe_annual"].abs(),
            color="Category", text="Ticker",
            title="Beta vs Alpha - CAPM Overview",
            color_discrete_map={"Low":"green","Medium":"orange","High":"red"}
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
#-------------------Tab 4----------------
with tab4:
    st.header("Tóm tắt danh mục")
        # Top 10 Beta cao
    st.subheader("Top 10 Beta cao (Rủi ro)")
    st.dataframe(df_capm[df_capm["Category"]=="High"].head(10)[
        ["Ticker","Beta","Alpha","Sharpe_annual","Mean_Return_Annual"]
    ])
        # Biểu đồ cột Top 10 Beta cao
    top10_high = df_capm[df_capm["Category"] == "High"].head(10)
    fig_bar_high = px.bar(
        top10_high, x="Ticker", y="Beta", text="Beta",
        title="Top 10 Beta cao nhất",
        color="Beta", color_continuous_scale="Reds"
    )
    fig_bar_high.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    st.plotly_chart(fig_bar_high, use_container_width=True)
    #Beta thấp
    st.subheader("🛡️ Top 10 Beta thấp (Ổn định)")
    st.dataframe(df_capm[df_capm["Category"]=="Low"].head(10)[
        ["Ticker","Beta","Alpha","Sharpe_annual","Mean_Return_Annual"]
                 ])
    # Biểu đồ cột Top 10 Beta thấp
    top10_low = df_capm[df_capm["Category"] == "Low"].head(10)
    fig_bar_low = px.bar(
        top10_low, x="Ticker", y="Beta", text="Beta",
        title="Top 10 Beta thấp nhất",
        color="Beta", color_continuous_scale="Greens"
    )
    fig_bar_low.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    st.plotly_chart(fig_bar_low, use_container_width=True)


    # Hàm tính Drawdown
    def compute_drawdown(series):
        cum = (1 + series).cumprod()
        peak = cum.cummax()
        drawdown = (cum - peak) / peak
        max_dd = drawdown.min()
        return max_dd, drawdown


    drawdown_list = []
    for tk in df_capm["Ticker"]:
        ser = df_all_monthly[df_all_monthly["Ticker"] == tk]["Monthly_Return"].dropna()
        if len(ser) > 0:
            max_dd, _ = compute_drawdown(ser)
            drawdown_list.append({"Ticker": tk, "Max_Drawdown": max_dd})

    df_dd = pd.DataFrame(drawdown_list).sort_values("Max_Drawdown")
    st.dataframe(df_dd.style.format({"Max_Drawdown": "{:.2%}"}))

    # ==========================
    # 3. DRAWDOWN LOW/HIGH BETA
    # ==========================
    st.subheader("Drawdown tổng hợp - Nhóm Low & High β")

    fig_dd = go.Figure()
    tickers_low = df_capm[df_capm["Category"] == "Low"]["Ticker"]
    tickers_high = df_capm[df_capm["Category"] == "High"]["Ticker"]

    # Low Beta
    if len(tickers_low) > 0:
        panel_low = df_all_monthly[df_all_monthly["Ticker"].isin(tickers_low)].pivot(
            index="Date", columns="Ticker", values="Monthly_Return"
        ).fillna(0)
        cum_low = (1 + panel_low).prod(axis=1)
        peak_low = cum_low.cummax()
        drawdown_low = (cum_low - peak_low) / peak_low
        fig_dd.add_trace(go.Scatter(
            x=drawdown_low.index, y=drawdown_low,
            mode='lines', name="Nhóm Low Beta",
            line=dict(color='green', width=3)
        ))

    # High Beta
    if len(tickers_high) > 0:
        panel_high = df_all_monthly[df_all_monthly["Ticker"].isin(tickers_high)].pivot(
            index="Date", columns="Ticker", values="Monthly_Return"
        ).fillna(0)
        cum_high = (1 + panel_high).prod(axis=1)
        peak_high = cum_high.cummax()
        drawdown_high = (cum_high - peak_high) / peak_high
        fig_dd.add_trace(go.Scatter(
            x=drawdown_high.index, y=drawdown_high,
            mode='lines', name="Nhóm High Beta",
            line=dict(color='red', width=3)
        ))

    fig_dd.update_layout(
        title="Drawdown tổng hợp - Nhóm Low & High Beta",
        xaxis_title="Ngày", yaxis_title="Drawdown",
        yaxis_tickformat=".1%", legend_title="Nhóm Beta"
    )
    st.plotly_chart(fig_dd, use_container_width=True)

    # ===============================================================
    # 4️⃣ --- BỔ SUNG MỚI THEO YÊU CẦU ---
    #     WEALTH GROWTH – NAV DRAWDOWN – HIỆU QUẢ DANH MỤC
    # ===============================================================
    st.markdown("---")
    st.subheader("📌 Phân tích danh mục (Low / High Beta / Index)")
    # Tạo pivot bảng return theo từng mã
    pivot_returns = df_all_monthly.pivot(
        index="Date", columns="Ticker", values="Monthly_Return"
    ).sort_index()

    # Lấy return Index HNX
    pivot_returns["Index (HNX)"] = df_all_monthly.drop_duplicates("Date").set_index("Date")["Market_Monthly_Return"]
    # Tạo danh mục
    safe_stocks = df_capm.sort_values('Beta').head(5)['Ticker'].tolist()
    risky_stocks = df_capm.sort_values('Beta', ascending=False).head(5)['Ticker'].tolist()

    # Danh mục return
    # -------------------------------
    portfolios = pd.DataFrame(index=pivot_returns.index)
    portfolios["Index (HNX)"] = pivot_returns["Index (HNX)"]
    portfolios["Low Beta Portfolio"] = pivot_returns[safe_stocks].mean(axis=1)
    portfolios["High Beta Portfolio"] = pivot_returns[risky_stocks].mean(axis=1)

    nav = (1 + portfolios).cumprod()
    rolling_max = nav.cummax()
    drawdown_nav = (nav / rolling_max) - 1

    p_colors = {
        'Index (HNX)': '#94A3B8',
        'Low Beta Portfolio': '#10B981',
        'High Beta Portfolio': '#EF4444'
    }

    # -------------------------
    # (A) WEALTH GROWTH
    # -------------------------
    st.markdown("### 📈 Tăng trưởng tài sản (Wealth Growth)")

    fig_nav = go.Figure()
    for c in nav.columns:
        fig_nav.add_trace(go.Scatter(
            x=nav.index, y=nav[c], name=c,
            line=dict(color=p_colors[c], width=2.5)
        ))

    st.plotly_chart(fig_nav, use_container_width=True)

    # -------------------------
    # (B) DRAWDOWN NAV
    # -------------------------
    st.markdown("### 📉 Drawdown danh mục")

    fig_dd2 = go.Figure()
    for c in drawdown_nav.columns:
        fig_dd2.add_trace(go.Scatter(
            x=drawdown_nav.index, y=drawdown_nav[c],
            name=c, line=dict(color=p_colors[c], width=2),
            fill='tozeroy', opacity=0.15
        ))

    fig_dd2.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig_dd2, use_container_width=True)


# ---------------- FINAL MESSAGES ----------------
st.sidebar.markdown("---")
st.sidebar.write(f"Outputs saved to: {os.path.abspath(OUT_DIR)}")
st.success("Dashboard ready. Use sidebar to adjust Rf & min_months. Files saved to hnx30_outputs.")
