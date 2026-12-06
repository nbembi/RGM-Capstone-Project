# %% [markdown]
# Converted from rgm_capstone_copy.ipynb


# %%
import io, re, time, zipfile, warnings
from pathlib import Path

import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from dateutil.easter import easter
from pandas.tseries.holiday import USFederalHolidayCalendar

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid")
print("libraries loaded; statsmodels", sm.__version__)


# %%
import sys
print(sys.executable)


# %% [markdown]
# ## Step 1 — Settings
# **What & why:** all the knobs in one place. You can change these later and re-run.
#
# - `TOP_N_SKUS` — how many products we model (more = slower)
# - `MIN_COVERAGE` — a product must appear in at least this share of weeks to be modelled
# - `CHUNK_ROWS` — the movement file is huge, so we read it in pieces of this many rows
# - `WEEK1_START` — Dominick's week 1 starts **Thursday 14-Sep-1989**; every week number maps to a calendar date from this

# %%
CATEGORY = "sdr"                      # sdr = Soft Drinks
BASE = Path("rgm_pricing")
RAW, INTERIM, PROCESSED = BASE/"data"/"raw", BASE/"data"/"interim", BASE/"data"/"processed"
for folder in (RAW, INTERIM, PROCESSED):
    folder.mkdir(parents=True, exist_ok=True)

WEEK1_START   = pd.Timestamp("1989-09-14")
TOP_N_SKUS    = 12
MIN_COVERAGE  = 0.85
CHUNK_ROWS    = 2_000_000
FORCE_REBUILD = False                 # True = ignore cached files and rebuild everything
CHICAGO_LAT, CHICAGO_LON = 41.8781, -87.6298
SEASONAL_PERIOD = 365.25 / 7          # one year measured in weeks (~52.18)
HOLDOUT_WEEKS = 26                    # last 26 weeks kept aside to test the model
GAP_POLICY    = "longest_run"        # "longest_run" = use each SKU's longest unbroken stretch of weeks
                                     # "model_gaps"  = keep all weeks; the UCM treats gap weeks as unobserved
MAX_GAP_FILL  = 3                    # only gaps up to this many weeks are interpolated
MARGIN_VALID_RANGE = (0.5, 90)       # PROFIT (%) outside this range is ignored when deriving unit cost; EDA Module A3 checks whether it truncates promo weeks
                                     # (loss-leader promos can have margins near or below 0: widen to e.g. (-100, 95) and set FORCE_REBUILD = True)
RUN_STABILITY_CHECK   = True         # Step 15: re-fit each SKU on shorter histories to test elasticity stability
RUN_ENDOGENEITY_CHECK = True         # Step 15: control-function (cost-instrument) re-estimate of each elasticity

print("folders ready:", RAW.resolve())


# %%



# %% [markdown]
# ## Step 2 — Load at the raw data
# **What & why:** always look before you clean. Key columns in the movement file:
#
# | column | meaning |
# |---|---|
# | `STORE`, `UPC`, `WEEK` | which store, which product, which week |
# | `MOVE` | units sold |
# | `QTY` | bundle size (a "3 for $1" deal has `QTY=3`) |
# | `PRICE` | price **of the bundle** |
# | `SALE` | promo code: `B` bonus buy, `C` coupon, `S` price reduction, blank = no promo |
# | `PROFIT` | gross margin in **percent** |
# | `OK` | 1 = valid row, 0 = suspect (set by the Kilts Center) |

# %%
move_path = RAW / f"w{CATEGORY}.csv"
upc_path  = RAW / f"upc{CATEGORY}.csv"

print("Movement file (first 5 rows):")
display(pd.read_csv(move_path, nrows=5))

upc_raw = pd.read_csv(upc_path)
upc_raw.columns = [c.strip().lower() for c in upc_raw.columns]
print("\nUPC catalogue (first 5 rows):")
display(upc_raw.head())
print("number of products in catalogue:", upc_raw["upc"].nunique())


# %% [markdown]
# ## Part 1 · Step 4 — Clean and aggregate (bronze → gold)
# **What & why:** the movement file has millions of store-level rows, too big to load at once. We read it **in chunks** and, for each chunk:
#
# 1. **drop invalid rows:** `OK != 1`, no valid price/quantity, or negative units
# 2. **keep genuine zero-sales rows:** a row with a valid price and `MOVE = 0` means "on the shelf, nothing sold". It is **kept** (it adds 0 units but counts as a store carrying the product). Rows with *no price and no sales* are shelf-empty/not-carried rows and are dropped, but **counted separately** so you can see how many there are. Rows with *sales but no valid price* are suspicious and are counted separately too.
# 3. **unit price** = `PRICE / QTY` (so "3 for $3" becomes $1 each); `MOVE` counts individual items (Dominick's manual, Part 4, Remark 2)
# 4. **revenue** = unit price × units; **unit cost** = unit price × (1 − margin/100)
# 5. **promo flag** = `SALE` is B, C or S
# 6. **aggregate to chain level**: sum over stores, giving one row per **UPC × week** (we also keep the sum of listed prices, so a week with zero sales still has a price)

# %%
WANTED = {"store", "upc", "week", "move", "qty", "price", "sale", "profit", "ok"}
PROMO_CODES = {"B", "C", "S"}

cache_tag = "" if tuple(MARGIN_VALID_RANGE) == (0.5, 90) else f"_m{MARGIN_VALID_RANGE[0]}_{MARGIN_VALID_RANGE[1]}"      # a different margin range needs its own cache
gold_file, sw_file, dq_file = INTERIM/f"gold_upc_week_v2{cache_tag}.csv", INTERIM/f"store_weeks{cache_tag}.csv", INTERIM/f"dq_stats_v2{cache_tag}.csv"

use_cache = gold_file.exists() and sw_file.exists() and dq_file.exists() and not FORCE_REBUILD
if use_cache:
    gold_raw = pd.read_csv(gold_file)
    store_weeks = pd.read_csv(sw_file)
    dq = pd.read_csv(dq_file).iloc[0]
    print("loaded cached aggregation (set FORCE_REBUILD=True to recompute)")
else:
    dq = dict(rows_raw=0, dropped_not_ok=0, dropped_no_price_and_no_sales=0, dropped_sales_but_no_valid_price=0,
              dropped_negative_units=0, kept_zero_sales_rows=0, rows_kept=0)
    parts, sw_parts = [], []
    reader = pd.read_csv(move_path, usecols=lambda c: c.strip().lower() in WANTED,
                         chunksize=CHUNK_ROWS, low_memory=False)
    t0 = time.time()
    for i, df in enumerate(reader):
        df.columns = [c.strip().lower() for c in df.columns]
        for c in ["store", "upc", "week", "move", "qty", "price", "profit"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["store", "upc", "week"])
        dq["rows_raw"] += len(df)

        # 1-2. classify every dropped row, keep valid rows (including zero-sales rows)
        ok       = pd.to_numeric(df["ok"], errors="coerce").fillna(0).eq(1)
        price_ok = (df["price"] > 0) & (df["qty"] > 0)
        dq["dropped_not_ok"]                  += int((~ok).sum())
        dq["dropped_no_price_and_no_sales"]   += int((ok & ~price_ok & (df["move"] == 0)).sum())
        dq["dropped_sales_but_no_valid_price"] += int((ok & ~price_ok & (df["move"] > 0)).sum())
        dq["dropped_negative_units"]          += int((ok & price_ok & (df["move"] < 0)).sum())
        df = df[ok & price_ok & (df["move"] >= 0)].copy()
        dq["rows_kept"] += len(df)
        dq["kept_zero_sales_rows"] += int((df["move"] == 0).sum())

        # 3-5. derived columns
        df["upc"] = df["upc"].astype("int64")
        df["unit_price"] = df["price"] / df["qty"]
        df["revenue"]    = df["unit_price"] * df["move"]
        margin_ok        = df["profit"].between(*MARGIN_VALID_RANGE)     # ignore impossible margins (range set in Step 1)
        df["rev_m"]      = df["revenue"].where(margin_ok, 0.0)
        df["cost_rev"]   = (df["revenue"] * (1 - df["profit"] / 100)).where(margin_ok, 0.0)
        df["sale"]       = df["sale"].fillna("").astype(str).str.strip().str.upper()
        df["promo"]      = df["sale"].isin(PROMO_CODES).astype(int)
        df["promo_units"] = df["move"] * df["promo"]
        df["zero"]       = (df["move"] == 0).astype(int)

        # 6. aggregate stores -> one row per UPC x week
        parts.append(df.groupby(["upc", "week"]).agg(
            units=("move", "sum"), revenue=("revenue", "sum"),
            cost_rev=("cost_rev", "sum"), rev_m=("rev_m", "sum"),
            price_sum=("unit_price", "sum"), n_zero=("zero", "sum"),
            n_rows=("store", "size"), n_promo=("promo", "sum"), promo_units=("promo_units", "sum")))
        sw_parts.append(df[["week", "store"]].drop_duplicates())
        print(f"chunk {i+1}: {dq['rows_raw']:,} rows read ({time.time()-t0:.0f}s)", end="\r")

    dq["dropped_other"] = dq["rows_raw"] - dq["rows_kept"] - dq["dropped_not_ok"] - dq["dropped_no_price_and_no_sales"] \
                          - dq["dropped_sales_but_no_valid_price"] - dq["dropped_negative_units"]
    gold_raw = pd.concat(parts).groupby(level=["upc", "week"]).sum().reset_index()
    store_weeks = pd.concat(sw_parts).drop_duplicates().reset_index(drop=True)
    dq = pd.Series(dq)
    gold_raw.to_csv(gold_file, index=False); store_weeks.to_csv(sw_file, index=False); pd.DataFrame([dq]).to_csv(dq_file, index=False)

print("\n--- data quality summary (row level) ---")
print(pd.DataFrame({"rows": dq, "% of raw": (dq / dq["rows_raw"] * 100).round(2)}).to_string())
print(f"\nkept {dq['rows_kept']/dq['rows_raw']:.1%} of rows")
print("How to read this: 'no price and no sales' = product not on the shelf that week (expected, harmless);")
print("'sales but no valid price' = real data errors (should be small); 'zero-sales rows kept' = on shelf, nothing sold.")
print(f"\ngold table: {len(gold_raw):,} rows (UPC x week), {gold_raw['upc'].nunique()} UPCs, weeks {gold_raw['week'].min()}-{gold_raw['week'].max()}")
display(gold_raw.head())


# %% [markdown]
# ## Part 1 · Step 5 — Turn sums into business metrics
# **What & why:** the gold table has totals. We convert them into the quantities a pricing analyst thinks in:
#
# | metric | formula | why |
# |---|---|---|
# | `price` | revenue ÷ units (listed price if nothing sold) | realised average unit price |
# | `margin_pct`, `unit_cost` | from cost and revenue | cost for the optimiser |
# | `promo_store_share` | stores on promo ÷ stores selling | how "promoted" the week was |
# | `n_stores_cat` | stores reporting that week | the chain opens/closes stores over time |
# | **`units_per_store`** | units ÷ stores reporting | **our target** — removes the store-count effect |
# | `distribution` | stores selling the UPC ÷ stores reporting | availability |

# %%
store_weeks.groupby("week").size().rename("n_stores_cat").reset_index()


# %%
stores_per_week = store_weeks.groupby("week").size().rename("n_stores_cat").reset_index()
gold = gold_raw.merge(stores_per_week, on="week", how="left")

gold["list_price"]        = gold["price_sum"] / gold["n_rows"]                        # average listed unit price across stores
gold["price"]             = np.where(gold["units"] > 0, gold["revenue"] / gold["units"], gold["list_price"])   # realised price (listed price if nothing sold)
gold["margin_pct"]        = np.where(gold["rev_m"] > 0, 100 * (1 - gold["cost_rev"] / gold["rev_m"]), np.nan)
gold["promo_store_share"] = gold["n_promo"] / gold["n_rows"]
gold["distribution"]      = gold["n_rows"] / gold["n_stores_cat"]
gold["units_per_store"]   = gold["units"] / gold["n_stores_cat"]
gold["zero_week"]         = gold["units"] == 0

print("UPC-weeks where nothing sold in any store:", int(gold["zero_week"].sum()))
display(gold.head())
display(gold[["price", "margin_pct", "promo_store_share", "distribution", "units_per_store"]].describe().round(2))


# %% [markdown]
# ## Part 1 · Step 6 — Choose the analysis window and the SKUs
# **What & why:**
# 1. **Window:** drop weeks where far fewer stores reported than usual (partial/bad weeks).
# 2. **SKUs:** a time-series model needs a long unbroken history, so keep products present in ≥ `MIN_COVERAGE` of the weeks, then take the top `TOP_N_SKUS` by revenue.
# 3. Add product descriptions (brand, size) from the UPC file.

# %%
# 1. window of weeks with a normal number of reporting stores
median_stores = stores_per_week["n_stores_cat"].median()
good_weeks = stores_per_week.loc[stores_per_week["n_stores_cat"] >= 0.5 * median_stores, "week"]
W0, W1 = int(good_weeks.min()), int(good_weeks.max())
window_weeks = np.arange(W0, W1 + 1)
print(f"median stores per week: {median_stores:.0f}")
print(f"window: week {W0} to {W1} = {WEEK1_START + pd.Timedelta(days=7*(W0-1)):%Y-%m-%d} to {WEEK1_START + pd.Timedelta(days=7*(W1-1)):%Y-%m-%d} ({len(window_weeks)} weeks)")

# 2. product descriptions
upc_meta = upc_raw.copy()
upc_meta["upc"] = pd.to_numeric(upc_meta["upc"], errors="coerce")
upc_meta = upc_meta.dropna(subset=["upc"]).drop_duplicates("upc")
upc_meta["upc"] = upc_meta["upc"].astype("int64")
upc_meta["brand"] = upc_meta["descrip"].astype(str).str.strip().str.split().str[0]

# ---------------------------------------------------------------------------------------------
# Size parser. Handles, for example:
#   "24/12O" "6/12OZ" "4/9.6O"  -> pack x volume with a unit        "24/.33" "6/11.5" -> pack x volume, unit missing
#   "2 LT" ".5 LTR" "24OZ" "300 ML" "1 GAL" "1/2 GAL"              -> single container
#   "24 PAC" "24 PK" "24 EA" "12 CT" "EACH"                         -> a count but no volume
# Every result carries a flag saying how sure the parse is (see size_flag).
# ---------------------------------------------------------------------------------------------
OZ_PER = {"OZ": 1.0, "O": 1.0, "Z": 1.0, "FZ": 1.0, "LT": 33.814, "LTR": 33.814, "L": 33.814, "LITER": 33.814, "LITRE": 33.814,
          "LITE": 33.814, "LITR": 33.814, "LTRE": 33.814, "ML": 1 / 29.5735, "CL": 10 / 29.5735, "GAL": 128.0, "GL": 128.0, "QT": 32.0, "PT": 16.0}
COUNT_UNITS = {"PAC", "PACK", "PK", "PCK", "EA", "EACH", "CT", "CNT", "COUNT", "CAN", "CANS", "BTL", "BTLS", "BOTTLE", "BOTTLES"}
ASSUME_CAN_OZ = 12          # a pack with a count but no volume ("24 PAC") is assumed to be 12-oz cans; set to None to leave it unknown
NUM = r"(\d*\.?\d+)"        # 12   9.6   .33

def volume_to_oz(val, unit):
    """(ounces, flag) for a volume. No unit given: below 3 is taken as litres (.33, .5, 1.5, 2), otherwise as ounces."""
    if unit in OZ_PER:
        return val * OZ_PER[unit], "exact"
    if unit == "":
        return (val * OZ_PER["L"], "assumed litres") if val < 3 else (val, "assumed oz")
    return None, None

def parse_size(raw, descrip=""):
    """Return (pack_count, unit_oz, total_oz, flag)."""
    s = re.sub(r"\s+", "", str(raw).upper()).replace("FLOZ", "OZ")
    s = re.sub(r"(?<=\d)-(?=[\d.])", "/", s)                                     # "6-12OZ" -> "6/12OZ"
    s = re.sub(r"[+,*]", "", s)                                                  # trailing "+" etc.
    s = re.sub(r"(N/R|NR)$", "", s)                                              # "8OZ NR" (no-return) -> "8OZ"
    if s in ("1/2GAL", "1/2GL"):                                              # half gallon
        return 1.0, 64.0, 64.0, "exact"
    m = re.match(rf"^(\d+)[/X]{NUM}([A-Z]*)$", s)                              # pack x volume: 24/12O, 6/12OZ, 4/9.6O, 24/.33, 6/11.5
    if m:
        oz, flag = volume_to_oz(float(m.group(2)), m.group(3))
        if oz is not None:
            pack = float(m.group(1)); return pack, oz, pack * oz, flag
    m = re.match(rf"^{NUM}([A-Z]+)$", s)                                       # one container: 24OZ, 12Z, 2LT, .5LTR, 300ML, 1GAL
    if m and m.group(2) in OZ_PER:
        oz = float(m.group(1)) * OZ_PER[m.group(2)]; return 1.0, oz, oz, "exact"
    m = re.match(r"^(\d+)([A-Z]+)$", s)                                        # count only: 24PAC, 24PK, 24EA, 12CT
    if (m and m.group(2) in COUNT_UNITS) or s in ("EACH", "EA"):
        pack = float(m.group(1)) if m else 1.0
        if ASSUME_CAN_OZ and pack >= 4:
            return pack, float(ASSUME_CAN_OZ), pack * ASSUME_CAN_OZ, f"assumed {ASSUME_CAN_OZ} oz units"
        return pack, np.nan, np.nan, "count only (volume unknown)"
    m = re.match(rf"^{NUM}$", s)                                               # bare number: 12, .5
    if m:
        oz, flag = volume_to_oz(float(m.group(1)), ""); return 1.0, oz, oz, flag
    d = re.sub(r"\s+", "", str(descrip).upper())                               # last resort: a size written inside the description
    m = re.search(rf"(\d+)/{NUM}(OZ|LITE|LTRE|LTR|LT|ML|Z|O|L)", d)
    if m:
        oz = float(m.group(2)) * OZ_PER[m.group(3)]; pack = float(m.group(1)); return pack, oz, pack * oz, "from description"
    m = re.search(rf"{NUM}(OZ|LITE|LTRE|LTR|LT|ML)(?![A-Z])", d)
    if m:
        oz = float(m.group(1)) * OZ_PER[m.group(2)]; return 1.0, oz, oz, "from description"
    return 1.0, np.nan, np.nan, "unparsed"

parsed = pd.DataFrame([parse_size(s, d) for s, d in zip(upc_meta["size"], upc_meta["descrip"])],
                      index=upc_meta.index, columns=["pack_count", "unit_oz_total", "total_oz", "size_flag"])
upc_meta["pack_count"] = parsed["pack_count"]
upc_meta["total_oz"]   = parsed["total_oz"]
upc_meta["unit_oz"]    = upc_meta["total_oz"] / upc_meta["pack_count"]            # ounces per single container
upc_meta["size_flag"]  = parsed["size_flag"]

# --- product line = brand family + diet/regular (descriptions are inconsistent, e.g. "PEPSI COLA" vs "PEPSI-COLA") ---
text = upc_meta["descrip"].astype(str).str.upper()
upc_meta["brand_family"] = np.select([text.str.contains("PEPSI"), text.str.contains("COCA|COKE"), text.str.contains("SEVEN|7UP|7-UP")],
                                     ["PEPSI", "COKE", "SEVENUP"], default=text.str.split().str[0])
upc_meta["is_diet"] = text.str.contains("DIET")
upc_meta["product_line"] = upc_meta["brand_family"] + np.where(upc_meta["is_diet"], "_DIET", "_REG")

# 3. coverage and revenue per UPC, then select
in_window = gold[gold["week"].isin(window_weeks)]
candidates = pd.DataFrame({
    "coverage": in_window.groupby("upc")["week"].nunique() / len(window_weeks),
    "revenue":  in_window.groupby("upc")["revenue"].sum(),
}).join(upc_meta.set_index("upc")[["descrip", "size", "brand", "brand_family", "is_diet", "product_line",
                                       "pack_count", "unit_oz", "total_oz", "size_flag"]])

selected = candidates[candidates["coverage"] >= MIN_COVERAGE].sort_values("revenue", ascending=False).head(TOP_N_SKUS)
selected["revenue_share"] = selected["revenue"] / in_window["revenue"].sum()
print(f"\nselected {len(selected)} SKUs = {selected['revenue_share'].sum():.1%} of category revenue")
display(selected.round(3))


# %% [markdown]
# ### Part 1 · Step 6b — Check the product catalogue (sizes and product lines)
# **What & why:** Part 3 builds its price-pack and price-parity rules from these parsed fields instead of hard-coded UPC codes, so they must be right. Every parse carries a **`size_flag`** saying how sure it is:
#
# | `size_flag` | Meaning |
# |---|---|
# | `exact` | pack count and volume both written with a unit (`24/12O`, `2 LT`, `24OZ`) |
# | `assumed oz` / `assumed litres` | volume written without a unit (`6/11.5`, `24/.33`); below 3 is taken as litres, otherwise ounces |
# | `assumed 12 oz units` | only a count was given (`24 PAC`, `24 PK`, `24 EA`, `12 CT`); assumed to be 12-oz cans (`ASSUME_CAN_OZ`; set to `None` to leave it unknown) |
# | `from description` | the SIZE text was unusable, so a size written in the product description was used |
# | `count only (volume unknown)` | a count but no volume and no safe assumption (`EACH`, `1 EA`, `2 PK`): `total_oz` stays empty |
# | `unparsed` | nothing readable: `total_oz` stays empty |
#
# The first table shows how well the parser covers the **whole catalogue** and lists the size strings it still cannot read, so you can extend it. The second table is the **selected SKUs**, which are the ones that matter for Part 3.

# %%
# self-test on size strings that used to fail (ounces expected)
known = {"24 PAC": 288, "24 EA": 288, "24 PK": 288, "24/12O": 288, "24/.33": 267.8, "6/11.5": 69, "6/.5 L": 101.4, "3 LITE": 101.4,
         "2 LTRE": 67.6, "8OZ NR": 8, ".5 LTR": 16.9, "1.5": 50.7, "20/12O": 240, "6/12OZ": 72, "12 CT": 144, "1LT": 33.8}
bad = {k: parse_size(k)[2] for k, v in known.items() if not abs(parse_size(k)[2] - v) < 0.1}
print("parser self-test:", f"all {len(known)} known cases pass" if not bad else f"FAILED for {bad}")

print("\nParser coverage over the WHOLE catalogue (every UPC in the category file):")
print(upc_meta["size_flag"].value_counts().to_string())
unknown = upc_meta[upc_meta["total_oz"].isna()]
print(f"\nUPCs with no usable volume: {len(unknown)} of {len(upc_meta)}")
if len(unknown):
    print("size strings that could not be turned into ounces (most frequent first):")
    print(unknown["size"].value_counts().head(25).to_string())

catalog = selected.reset_index()[["upc", "descrip", "size", "size_flag", "brand_family", "is_diet", "product_line", "pack_count", "unit_oz", "total_oz"]]
catalog["format"] = catalog["pack_count"].astype(int).astype(str) + " x " + catalog["unit_oz"].round(1).astype(str) + " oz"
print("\nSELECTED SKUs:")
display(catalog)
shaky = catalog[catalog["size_flag"] != "exact"]
print("selected SKUs with a size that is assumed, guessed or unknown:", len(shaky))
if len(shaky):
    print("-> check these against the product descriptions before trusting any price-pack rule built from them:")
    display(shaky[["upc", "descrip", "size", "size_flag", "total_oz"]])
print("sizes that could not be parsed among the selected SKUs:", int(catalog["total_oz"].isna().sum()))
print("\nSKUs per pack format (these become price-parity groups in Part 3):")
print(catalog["format"].value_counts().to_string())
print("\nSKUs per product line:")
print(catalog["product_line"].value_counts().to_string())
catalog.to_csv(PROCESSED / "sku_catalog.csv", index=False)


# %% [markdown]
# ## Part 1 · Step 7 — Download the weather
# **What & why:** Dominick's stores are all around Chicago, and soft-drink demand is weather-sensitive (hot weeks sell more). We download **daily Chicago weather** from the free **Open-Meteo** archive (no API key) for exactly our date range.
#
# Variables: mean/max/min temperature (°F), precipitation (inches), snowfall (inches).
# If the download fails, get the same data from <https://open-meteo.com/en/docs/historical-weather-api> or NOAA and save it as `rgm_pricing/data/raw/chicago_weather_daily.csv` with a `date` column.

# %%
wx_file = RAW / "chicago_weather_daily.csv"
start_date = WEEK1_START + pd.Timedelta(days=7 * (W0 - 1))
end_date   = WEEK1_START + pd.Timedelta(days=7 * (W1 - 1) + 6)

if wx_file.exists() and not FORCE_REBUILD:
    wx_daily = pd.read_csv(wx_file, parse_dates=["date"])
    print("loaded cached weather")
else:
    params = dict(latitude=CHICAGO_LAT, longitude=CHICAGO_LON,
                  start_date=f"{start_date:%Y-%m-%d}", end_date=f"{end_date:%Y-%m-%d}",
                  daily="temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum",
                  temperature_unit="fahrenheit", precipitation_unit="inch", timezone="America/Chicago")
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=180)
    r.raise_for_status()
    wx_daily = pd.DataFrame(r.json()["daily"]).rename(columns={"time": "date"})
    wx_daily["date"] = pd.to_datetime(wx_daily["date"])
    wx_daily.to_csv(wx_file, index=False)

print(wx_daily["date"].min().date(), "->", wx_daily["date"].max().date(), "|", len(wx_daily), "days")
display(wx_daily.head())


# %% [markdown]
# ## Part 1 · Step 8 — Convert daily weather to Dominick's weeks
# **What & why:** sales are weekly (Thursday–Wednesday), so weather must be too. We number each day's week with the same rule as the sales data, then summarise per week.
#
# We also create a **temperature anomaly** = how much warmer/colder the week was than *normal for that time of year*. Why? Temperature is almost the same thing as "season", and the UCM already has a seasonal component. The anomaly isolates the *weather shock* (an unusually hot week in May) so it doesn't fight with the seasonality.

# %%
wx = wx_daily.copy()
wx["week"] = ((wx["date"] - WEEK1_START).dt.days // 7 + 1).astype(int)     # same week numbering as sales
wx["cdd"]  = (wx["temperature_2m_mean"] - 65).clip(lower=0)                # cooling degree days
wx["hdd"]  = (65 - wx["temperature_2m_mean"]).clip(lower=0)                # heating degree days
wx["hot"]  = (wx["temperature_2m_max"] >= 80).astype(int)                  # hot day (>= 80F)


# %%
wx


# %%
weather_wk = wx.groupby("week").agg(
    temp_mean=("temperature_2m_mean", "mean"), temp_max=("temperature_2m_max", "mean"),
    precip=("precipitation_sum", "sum"), snow=("snowfall_sum", "sum"),
    cdd=("cdd", "sum"), hdd=("hdd", "sum"), hot_days=("hot", "sum"),
    first_day=("date", "min")).reset_index()
weather_wk.head()


# %%

# "normal" temperature = smooth annual wave (sin/cos with 1 and 2 cycles per year) fitted by least squares
angle = weather_wk["first_day"].dt.dayofyear.values / 365.25 * 2 * np.pi
design = np.column_stack([np.ones(len(angle)), np.sin(angle), np.cos(angle), np.sin(2*angle), np.cos(2*angle)])
coef = np.linalg.lstsq(design, weather_wk["temp_mean"].values, rcond=None)[0]
weather_wk["temp_normal"] = design @ coef
weather_wk["temp_anom"]   = weather_wk["temp_mean"] - weather_wk["temp_normal"]

fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
ax[0].plot(weather_wk["week"], weather_wk["temp_mean"], label="weekly mean temp")
ax[0].plot(weather_wk["week"], weather_wk["temp_normal"], label="'normal' annual cycle", ls="--")
ax[0].legend(); ax[0].set_ylabel("°F")
ax[1].bar(weather_wk["week"], weather_wk["temp_anom"], color=np.where(weather_wk["temp_anom"] > 0, "tab:red", "tab:blue"))
ax[1].set_ylabel("anomaly (°F)"); ax[1].set_xlabel("Dominick's week")
plt.tight_layout(); plt.show()
display(weather_wk.drop(columns="first_day").head())


# %% [markdown]
# ## Part 1 · Step 9 — Build the SKU × week panel (fill gaps, handle zero sales, fix outliers)
# **What & why:** a time-series model needs **one row per week**. For each selected SKU we:
#
# 1. create the full list of weeks and put the SKU's data on it (weeks absent from the file become empty)
# 2. **price outliers:** if a week's price is below 0.35× or above 2.5× its local median, treat it as a data error → blank it
# 3. **fill short interior gaps** (up to `MAX_GAP_FILL` weeks) by straight-line interpolation. **Zero-sales weeks are not filled:** they are real observations of "nothing sold". The target is left empty for them because log(0) is undefined, and the Kalman filter simply skips empty weeks.
# 4. **gap policy** (`GAP_POLICY` in Step 1): `longest_run` keeps each SKU's longest unbroken stretch; `model_gaps` keeps the whole window and lets the UCM treat missing weeks as unobserved (regressors are filled so the model can run)
#
# We do **not** clip unusual unit sales: a big promo spike is real and is exactly what teaches the model about price.

# %%
stores_wk = stores_per_week.set_index("week")["n_stores_cat"]
panel_parts, qa_rows = [], []

for upc in selected.index:
    g = gold[gold["upc"] == upc].set_index("week").reindex(window_weeks)     # 1. full weekly grid
    g.index.name = "week"
    g["upc"] = upc
    g["n_stores_cat"] = stores_wk.reindex(window_weeks).values
    g["was_missing"] = g["units"].isna()                                    # week absent from the file for this UPC
    g["was_zero"]    = g["units"].eq(0)                                     # week present, nothing sold in any store
    g["units_per_store"] = g["units"] / g["n_stores_cat"]

    # 2. price outliers
    local_median = g["price"].rolling(9, center=True, min_periods=3).median()
    ratio = g["price"] / local_median
    g["price_outlier"] = ((ratio < 0.35) | (ratio > 2.5)).fillna(False)
    g.loc[g["price_outlier"], "price"] = np.nan

    # 3. fill short INTERIOR gaps only (never extrapolate the ends); zero weeks are real observations, so they stay untouched
    for c in ["units_per_store", "price", "promo_store_share", "distribution"]:
        g[c] = g[c].interpolate(limit=MAX_GAP_FILL, limit_area="inside")
    g["margin_pct"] = g["margin_pct"].interpolate(limit=8, limit_area="inside")
    g["margin_pct"] = g["margin_pct"].fillna(g["margin_pct"].median())
    g.loc[g["was_zero"], "units_per_store"] = np.nan                        # nothing sold -> target unobserved (log(0) is undefined)
    g["unit_cost"]  = g["price"] * (1 - g["margin_pct"] / 100)

    # 4. gap policy
    g = g.reset_index()
    observed = g["price"].notna() & (g["units_per_store"].notna() | g["was_zero"])
    if GAP_POLICY == "longest_run":
        g = g[observed]
        breaks = np.r_[0, np.where(np.diff(g["week"].values) != 1)[0] + 1, len(g)]
        start, end = max(zip(breaks[:-1], breaks[1:]), key=lambda se: se[1] - se[0])
        kept = g.iloc[start:end].copy()
    else:
        first, last = np.where(observed)[0][[0, -1]]
        kept = g.iloc[first:last + 1].copy()
        for c in ["price", "promo_store_share", "distribution", "margin_pct"]:     # regressors must be complete; y stays NaN in the gaps
            kept[c] = kept[c].interpolate(limit_direction="both")
        kept["unit_cost"] = kept["price"] * (1 - kept["margin_pct"] / 100)

    qa_rows.append(dict(upc=upc, weeks_in_window=len(window_weeks), weeks_in_series=len(kept),
                        weeks_interpolated=int((kept["was_missing"] & kept["units_per_store"].notna()).sum()),
                        zero_sales_weeks=int(kept["was_zero"].sum()),
                        target_missing_weeks=int(kept["units_per_store"].isna().sum()),
                        price_outliers=int(g["price_outlier"].sum())))
    panel_parts.append(kept)

panel = pd.concat(panel_parts, ignore_index=True)
display(pd.DataFrame(qa_rows).set_index("upc"))
print(f"GAP_POLICY = {GAP_POLICY} | panel: {panel.shape} | NaN in price: {int(panel['price'].isna().sum())} | NaN target weeks: {int(panel['units_per_store'].isna().sum())}")


# %% [markdown]
# ### Part 1 · Step 9b — Why did every SKU keep only 256 weeks? (diagnostic)
# The Step 9 table shows `weeks_kept = 256` out of 399 for **every** SKU. Identical numbers mean a gap that hits the whole category, not one product. This cell lists the missing runs for the focus SKU so you can see exactly which weeks (and dates) are absent. The UCM only uses the **longest unbroken run**, so the weeks after the gap are currently ignored.

# %%
focus_check = int(selected.index[0])
units_check = gold[gold["upc"] == focus_check].set_index("week").reindex(window_weeks)["units"]
missing_weeks = units_check[units_check.isna()].index.values
runs = np.split(missing_weeks, np.where(np.diff(missing_weeks) != 1)[0] + 1)

if len(missing_weeks) == 0:
    print(f"SKU {focus_check}: no missing weeks in the analysis window")
else:
    print(f"SKU {focus_check}: {len(missing_weeks)} missing weeks in {len(runs)} runs")
    for r in runs:
        d0 = WEEK1_START + pd.Timedelta(days=7 * (int(r[0]) - 1))
        d1 = WEEK1_START + pd.Timedelta(days=7 * (int(r[-1]) - 1))
        print(f"  weeks {int(r[0])}-{int(r[-1])}  ({len(r)} weeks)  {d0:%Y-%m-%d} -> {d1:%Y-%m-%d}")
    print("stores reporting around the first gap:")
    display(stores_per_week[stores_per_week["week"].between(missing_weeks.min() - 3, missing_weeks.min() + 3)])


# %% [markdown]
# ### Part 1 · Step 9c — Verify the coverage gap
# Step 9b showed *which* weeks are missing. This step finds out *why*, week by week, for the focus SKU. Every window week outside the modelled series gets one label:
#
# | Label | Meaning | What to do |
# |---|---|---|
# | **absent from the raw file** | no store reported anything that week (a real hole in the data) | nothing can be recovered |
# | **partial week** | very few stores, or most UPCs, reported | probably unreliable, leave out |
# | **usable data, outside the kept stretch** | the SKU has valid data, but it lies outside the longest unbroken stretch that `GAP_POLICY = "longest_run"` keeps | these weeks are **recoverable**: set `GAP_POLICY = "model_gaps"` |
# | **category normal but SKU has no usable row** | our own cleaning removed it (price outlier, filters) | investigate the cleaning rules |
#
# The summary line says how many usable weeks the current policy leaves unused.

# %%
weekly = pd.DataFrame({
    "stores": stores_per_week.set_index("week")["n_stores_cat"].reindex(window_weeks),
    "upcs_reporting": gold.groupby("week")["upc"].nunique().reindex(window_weeks),
    "category_units": gold.groupby("week")["units"].sum().reindex(window_weeks),
})
modelled_weeks = set(panel.loc[panel["upc"] == focus_check, "week"])
sku_weeks = set(gold.loc[gold["upc"] == focus_check, "week"])
weekly["modelled"] = weekly.index.isin(modelled_weeks)
med = weekly[["stores", "upcs_reporting", "category_units"]].median()

weekly["label"] = np.where(weekly["modelled"], "modelled",
    np.where(weekly["stores"].isna(), "absent from the raw file",
    np.where((weekly["stores"] < 0.5 * med["stores"]) | (weekly["upcs_reporting"] < 0.5 * med["upcs_reporting"]), "partial week (few stores/UPCs)",
    np.where(weekly.index.isin(sku_weeks), "usable data, outside the kept stretch",
             "category normal, SKU has no usable row (investigate)"))))

blocks = (weekly["label"] != weekly["label"].shift()).cumsum()
rows = []
for _, grp in weekly[weekly["label"] != "modelled"].groupby(blocks):
    w0, w1 = int(grp.index[0]), int(grp.index[-1])
    rows.append(dict(first_week=w0, last_week=w1, n_weeks=len(grp), label=grp["label"].iloc[0],
                     first_date=(WEEK1_START + pd.Timedelta(days=7 * (w0 - 1))).date(), last_date=(WEEK1_START + pd.Timedelta(days=7 * (w1 - 1))).date(),
                     median_stores=grp["stores"].median(), median_upcs=grp["upcs_reporting"].median()))
gap_report = pd.DataFrame(rows)

print(f"file covers weeks {int(gold['week'].min())}-{int(gold['week'].max())}; analysis window {W0}-{W1}; SKU {focus_check}: {len(modelled_weeks)} of {len(window_weeks)} window weeks modelled")
if len(gap_report):
    display(gap_report)
    usable_left_out = int((weekly["label"] == "usable data, outside the kept stretch").sum())
    print(f"usable weeks left unused by GAP_POLICY='{GAP_POLICY}': {usable_left_out}"
          + ("  -> set GAP_POLICY = 'model_gaps' in Step 1 to use them" if usable_left_out else ""))
    print("weeks truly missing from the file:", int((weekly["label"] == "absent from the raw file").sum()))
else:
    print("no gaps: the full window is modelled")

fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
for a, col, lab in zip(ax, ["stores", "upcs_reporting", "category_units"], ["stores reporting", "UPCs with rows", "category units"]):
    a.plot(weekly.index, weekly[col], lw=1.2); a.set_ylabel(lab)
    a.fill_between(weekly.index, 0, 1, where=~weekly["modelled"].values, transform=a.get_xaxis_transform(), color="red", alpha=.15)
ax[-1].set_xlabel("Dominick's week (red = not modelled)"); plt.tight_layout(); plt.show()


# %% [markdown]
# ### Part 1 · Step 9d — Save run metadata (store count and series span)
# Part 3 converts per-store demand into chain demand using the number of stores. That number is **saved here** (the median over the last 26 weeks of the modelled series) so Part 3 reads the real value from disk instead of guessing.

# %%
import json
modelled_last_week = int(panel["week"].max())
recent = stores_per_week[stores_per_week["week"].between(modelled_last_week - 25, modelled_last_week)]
meta = dict(
    n_stores_recent=int(round(recent["n_stores_cat"].median())),                 # used by Part 3
    n_stores_window_median=int(round(stores_per_week["n_stores_cat"].median())),
    window_first_week=int(W0), window_last_week=int(W1),
    modelled_first_week=int(panel["week"].min()), modelled_last_week=modelled_last_week,
    modelled_last_date=str((WEEK1_START + pd.Timedelta(days=7 * (modelled_last_week - 1))).date()),
    week1_start=str(WEEK1_START.date()), gap_policy=GAP_POLICY, n_skus=int(panel["upc"].nunique()))
with open(PROCESSED / "run_metadata.json", "w") as fh:
    json.dump(meta, fh, indent=2)
print(json.dumps(meta, indent=2))


# %% [markdown]
# ## Part 1 · Step 10 — Feature engineering
# Now we create the variables that explain demand. We do it in small blocks so you can see each one appear.
#
# ### 10a — Target and own price
# - `log_units` = log(units per store) — **target**. Using logs means effects are percentages.
# - `log_price` and `log_price_c` (log price minus the SKU's own average) — in a log-log model **the coefficient on `log_price_c` *is* the price elasticity**.
# - `ref_price` = highest price in the previous 8 weeks (a proxy for the "regular" price); `price_index` = price ÷ ref_price; `discount_depth` = how far below regular price we are.

# %%
panel['upc'].nunique()


# %%
feat = panel.sort_values(["upc", "week"]).reset_index(drop=True).copy()
feat["date"] = WEEK1_START + pd.to_timedelta((feat["week"] - 1) * 7, unit="D")     # week start date

feat["log_units"]   = np.log(feat["units_per_store"])
feat["log_price"]   = np.log(feat["price"])
feat["log_price_c"] = feat["log_price"] - feat.groupby("upc")["log_price"].transform("mean")

feat["ref_price"]      = feat.groupby("upc")["price"].transform(lambda s: s.shift(1).rolling(8, min_periods=4).max())
feat["ref_price"]      = feat["ref_price"].fillna(feat["price"])
feat["price_index"]    = feat["price"] / feat["ref_price"]
feat["log_cost"]       = np.log(feat["unit_cost"])                                   # average acquisition cost (used as an instrument in Step 15)
feat["log_cost_c"]     = feat["log_cost"] - feat.groupby("upc")["log_cost"].transform("mean")
feat["log_cost_lag1"]  = feat.groupby("upc")["log_cost_c"].shift(1)
feat["discount_depth"] = (1 - feat["price_index"]).clip(lower=0)
feat["promo_flag"]     = (feat["promo_store_share"] >= 0.5).astype(int)

display(feat[["upc", "date", "units_per_store", "log_units", "price", "log_price_c", "ref_price", "discount_depth", "promo_flag"]].head(8))


# %% [markdown]
# ### 10b — Cross-price (substitutes)
# **What & why:** if Coke gets cheaper, Pepsi sells less. For each SKU we average the *relative* price of all the **other** selected SKUs that week. A positive coefficient later means "when competitors get cheaper relative to usual, my demand drops" — sign depends on definition, but it captures substitution.

# %%
price_wide = feat.pivot(index="week", columns="upc", values="log_price")        # rows = weeks, columns = SKUs
relative   = (price_wide - price_wide.mean()).fillna(0)                         # price relative to each SKU's own average
n_skus     = relative.shape[1]
others_avg = (relative.sum(axis=1).values[:, None] - relative.values) / max(n_skus - 1, 1)   # mean of the OTHER SKUs
cross = pd.DataFrame(others_avg, index=relative.index, columns=relative.columns).stack().rename("comp_log_price").reset_index()
feat = feat.merge(cross, on=["week", "upc"], how="left")
display(feat[["upc", "week", "log_price_c", "comp_log_price"]].head())


# %% [markdown]
# ### 10c — Lags and calendar
# - **Lags** (units 1, 2, 4 and 52 weeks ago) and rolling means are *not* used by the UCM (it models memory itself) but are what the later machine-learning/deep-learning models need, so we create them now.
# - **Calendar:** week-of-year, month, and sin/cos waves of the year cycle.

# %%
by_sku = feat.groupby("upc")
for lag in (1, 2, 4, 52):
    feat[f"lag_{lag}"] = by_sku["log_units"].shift(lag)
feat["roll_mean_4"]  = by_sku["log_units"].transform(lambda s: s.shift(1).rolling(4).mean())
feat["roll_mean_13"] = by_sku["log_units"].transform(lambda s: s.shift(1).rolling(13).mean())

feat["week_of_year"] = feat["date"].dt.isocalendar().week.astype(int)
feat["month"] = feat["date"].dt.month
for k in (1, 2, 3):
    feat[f"sin_{k}"] = np.sin(2 * np.pi * k * feat["week"] / SEASONAL_PERIOD)
    feat[f"cos_{k}"] = np.cos(2 * np.pi * k * feat["week"] / SEASONAL_PERIOD)
print("created lag, rolling and calendar features")


# %% [markdown]
# ### 10d — Holiday flags
# **What & why:** a week containing July 4th or Memorial Day sells far more soft drinks. We flag any Dominick's week (Thu–Wed) that **contains** the holiday date.

# %%
holidays = USFederalHolidayCalendar().holidays(start="1989-01-01", end="1997-12-31", return_name=True)

name_to_col = {"memorial": "hol_memorial", "independence": "hol_july4", "labor": "hol_labor",
               "thanksgiving": "hol_thanksgiving", "christmas": "hol_christmas", "new year": "hol_newyear"}
holiday_dates = {col: [] for col in name_to_col.values()}
for date, name in holidays.items():
    for key, col in name_to_col.items():
        if key in name.lower():
            holiday_dates[col].append(date)
holiday_dates["hol_easter"] = [pd.Timestamp(easter(y)) for y in range(1989, 1998)]

for col, dates in holiday_dates.items():
    week_numbers = {int((d - WEEK1_START).days // 7 + 1) for d in dates}      # which week number contains each date
    feat[col] = feat["week"].isin(week_numbers).astype(int)

HOL_COLS = list(holiday_dates)
print("weeks flagged per holiday (one SKU):", {c: int(feat.loc[feat['upc'] == feat['upc'].iloc[0], c].sum()) for c in HOL_COLS})


# %% [markdown]
# ### 10e — Attach the weather
# We merge weekly weather on the week number and standardise (z-score) the two weather inputs the UCM will use: the **temperature anomaly** and **precipitation**. Standardising just puts them on a comparable scale, which helps the optimiser converge.

# %%
feat = feat.merge(weather_wk[["week", "temp_mean", "temp_anom", "precip", "snow", "cdd", "hdd", "hot_days"]], on="week", how="left")
feat["temp_anom_z"] = (feat["temp_anom"] - feat["temp_anom"].mean()) / feat["temp_anom"].std()
feat["precip_z"]    = (feat["precip"] - feat["precip"].mean()) / feat["precip"].std()

# model inputs must have no holes
MODEL_INPUTS = ["log_price_c", "comp_log_price", "promo_store_share", "distribution", "temp_anom_z", "precip_z"] + HOL_COLS
feat[MODEL_INPUTS] = feat.groupby("upc")[MODEL_INPUTS].transform(lambda s: s.interpolate(limit_direction="both"))
feat["log_cost_lag1"] = feat["log_cost_lag1"].fillna(feat["log_cost_c"])               # first week has no lag

feat = feat.merge(upc_meta[["upc", "descrip", "brand", "size", "total_oz"]], on="upc", how="left")
feat.to_csv(PROCESSED / "features_sku_week.csv", index=False)
print("feature table:", feat.shape, "| NaNs in model inputs:", int(feat[MODEL_INPUTS].isna().sum().sum()))
display(feat.head())


# %% [markdown]
# ## Part 1 · Step 11 — Explore before modelling (EDA)
# **What & why:** an elasticity can only be learned if price **actually changes**. A SKU priced the same every week tells the model nothing. Check three things per SKU: how much price varies, how often it's on promo, and a quick uncontrolled log-log slope.

# %%
eda = feat.groupby("upc").agg(descrip=("descrip", "first"), avg_price=("price", "mean"),
                              price_variation=("log_price", "std"), promo_weeks_pct=("promo_flag", "mean"),
                              avg_margin_pct=("margin_pct", "mean"), avg_units_per_store=("units_per_store", "mean"))
# quick slope of log_units on log_price_c for each SKU
eda["naive_elasticity"] = [np.polyfit(g.loc[g["log_units"].notna(), "log_price_c"], g["log_units"].dropna(), 1)[0] for _, g in feat.groupby("upc")]
display(eda.round(3))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
eda["price_variation"].plot.barh(ax=ax[0], title="price variation (sd of log price)")
(eda["promo_weeks_pct"] * 100).plot.barh(ax=ax[1], title="% of weeks on promo")
eda["naive_elasticity"].plot.barh(ax=ax[2], title="naive log-log elasticity")
plt.tight_layout(); plt.show()


# %%
# the focus SKU = the highest-revenue selected SKU
focus_upc = int(selected.index[0])
f = feat[feat["upc"] == focus_upc].set_index("date")
print("focus SKU:", focus_upc, "-", f["descrip"].iloc[0])

fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
ax[0].plot(f["units_per_store"]);  ax[0].set_ylabel("units per store")
ax[1].plot(f["price"], color="tab:green", label="price"); ax[1].plot(f["ref_price"], color="grey", ls="--", label="reference price")
ax[1].legend(); ax[1].set_ylabel("$")
ax[2].plot(f["temp_mean"], color="tab:red");  ax[2].set_ylabel("temp °F")
plt.tight_layout(); plt.show()

plt.figure(figsize=(6, 4.5))
plt.scatter(f["log_price_c"], f["log_units"], c=f["promo_flag"], cmap="coolwarm", s=18)
plt.xlabel("log price (centred)"); plt.ylabel("log units per store"); plt.title("price vs demand (red = promo week)")
plt.show()


# %% [markdown]
# ## Part 1 · Step 11b — Deep EDA and the SKU readiness scorecard
# Step 11 asked one question: *does price vary?* Before we trust any UCM elasticity, this step asks the full set of questions a careful analyst would, organised in seven modules. **Every module ends by recording metrics and flags per SKU**, and the last cell turns them into a **scorecard** (`eda_scorecard.csv`) that Part 3 reads.
#
# | Module | Question it answers | What it can change downstream |
# |---|---|---|
# | **A. Data integrity** | Is the weekly grid clean? Where are the holes, zero weeks, store jumps, inconsistent `SALE` codes? | `GAP_POLICY`, which SKUs to drop, whether to trust `promo_store_share` |
# | **B. Demand behaviour** | What do the sales look like: log or not, outliers, season, trend, holidays, weather, a break at the 1994 hole? | number of harmonics, holiday dummies, a step dummy |
# | **C. Price & promo identification** | Where does the price variation come from: **permanent price steps** or **temporary promos**? Are there enough promo events per depth tier? | scalar vs depth bands, whether the elasticity transfers to permanent price changes |
# | **D. Dynamics** | Is there a post-promo dip (stockpiling)? Does a promo fade over several weeks? | a lagged-promo regressor |
# | **E. Cross-SKU** | Do promos run in sync? Do rivals’ promos hurt a SKU? | aggregated vs separate cross-price terms |
# | **F. Regressor diagnostics** | Collinearity (VIF, rank, condition number) and **instrument strength** for the cost-based endogeneity check | which regressors to drop; whether Model D can be trusted |
# | **G. Cross-store variation** | Do stores differ in price (tiers), multi-buy deals, promo timing? *(needs one extra pass over the raw file)* | a store × week panel model |
#
# **Thresholds** below are *heuristics*. Several come from another project’s documentation (26/104-week minimums, VIF 10, instrument F 10) and are not universal. They sit in one dictionary, `EDA_THR`, so you can calibrate them on your own distributions.
#
# **How the price is split.** Dominick’s has one realised price, not a “regular” and a “net” price. We estimate the **regular price** as the 80th percentile of price in a centred 9-week window (robust to short promo dips); a week is a **promo week** when the price is at least 5% below it. This price-based definition is used because the manual warns the `SALE` code is applied inconsistently.

# %%
from scipy import signal, stats

# ---------------- thresholds: HEURISTICS, calibrate on your own data ----------------
EDA_THR = dict(
    min_eff_weeks_hard = 78,     # fewer observed weeks than this -> NOT_READY (about 1.5 years)
    min_eff_weeks      = 104,    # fewer than this -> caution (the Step 15 stability re-fits need >= 104)
    min_obs_per_param  = 8,      # observed weeks per estimated parameter
    min_price_cov      = 0.02,   # price variation (sd/mean) below this = no real variation
    promo_depth        = 0.05,   # a promo week: price >= 5% below the regular price
    min_promo_events   = 8,      # fewer promo events than this = thin
    min_events_per_tier= 5,      # depth bands only if every main tier has this many events
    vif_max            = 10,     # collinearity limits
    cond_max           = 30,
    iv_F_min           = 10,     # weak-instrument rule of thumb
    cost_mirror_corr   = 0.8,    # a derived cost that moves with price is not an instrument
    outlier_z          = 3.5,    # robust z-score for a spike
    outlier_share      = 0.03,   # share of weeks with unexplained spikes that triggers a flag
    level_shift        = 0.15,   # log-points: a level shift at the data hole
    sync_phi           = 0.6,    # promo-calendar correlation between two SKUs
    sale_code_miss     = 0.30,   # share of discount weeks without any SALE code
)
BANDS = {"shallow": (0.05, 0.15), "medium": (0.15, 0.25), "deep": (0.25, 0.40), "very_deep": (0.40, 9.0)}   # carbonated-beverage depth bands
EDA_X_COLS = ["log_price_c", "comp_log_price", "promo_store_share", "distribution"] + HOL_COLS + ["temp_anom_z", "precip_z"]
RUN_STORE_LEVEL_EDA = True      # Module G: one extra pass over the raw file for the selected SKUs (minutes the first time, then cached)

# ---------------- derived fields used by several modules ----------------
eda_df = feat.sort_values(["upc", "week"]).reset_index(drop=True).copy()
eda_df["observed"]     = eda_df["log_units"].notna() & ~eda_df["was_missing"]          # a real observation
eda_df["interpolated"] = eda_df["log_units"].notna() & eda_df["was_missing"]           # filled by interpolation (Step 9)
eda_df["brand_family"] = eda_df["upc"].map(selected["brand_family"])
eda_df["is_hol"]       = eda_df[HOL_COLS].sum(axis=1) > 0

# regular price = 80th percentile of price in a centred 9-week window; promo dip = how far below it
eda_df["reg_price"] = eda_df.groupby("upc")["price"].transform(lambda s: s.rolling(9, center=True, min_periods=5).quantile(0.8))
eda_df["promo_dip"] = (1 - eda_df["price"] / eda_df["reg_price"]).clip(lower=0).fillna(0)
eda_df["promo_wk"]  = eda_df["promo_dip"] >= EDA_THR["promo_depth"]

# ---------------- bookkeeping: metrics and flags per SKU ----------------
eda_metrics = {int(u): {} for u in selected.index}
eda_flags = []
label = {int(u): f"{selected.loc[u, 'descrip'][:20]} {selected.loc[u, 'size']}" for u in selected.index}

def put(u, **kv):
    eda_metrics[int(u)].update(kv)

def flag(u, code, detail=""):
    eda_flags.append(dict(upc=int(u), flag=code, detail=str(detail)))

def promo_runs(flags):
    # (start, end) positions, inclusive, of consecutive True values
    f = np.asarray(flags, dtype=bool)
    if not f.any():
        return []
    edges = np.flatnonzero(np.diff(np.r_[False, f, False].astype(int)))
    return list(zip(edges[::2], edges[1::2] - 1))

print("EDA data:", eda_df.shape, "| observed weeks:", int(eda_df["observed"].sum()), "| interpolated:", int(eda_df["interpolated"].sum()),
      "| promo weeks (price-based):", int(eda_df["promo_wk"].sum()))


# %% [markdown]
# ### Module A — Data integrity and availability
# **A1. Grain checks.** The UCM needs equally spaced weeks. We assert no duplicate UPC-week rows, that week 1 is a Thursday (Dominick’s weeks run Thursday to Wednesday), that consecutive rows are exactly 7 days apart, and we list weeks where the store count jumps by more than 20% (openings, closures, partial weeks).

# %%
dups = int(gold_raw.duplicated(["upc", "week"]).sum())
gap_days = eda_df.groupby("upc")["date"].diff().dt.days.dropna()
print(f"duplicate UPC-week rows in the gold table: {dups}")
print(f"week 1 starts {WEEK1_START:%Y-%m-%d}, a {WEEK1_START.day_name()}" + (" (OK: Dominick's weeks start on a Thursday)" if WEEK1_START.dayofweek == 3 else " -> CHECK against the manual's week-decode table"))
print("days between consecutive panel rows:", gap_days.value_counts().to_dict())
assert dups == 0 and (gap_days % 7 == 0).all(), "grain problem: fix before modelling"

sp = stores_per_week.set_index("week")["n_stores_cat"].reindex(window_weeks)
jump = pd.DataFrame({"stores": sp, "previous": sp.shift(1), "change_%": sp.pct_change() * 100})
jump = jump[jump["change_%"].abs() > 20]
print(f"\nweeks where the number of reporting stores jumps by more than 20%: {len(jump)}")
if len(jump):
    display(jump.round(1).head(15))


# %% [markdown]
# **A2. Availability heatmap.** One row per SKU, one column per week, five states: **observed**, **interpolated** (a short gap filled in Step 9), **zero sales** (on the shelf, nothing sold), **missing** (no data and not filled) and **in the file but outside the modelled series** (usable data that `GAP_POLICY = "longest_run"` discarded). The top strip shows how many stores reported each week, so a hole in the raw file is visible as a drop.

# %%
state = np.zeros((len(selected), len(window_weeks)), dtype=int)
wk_pos = {int(w): i for i, w in enumerate(window_weeks)}
for r, u in enumerate(selected.index):
    for w in set(gold.loc[gold["upc"] == u, "week"]):
        if int(w) in wk_pos:
            state[r, wk_pos[int(w)]] = 4                                     # in the file, outside the series (default)
    g = eda_df[eda_df["upc"] == u]
    for w, ob, ip, zr in zip(g["week"], g["observed"], g["interpolated"], g["was_zero"]):
        if int(w) in wk_pos:
            state[r, wk_pos[int(w)]] = 3 if ob else (1 if ip else (2 if zr else 0))

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
cols = ["#e5e5e5", "#f2a541", "#4c78c9", "#4aa564", "#b9dcb6"]
names = ["missing / unobserved", "interpolated", "zero sales", "observed", "in file, outside modelled series"]
fig, (a0, a1) = plt.subplots(2, 1, figsize=(14, 6.2), sharex=True, gridspec_kw={"height_ratios": [1, 3.2]})
a0.plot(window_weeks, stores_per_week.set_index("week")["n_stores_cat"].reindex(window_weeks).values, lw=1.2); a0.set_ylabel("stores reporting")
a1.imshow(state, aspect="auto", cmap=ListedColormap(cols), vmin=0, vmax=4, extent=[window_weeks[0] - .5, window_weeks[-1] + .5, len(selected) - .5, -.5], interpolation="nearest")
a1.set_yticks(range(len(selected))); a1.set_yticklabels([label[int(u)] for u in selected.index], fontsize=8); a1.set_xlabel("Dominick's week")
a1.legend(handles=[Patch(color=c, label=n) for c, n in zip(cols, names)], loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=5, fontsize=8, frameon=False)
plt.tight_layout(); plt.show()

rows = []
for r, u in enumerate(selected.index):
    s = state[r]; n = len(s)
    usable = np.isin(s, [1, 3])
    runs = promo_runs(usable)
    rec = dict(upc=int(u), eff_weeks=int((s == 3).sum()), pct_interpolated=100 * (s == 1).mean(), pct_zero_sales=100 * (s == 2).mean(),
               pct_outside_series=100 * ((s == 0) | (s == 4)).mean(), longest_run=max([b - a + 1 for a, b in runs], default=0))
    put(u, **{k: v for k, v in rec.items() if k != "upc"})
    if rec["eff_weeks"] < EDA_THR["min_eff_weeks_hard"]:
        flag(u, "DATA_SHORT_HISTORY", f"{rec['eff_weeks']} observed weeks (< {EDA_THR['min_eff_weeks_hard']})")
    elif rec["eff_weeks"] < EDA_THR["min_eff_weeks"]:
        flag(u, "DATA_SHORT_HISTORY_SOFT", f"{rec['eff_weeks']} observed weeks (< {EDA_THR['min_eff_weeks']})")
    if rec["pct_interpolated"] + rec["pct_outside_series"] > 10:
        flag(u, "DATA_GAPS", f"{rec['pct_interpolated']:.1f}% interpolated + {rec['pct_outside_series']:.1f}% missing/outside series")
    rows.append(dict(rec, sku=label[int(u)]))
display(pd.DataFrame(rows).set_index("sku").drop(columns="upc").round(1))


# %% [markdown]
# **A3. Margin and cost sanity.** Part 3 uses the derived unit cost, and Module F uses cost as an instrument, so cost must behave like a cost. We look at the margin range and how often the cost changes. (Dominick’s cost is an *average acquisition cost*, so it should change in steps, not wiggle with every promo.)
#
# **A hidden trap:** Step 4 ignores rows whose `PROFIT` is outside `MARGIN_VALID_RANGE` (default 0.5% to 90%). Deep promos are often sold at or below cost, so those rows can be thrown away *only in promo weeks*, which makes the derived cost look lower in exactly those weeks. We measure the share of each week’s revenue that has a usable margin, in promo and non-promo weeks. A clear gap means the cost series is distorted and the range should be widened.
#
# **A4. `SALE` code against the actual discount.** The manual warns the code is applied inconsistently. For each SKU we measure how often a real price cut has **no** code (the code *undercounts* promotions) and how often a code appears with **no** price cut. If undercounting is large, `promo_store_share` is a weak promo variable and the price-based promo flag should be preferred.

# %%
dlc = eda_df.groupby("upc")["log_cost"].diff()
cost_tbl = pd.DataFrame({
    "median_margin_%": eda_df.groupby("upc")["margin_pct"].median(),
    "margin_min_%": eda_df.groupby("upc")["margin_pct"].min(), "margin_max_%": eda_df.groupby("upc")["margin_pct"].max(),
    "cost_changes_>=2%": (dlc.abs() >= 0.02).groupby(eda_df["upc"]).sum(),
    "weeks_cost_changes_>=2%_%": (dlc.abs() >= 0.02).groupby(eda_df["upc"]).mean() * 100,
    "max_weekly_cost_jump_%": dlc.abs().groupby(eda_df["upc"]).max() * 100}).round(1)
cost_tbl.index = [label[int(u)] for u in cost_tbl.index]
display(cost_tbl)

rows = []
for u, g in eda_df[eda_df["observed"]].groupby("upc"):
    disc = g["promo_wk"]; any_code = g["promo_store_share"] >= 0.1; code = g["promo_store_share"] >= 0.5
    rec = dict(promo_weeks=int(disc.sum()),
               disc_without_code=float((~any_code[disc]).mean()) if disc.any() else np.nan,
               code_without_disc=float((~disc[code]).mean()) if code.any() else np.nan,
               corr_code_vs_depth=float(g["promo_dip"].corr(g["promo_store_share"])))
    put(u, share_disc_without_code=rec["disc_without_code"], corr_code_vs_depth=rec["corr_code_vs_depth"])
    if rec["disc_without_code"] > EDA_THR["sale_code_miss"]:
        flag(u, "DATA_SALE_CODE_UNRELIABLE", f"{rec['disc_without_code']:.0%} of price-cut weeks carry no SALE code")
    rows.append(dict(sku=label[int(u)], **rec))
sale_tbl = pd.DataFrame(rows).set_index("sku")
display(sale_tbl.round(2))
print("overall: share of price-cut weeks with no SALE code = {:.0%} | share of coded weeks with no price cut = {:.0%}".format(
      sale_tbl["disc_without_code"].mean(), sale_tbl["code_without_disc"].mean()))


# %%
mrows = []
for u, g in eda_df[eda_df["observed"]].groupby("upc"):
    vs = (g["rev_m"] / g["revenue"]).clip(upper=1)
    vp, vn = vs[g["promo_wk"]].mean() * 100, vs[~g["promo_wk"]].mean() * 100
    put(u, margin_valid_share_promo=vp, margin_valid_share_other=vn)
    if np.isfinite(vp) and np.isfinite(vn) and vn - vp > 5:
        flag(u, "DATA_MARGIN_TRUNCATED_IN_PROMOS", f"only {vp:.0f}% of promo-week revenue has a usable margin vs {vn:.0f}% in other weeks: derived cost is distorted in promo weeks")
    mrows.append(dict(sku=label[int(u)], usable_margin_share_promo_weeks_pct=vp, usable_margin_share_other_weeks_pct=vn, gap_points=vn - vp))
mtab = pd.DataFrame(mrows).set_index("sku"); display(mtab.round(1))
print(f"median share of revenue with a usable margin: promo weeks {mtab.iloc[:, 0].median():.0f}% vs other weeks {mtab.iloc[:, 1].median():.0f}%" +
      ("  -> promo weeks are being truncated: widen MARGIN_VALID_RANGE (Step 1) and rebuild" if (mtab["gap_points"] > 5).any() else "  -> no truncation problem"))


# %% [markdown]
# ### Module B — Demand behaviour
# **B1. Is the log transform right?** A log model fits when the spread of sales grows in proportion to their level (a slope of about **1** when we plot log sd against log mean over 13-week windows; about 0.5 suggests a square-root transform; about 0 means no transform is needed). We also compare the skewness of units and of log units.

# %%
rows = []
for u, g in eda_df[eda_df["observed"]].groupby("upc"):
    x = g["units_per_store"].reset_index(drop=True)
    m, s = x.rolling(13).mean(), x.rolling(13).std()
    ok = (m > 0) & (s > 0)
    slope = np.polyfit(np.log(m[ok]), np.log(s[ok]), 1)[0] if ok.sum() > 10 else np.nan
    rec = dict(skew_units=float(stats.skew(x)), skew_log_units=float(stats.skew(np.log(x[x > 0]))), mean_sd_slope=float(slope))
    put(u, mv_slope=rec["mean_sd_slope"], skew_units=rec["skew_units"], skew_log=rec["skew_log_units"])
    rows.append(dict(sku=label[int(u)], **rec))
mv = pd.DataFrame(rows).set_index("sku"); display(mv.round(2))
print(f"median mean-sd slope = {mv['mean_sd_slope'].median():.2f} (about 1 supports the log transform) | skew: units {mv['skew_units'].median():.2f} -> log {mv['skew_log_units'].median():.2f}")

gf = eda_df[(eda_df["upc"] == focus_upc) & eda_df["observed"]]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
xf = gf["units_per_store"].reset_index(drop=True)
ax[0].scatter(xf.rolling(13).mean(), xf.rolling(13).std(), s=8); ax[0].set_xlabel("13-week mean"); ax[0].set_ylabel("13-week sd"); ax[0].set_title("spread grows with level")
ax[1].hist(xf, bins=40); ax[1].set_title("units per store: skewed")
ax[2].hist(np.log(xf[xf > 0]), bins=40, color="tab:green"); ax[2].set_title("log units: more symmetric")
plt.tight_layout(); plt.show()


# %% [markdown]
# **B2. Event-aware outliers.** A spike is only suspicious if **nothing explains it**. We compare each week with a centred 13-week rolling median and flag robust z-scores above 3.5, then discard spikes that coincide with a promo week, a SKU promo code, a holiday, or the four weeks after a promo. What is left (**unexplained spikes**) is where a data error is most likely. We do **not** cap spikes: promo spikes are the signal that identifies price response.

# %%
rows, top = [], []
for u, g in eda_df.groupby("upc"):
    y = g["log_units"].where(g["observed"]).reset_index(drop=True)
    med = y.rolling(13, center=True, min_periods=5).median()
    dev = y - med
    sd = dev.abs().median() * 1.4826
    z = dev / sd if sd > 0 else dev * np.nan
    pw = g["promo_wk"].reset_index(drop=True)
    post = pw.astype(int).rolling(4, min_periods=1).max().shift(1).fillna(0).astype(bool)
    explained = pw | post | (g["promo_store_share"].reset_index(drop=True) >= 0.2) | g["is_hol"].reset_index(drop=True)
    spike = z.abs() > EDA_THR["outlier_z"]
    unexpl = spike & ~explained
    n_obs = int(y.notna().sum())
    rec = dict(spikes=int(spike.sum()), explained_by_promo_or_holiday=int((spike & explained).sum()), unexplained=int(unexpl.sum()),
               unexplained_pct=100 * unexpl.sum() / max(n_obs, 1))
    put(u, unexplained_outlier_pct=rec["unexplained_pct"])
    if rec["unexplained_pct"] / 100 > EDA_THR["outlier_share"]:
        flag(u, "DATA_UNEXPLAINED_OUTLIERS", f"{rec['unexplained']} spikes ({rec['unexplained_pct']:.1f}% of weeks) with no promo, holiday or price cut")
    rows.append(dict(sku=label[int(u)], **rec))
    for i in np.flatnonzero(unexpl.to_numpy()):
        top.append(dict(sku=label[int(u)], date=g["date"].iloc[i].date(), units_per_store=g["units_per_store"].iloc[i], robust_z=float(z.iloc[i])))
display(pd.DataFrame(rows).set_index("sku").round(1))
if top:
    print("largest unexplained spikes (check these weeks in the raw data):")
    display(pd.DataFrame(top).reindex(pd.DataFrame(top)["robust_z"].abs().sort_values(ascending=False).index).head(10).round(2))
else:
    print("no unexplained spikes")


# %% [markdown]
#

# %% [markdown]
# **B3. Trend, seasonality, memory.** Per SKU we split log units into a **trend** (centred 52-week average), a **seasonal** part (average by week of the year) and a remainder, and report their *strengths* (Hyndman’s measures: 0 = absent, 1 = dominant). Least-squares fits with 0 to 8 yearly harmonics show **how many harmonics the seasonal shape really needs**: we recommend the number with the lowest **BIC** (the information criterion that penalises extra waves, so noise is not mistaken for season). The periodogram lists the strongest cycle lengths and the ACF of the remainder shows leftover memory.

# %%
def acf(x, nlags=52):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; x = x - x.mean()
    d = (x ** 2).sum()
    return np.array([1.0] + [(x[:-k] * x[k:]).sum() / d for k in range(1, nlags + 1)])

rows, store_focus = [], {}
for u, g in eda_df.groupby("upc"):
    y = g["log_units"].where(g["observed"]).reset_index(drop=True)
    rec = dict(season_strength=np.nan, trend_strength=np.nan, harmonics_bic=np.nan, top_period_weeks=np.nan, acf1=np.nan)
    if y.notna().sum() >= 104:
        yi = y.interpolate(limit_area="inside")
        trend = yi.rolling(53, center=True, min_periods=27).mean()
        detr = yi - trend
        woy = g["week_of_year"].reset_index(drop=True)
        seas = detr.groupby(woy).transform("mean")
        resid = detr - seas
        ok = resid.notna() & seas.notna()
        rec["season_strength"] = max(0.0, 1 - resid[ok].var() / (seas[ok] + resid[ok]).var())
        rec["trend_strength"] = max(0.0, 1 - resid[ok].var() / (trend[ok] + resid[ok]).var())
        tt = g["week"].to_numpy()[ok.to_numpy()]; yy = detr[ok].to_numpy()
        cols_h, bic, nn = [np.ones(len(tt))], [], len(yy)
        rss0 = ((yy - yy.mean()) ** 2).sum(); bic.append(nn * np.log(rss0 / nn) + np.log(nn))        # 0 harmonics: just a constant
        for j in range(1, 9):
            cols_h += [np.sin(2 * np.pi * j * tt / SEASONAL_PERIOD), np.cos(2 * np.pi * j * tt / SEASONAL_PERIOD)]
            Xh = np.column_stack(cols_h); b = np.linalg.lstsq(Xh, yy, rcond=None)[0]
            rss = ((yy - Xh @ b) ** 2).sum(); bic.append(nn * np.log(rss / nn) + (1 + 2 * j) * np.log(nn))
        rec["harmonics_bic"] = int(np.argmin(bic))                                               # number of harmonics with the lowest BIC
        freqs, pxx = signal.periodogram(detr.interpolate(limit_direction="both").to_numpy(), detrend="linear")
        per = 1 / freqs[1:]; pw_ = pxx[1:]; keep = (per >= 8) & (per <= 70)
        rec["top_period_weeks"] = float(per[keep][np.argmax(pw_[keep])]) if keep.any() else np.nan
        a = acf(resid.interpolate(limit_direction="both").to_numpy(), 52)
        rec["acf1"] = float(a[1])
        if int(u) == int(focus_upc):
            store_focus = dict(y=yi, trend=trend, detr=detr, seas=seas, woy=woy, dates=g["date"].reset_index(drop=True), per=per[keep], pw=pw_[keep], acf=a, n=int(ok.sum()))
    put(u, season_strength=rec["season_strength"], trend_strength=rec["trend_strength"], rec_harmonics=rec["harmonics_bic"], acf1=rec["acf1"])
    rows.append(dict(sku=label[int(u)], **rec))
sea = pd.DataFrame(rows).set_index("sku"); display(sea.round(2))
print(f"median recommended harmonics (lowest BIC): {sea['harmonics_bic'].median():.0f}  |  the UCM in Step 12 uses 4  (0 would mean no clear yearly pattern)")

if store_focus:
    s_ = store_focus
    fig, ax = plt.subplots(2, 2, figsize=(14, 7))
    ax[0, 0].plot(s_["dates"], s_["y"], lw=.8, label="log units"); ax[0, 0].plot(s_["dates"], s_["trend"], lw=2, label="52-week trend"); ax[0, 0].legend(); ax[0, 0].set_title("trend")
    prof = s_["detr"].groupby(s_["woy"]).mean(); ax[0, 1].plot(prof.index, prof.values); ax[0, 1].axhline(0, color="k", lw=.5); ax[0, 1].set_title("average seasonal shape by week of year")
    ax[1, 0].plot(s_["per"], s_["pw"]); ax[1, 0].set_xlabel("cycle length (weeks)"); ax[1, 0].set_title("periodogram (peaks = dominant cycles)")
    for v in (52, 26, 17.3, 13): ax[1, 0].axvline(v, color="grey", ls=":", lw=.8)
    ax[1, 1].bar(range(53), s_["acf"], width=.7); ax[1, 1].axhline(1.96 / np.sqrt(s_["n"]), color="r", ls="--", lw=.8); ax[1, 1].axhline(-1.96 / np.sqrt(s_["n"]), color="r", ls="--", lw=.8)
    ax[1, 1].set_title("autocorrelation of the remainder"); ax[1, 1].set_xlabel("lag (weeks)")
    plt.suptitle(f"focus SKU: {label[int(focus_upc)]}"); plt.tight_layout(); plt.show()


# %% [markdown]
# **B4. Level shift at the data hole.** If the category has a hole in the raw file (the weeks flagged “absent from the raw file” in Step 9c), `model_gaps` assumes the series is the *same process* on both sides. We compare the **seasonally adjusted** log sales and the log price in the 26 weeks before and after the hole (Welch t-test). A large, significant shift means a **step dummy** is needed (or the two sides should be modelled separately).

# %%
absent_flags = (weekly["label"] == "absent from the raw file").reindex(window_weeks).fillna(False).to_numpy()
hole_runs = promo_runs(absent_flags)
hole = None
if hole_runs:
    s_, e_ = max(hole_runs, key=lambda r: r[1] - r[0])
    hole = (int(window_weeks[s_]), int(window_weeks[e_]))
    print(f"longest hole in the raw file: weeks {hole[0]}-{hole[1]} ({hole[1]-hole[0]+1} weeks), "
          f"{(WEEK1_START + pd.Timedelta(days=7*(hole[0]-1))):%Y-%m-%d} to {(WEEK1_START + pd.Timedelta(days=7*(hole[1]-1))):%Y-%m-%d}")
else:
    print("no hole in the raw file: nothing to test")

rows = []
if hole:
    for u in selected.index:
        gu = gold[(gold["upc"] == u) & (gold["units"] > 0)].set_index("week").sort_index()
        y = np.log(gu["units_per_store"]); lp = np.log(gu["price"])
        woy = (WEEK1_START + pd.to_timedelta((gu.index.values - 1) * 7, unit="D")).isocalendar().week.to_numpy()
        y_ds = y - y.groupby(woy).transform("mean")
        bef = y_ds[(y_ds.index >= hole[0] - 26) & (y_ds.index < hole[0])]; aft = y_ds[(y_ds.index > hole[1]) & (y_ds.index <= hole[1] + 26)]
        pb = lp[(lp.index >= hole[0] - 26) & (lp.index < hole[0])]; pa = lp[(lp.index > hole[1]) & (lp.index <= hole[1] + 26)]
        if len(bef) >= 10 and len(aft) >= 10:
            t, p = stats.ttest_ind(bef, aft, equal_var=False)
            rec = dict(level_shift_log=float(aft.mean() - bef.mean()), p_value=float(p), price_shift_log=float(pa.mean() - pb.mean()), weeks_before=len(bef), weeks_after=len(aft))
            put(u, level_shift_at_gap=rec["level_shift_log"], level_shift_p=rec["p_value"])
            if abs(rec["level_shift_log"]) > EDA_THR["level_shift"] and rec["p_value"] < 0.01:
                flag(u, "DATA_LEVEL_SHIFT_AT_GAP", f"seasonally adjusted level moves {rec['level_shift_log']:+.2f} log-points across the hole (p={rec['p_value']:.3f})")
            rows.append(dict(sku=label[int(u)], **rec))
    if rows:
        display(pd.DataFrame(rows).set_index("sku").round(3))
        print("level_shift_log is the change in seasonally adjusted log units after the hole; price_shift_log is the change in log price.")
        print("if units shift but price does not, something else changed (distribution, competition, store set): consider a step dummy.")
    else:
        print("not enough weeks on both sides of the hole to test")


# %% [markdown]
# **B5. Holiday event study.** Holidays sit on a seasonal curve, so a plain before/after comparison mistakes the *curvature of the season* for a holiday effect (Christmas looks “high” simply because it is near the seasonal peak). We therefore first remove a 52-week trend and a smooth 4-harmonic seasonal fitted **only on non-holiday, non-promo weeks**, and then compare the holiday week (and the weeks just before and after) with a baseline made from weeks 2 to 6 on either side that are **not** holidays. Result: how much each holiday really matters, over how many **occurrences** (a holiday in a given year; all SKUs share that week, so SKUs do not count as independent evidence), and how much of the lift is **confounded with a promotion** (holiday weeks that were also promo weeks). Holidays with few events or no effect can be dropped from the UCM regressors.

# %%
adj = {}                                            # seasonally adjusted (trend and smooth season removed) log units per SKU
for u, g in eda_df.groupby("upc"):
    yi = g["log_units"].where(g["observed"]).reset_index(drop=True).interpolate(limit_area="inside")
    detr = (yi - yi.rolling(53, center=True, min_periods=27).mean()).to_numpy()
    near_hol = g["is_hol"].astype(int).rolling(3, center=True, min_periods=1).max().astype(bool).to_numpy()
    tt = g["week"].to_numpy()
    Xh = np.column_stack([np.ones(len(tt))] + [fn(2 * np.pi * j * tt / SEASONAL_PERIOD) for j in (1, 2, 3, 4) for fn in (np.sin, np.cos)])
    use = np.isfinite(detr) & ~near_hol & ~g["promo_wk"].to_numpy()
    adj[int(u)] = detr - Xh @ np.linalg.lstsq(Xh[use], detr[use], rcond=None)[0] if use.sum() > 40 else np.full(len(tt), np.nan)

rows = []
for hcol in HOL_COLS:
    eff = {-1: {}, 0: {}, 1: {}}; promo_overlap = []
    for u, g in eda_df.groupby("upc"):
        y = adj[int(u)]; hol = g["is_hol"].to_numpy(); pw = g["promo_wk"].to_numpy(); wk = g["week"].to_numpy()
        for i in np.flatnonzero(g[hcol].to_numpy().astype(bool)):
            nb = [j for j in list(range(i - 6, i - 1)) + list(range(i + 2, i + 7)) if 0 <= j < len(y) and not hol[j] and np.isfinite(y[j])]
            if len(nb) < 4:
                continue
            base = np.mean(y[nb])
            for k in (-1, 0, 1):
                if 0 <= i + k < len(y) and np.isfinite(y[i + k]):
                    eff[k].setdefault(int(wk[i]), []).append(y[i + k] - base)               # grouped by holiday occurrence (its week)
            if np.isfinite(y[i]): promo_overlap.append(bool(pw[i]))
    occ = {k: np.array([np.mean(v) for v in eff[k].values()]) for k in eff}                   # one number per holiday occurrence (all SKUs averaged)
    n0 = len(occ[0])
    rows.append(dict(holiday=hcol.replace("hol_", ""), occurrences=n0,
                     week_before_pct=(np.exp(occ[-1].mean()) - 1) * 100 if len(occ[-1]) else np.nan,
                     holiday_week_pct=(np.exp(occ[0].mean()) - 1) * 100 if n0 else np.nan,
                     week_after_pct=(np.exp(occ[1].mean()) - 1) * 100 if len(occ[1]) else np.nan,
                     t_holiday_week=(occ[0].mean() / (occ[0].std(ddof=1) / np.sqrt(n0))) if n0 > 2 else np.nan,
                     pct_events_also_promo=100 * np.mean(promo_overlap) if promo_overlap else np.nan))
hol_study = pd.DataFrame(rows).set_index("holiday"); display(hol_study.round(1))
fig, ax = plt.subplots(figsize=(10, 3.6)); xx = np.arange(len(hol_study)); w = .27
for k, (c, l) in enumerate([("week_before_pct", "week before"), ("holiday_week_pct", "holiday week"), ("week_after_pct", "week after")]):
    ax.bar(xx + (k - 1) * w, hol_study[c], w, label=l)
ax.axhline(0, color="k", lw=.6); ax.set_xticks(xx); ax.set_xticklabels(hol_study.index); ax.set_ylabel("% change in units vs baseline"); ax.legend(); ax.set_title("average holiday effect across SKUs")
plt.tight_layout(); plt.show()
weak = hol_study[(hol_study["t_holiday_week"].abs() < 2.5) | (hol_study["occurrences"] < 4)].index.tolist()
print("holidays WITHOUT clear evidence (|t| < 2.5 or fewer than 4 occurrences):", weak or "none")
print("(seven holidays are tested at once, so one |t| around 2 is expected by chance; only a larger t with several occurrences counts as clear)")
print("the t-statistic treats each holiday OCCURRENCE as one observation (all SKUs share the same holiday week), so it is much less optimistic than counting SKU-events.")


# %% [markdown]
# **B6. Weather.** After removing each SKU’s average seasonal pattern, how strongly do the temperature **anomaly** and precipitation relate to sales, at lags 0 to 2 weeks? We also show the raw-temperature correlation to illustrate why the anomaly is used: raw temperature mostly re-measures the season.

# %%
rows = []
for u, g in eda_df.groupby("upc"):
    y = g["log_units"].where(g["observed"])
    y_ds = y - y.groupby(g["week_of_year"].to_numpy()).transform("mean")
    d = dict(sku=label[int(u)])
    for lag in (0, 1, 2):
        d[f"corr_anomaly_lag{lag}"] = float(y_ds.corr(g["temp_anom"].shift(lag)))
    d["corr_precip_lag0"] = float(y_ds.corr(g["precip"]))
    d["corr_raw_temp_vs_log_units"] = float(y.corr(g["temp_mean"]))
    hot, cold = g["temp_anom"] > g["temp_anom"].std(), g["temp_anom"] < -g["temp_anom"].std()
    d["hot_vs_cold_week_uplift_pct"] = float((np.exp(y_ds[hot].mean() - y_ds[cold].mean()) - 1) * 100)
    put(u, weather_corr_lag0=d["corr_anomaly_lag0"])
    if max(abs(d["corr_anomaly_lag0"]), abs(d["corr_anomaly_lag1"]), abs(d["corr_anomaly_lag2"])) < 0.1:
        flag(u, "INFO_WEATHER_WEAK", "temperature anomaly explains almost none of the deseasonalised sales")
    rows.append(d)
wx_tbl = pd.DataFrame(rows).set_index("sku"); display(wx_tbl.round(2))
print("median |corr| anomaly lag0: {:.2f} | raw temperature vs log units: {:.2f} (mostly the season)".format(wx_tbl["corr_anomaly_lag0"].abs().median(), wx_tbl["corr_raw_temp_vs_log_units"].abs().median()))


# %% [markdown]
# ### Module C — Price and promo identification (the most important module)
# **C1. Where does the price variation come from?** The UCM learns the elasticity from whatever price moves. But the **MILP will recommend *permanent* price changes**, while most of the variation in a Hi-Lo chain is **temporary promos**. We therefore split the price into:
# - the **regular price** (slow, “permanent”), and the number of persistent **steps** in it (a step = the regular price moves to a new level, by at least 3%, that lasts at least 4 weeks);
# - the **promo dip** (temporary deviation below the regular price).
#
# If a SKU has no permanent steps, its elasticity says how demand reacts to *sales*, not to a shelf-price change, and Part 3 should treat it with caution. We also report the plain price variation (sd/mean), the number of distinct prices, and any **inflation drift** in the regular price (a steadily rising price makes variation look high without giving the model any price *decreases* to learn from).

# %%
def count_steps(lr, bin_=0.03, min_run=4):
    # persistent level changes in a log-price series: quantise to 3% bins, drop runs shorter than 4 weeks, count transitions
    lv = np.round(np.asarray(lr, float) / bin_)
    start = np.flatnonzero(np.r_[True, np.diff(lv) != 0])
    lens = np.diff(np.r_[start, len(lv)])
    vals = lv[start][lens >= min_run]
    if len(vals) < 2:
        return np.array([])
    ch = np.diff(vals)
    return ch[ch != 0] * bin_

rows = []
for u, g in eda_df.groupby("upc"):
    price, reg = g["price"].to_numpy(), g["reg_price"].to_numpy()
    ok = np.isfinite(reg) & np.isfinite(price)
    lp, lr = np.log(price[ok]), np.log(reg[ok])
    steps = count_steps(lr)
    dev = lp - lr
    slope = np.polyfit(np.arange(ok.sum()) / SEASONAL_PERIOD, lr, 1)[0]
    rec = dict(cov_price=price[ok].std() / price[ok].mean(), cov_regular_robust=1.4826 * np.median(np.abs(reg[ok] - np.median(reg[ok]))) / np.median(reg[ok]),
               distinct_prices=int(pd.Series(price[ok]).round(2).nunique()), modal_price_share=float(pd.Series(price[ok]).round(2).value_counts(normalize=True).iloc[0]),
               reg_steps=len(steps), reg_up=int((steps > 0).sum()), reg_down=int((steps < 0).sum()),
               sd_log_regular=float(lr.std()), sd_promo_dip=float(dev.std()), share_var_regular=float(lr.var() / (lr.var() + dev.var())),
               reg_drift_pct_yr=float((np.exp(slope) - 1) * 100))
    put(u, **rec)
    if rec["cov_price"] < EDA_THR["min_price_cov"]:
        flag(u, "ID_LOW_PRICE_VARIATION", f"price sd/mean = {rec['cov_price']:.3f} (< {EDA_THR['min_price_cov']})")
    if rec["reg_steps"] == 0:
        flag(u, "ID_NO_PERMANENT_STEPS", "regular price never moves to a new persistent level: elasticity comes from temporary promos only")
    if rec["reg_down"] == 0 and abs(rec["reg_drift_pct_yr"]) > 5:
        flag(u, "ID_INFLATION_DRIVEN", f"regular price drifts {rec['reg_drift_pct_yr']:+.1f}% a year with no persistent decreases")
    rows.append(dict(sku=label[int(u)], **rec))
c1 = pd.DataFrame(rows).set_index("sku"); display(c1.round(3))
print("SKUs with no persistent regular-price step:", int((c1["reg_steps"] == 0).sum()), "of", len(c1),
      "| median share of price variance that is regular-price (permanent):", f"{c1['share_var_regular'].median():.0%}")

gf = eda_df[eda_df["upc"] == focus_upc]
fig, ax = plt.subplots(1, 2, figsize=(15, 3.8), gridspec_kw={"width_ratios": [2, 1]})
ax[0].plot(gf["date"], gf["price"], lw=.9, label="realised price"); ax[0].plot(gf["date"], gf["reg_price"], lw=2, label="regular price (estimated)")
ax[0].fill_between(gf["date"], gf["price"], gf["reg_price"], where=gf["promo_wk"], color="tab:red", alpha=.3, label="promo weeks (>=5% below regular)")
ax[0].legend(fontsize=8); ax[0].set_title(f"focus SKU: {label[int(focus_upc)]}")
xx = np.arange(len(c1)); ax[1].bar(xx, c1["sd_log_regular"], label="regular price (permanent)"); ax[1].bar(xx, c1["sd_promo_dip"], bottom=c1["sd_log_regular"], label="promo dips (temporary)")
ax[1].set_xticks(xx); ax[1].set_xticklabels(range(1, len(c1) + 1)); ax[1].set_xlabel("SKU (same order as the table)"); ax[1].set_title("sources of price variation (sd of log price)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()


# %% [markdown]
# **C2. Promo anatomy.** For each SKU: how often it is on promo, how long promos last, how deep they go, and **how many separate promo events fall in each depth tier** (using carbonated-beverage depth bands: shallow 5–15%, medium 15–25%, deep 25–40%, very deep 40%+). Depth bands let a model say “a deep promo lifts X, a shallow one Y”, but only if every main tier has enough events (here at least 5). Otherwise a single scalar promo variable is safer.

# %%
rows = []; all_peaks = []
for u, g in eda_df.groupby("upc"):
    pw, dip = g["promo_wk"].to_numpy(), g["promo_dip"].to_numpy()
    runs = promo_runs(pw)
    peaks = np.array([dip[s:e + 1].max() for s, e in runs]); lens = np.array([e - s + 1 for s, e in runs])
    all_peaks += list(peaks)
    tiers = {t: int(((peaks >= lo) & (peaks < hi)).sum()) for t, (lo, hi) in BANDS.items()}
    rec = dict(promo_weeks=int(pw.sum()), pct_weeks_on_promo=100 * pw.mean(), events=len(runs), median_length_wks=float(np.median(lens)) if len(lens) else np.nan,
               median_peak_depth_pct=float(np.median(peaks) * 100) if len(peaks) else np.nan, **{f"events_{t}": c for t, c in tiers.items()})
    bands_ok = all(tiers[t] >= EDA_THR["min_events_per_tier"] for t in ("shallow", "medium", "deep"))
    put(u, promo_pct_weeks=rec["pct_weeks_on_promo"], promo_events=rec["events"], **{f"events_{t}": c for t, c in tiers.items()}, rec_promo_form="depth bands" if bands_ok else "scalar depth")
    if rec["events"] < EDA_THR["min_promo_events"]:
        flag(u, "ID_FEW_PROMO_EVENTS", f"{rec['events']} promo events (< {EDA_THR['min_promo_events']})")
    if not bands_ok:
        flag(u, "INFO_BANDS_THIN", f"fewer than {EDA_THR['min_events_per_tier']} events in at least one of shallow/medium/deep: use a scalar promo variable")
    rows.append(dict(sku=label[int(u)], **rec))
c2 = pd.DataFrame(rows).set_index("sku"); display(c2.round(1))
print("depth bands feasible for", sum(m.get("rec_promo_form") == "depth bands" for m in eda_metrics.values()), "of", len(eda_metrics), "SKUs")

fig, ax = plt.subplots(1, 2, figsize=(14, 3.6))
bottom = np.zeros(len(c2))
for t in BANDS:
    ax[0].bar(range(len(c2)), c2[f"events_{t}"], bottom=bottom, label=t); bottom += c2[f"events_{t}"].to_numpy()
ax[0].axhline(EDA_THR["min_events_per_tier"], color="k", ls=":", lw=.8); ax[0].set_xticks(range(len(c2))); ax[0].set_xticklabels(range(1, len(c2) + 1)); ax[0].legend(fontsize=8); ax[0].set_title("promo events per depth tier (dotted = minimum per tier)")
ax[1].hist(np.array(all_peaks) * 100, bins=30); ax[1].set_xlabel("peak discount of a promo event (%)"); ax[1].set_title("depth of promo events, all SKUs")
plt.tight_layout(); plt.show()


# %% [markdown]
# **C3. Do promos coincide with holidays?** If promos are timed to holidays, the holiday dummy and the promo effect compete for the same weeks and neither is well identified. For every SKU and holiday we compare the share of promo weeks in holiday weeks with that in other weeks and report the correlation (phi).

# %%
rows = []
for u, g in eda_df.groupby("upc"):
    pw = g["promo_wk"].astype(float); best = 0.0
    for h in HOL_COLS:
        if g[h].sum() >= 3:
            phi = pw.corr(g[h].astype(float))
            rows.append(dict(sku=label[int(u)], holiday=h.replace("hol_", ""), p_promo_in_holiday_week=pw[g[h] == 1].mean(), p_promo_otherwise=pw[~g["is_hol"]].mean(), phi=phi))
            if np.isfinite(phi): best = max(best, phi)
    put(u, max_promo_holiday_phi=best)
    if best > 0.4:
        flag(u, "ID_PROMO_HOLIDAY_CONFOUND", f"promo timing correlates {best:.2f} with a holiday")
c3 = pd.DataFrame(rows)
if len(c3):
    piv = c3.pivot_table(index="sku", columns="holiday", values="phi"); display(piv.round(2))
    print("promo-holiday correlation (phi) pooled by holiday:", c3.groupby("holiday")["phi"].mean().round(2).to_dict())


# %% [markdown]
# **C4. Identification budget.** How much information is there per estimated parameter? Model C has up to 13 regressors plus 4 variance parameters (and 10 hidden states soak up information too). We count **observed** weeks (not interpolated, not zero) per parameter.

# %%
rows = []
for u, g in eda_df.groupby("upc"):
    Xc = g.loc[g["observed"], EDA_X_COLS]
    n_reg = int((Xc.std() > 1e-3).sum()); n_par = n_reg + 4
    eff = int(g["observed"].sum())
    put(u, n_regressors=n_reg, n_params=n_par, obs_per_param=eff / n_par)
    if eff / n_par < EDA_THR["min_obs_per_param"]:
        flag(u, "ID_THIN_DATA", f"{eff / n_par:.1f} observed weeks per parameter (< {EDA_THR['min_obs_per_param']})")
    rows.append(dict(sku=label[int(u)], observed_weeks=eff, regressors=n_reg, parameters=n_par, weeks_per_parameter=eff / n_par))
display(pd.DataFrame(rows).set_index("sku").round(1))


# %%



# %% [markdown]
# ### Module D — Dynamics: the post-promo dip and promo fatigue
# Shoppers stockpile during a promo and buy less afterwards. If that is true, promos look better than they are and the UCM’s noise term absorbs the dip. An **event study** measures it directly: for each promo event we take the **baseline** (a rolling median of log units over clean weeks: no promo, no holiday, not within 4 weeks after a promo) and look at the **gap between actual and baseline** in the weeks before, during and after the promo. Averaged over all events, the shape shows:
# - the **lift** during the promo,
# - the **dip** in the weeks after (stockpiling) and how quickly it fades,
# - whether the second or third week of a long promo is weaker (**fatigue**).
#
# If the dip at +1 week is significantly negative and more than about 3%, a **lagged-promo regressor** is justified. (The other project’s document uses a default beverage pull-forward of about 25% with a decay of 0.5 and a 3-week window: treat that as a hypothesis to compare with this chart, not as a result.)

# %%
eda_df["e_base"] = np.nan
eda_df["clean_wk"] = False
ev_rows = []
for u, g in eda_df.groupby("upc"):
    y = g["log_units"].where(g["observed"]); pw = g["promo_wk"]
    post4 = pw.astype(int).rolling(4, min_periods=1).max().shift(1).fillna(0).astype(bool)
    clean = ~pw & ~g["is_hol"] & ~post4
    base = y.where(clean).rolling(17, center=True, min_periods=6).median()
    e = (y - base)
    eda_df.loc[g.index, "e_base"] = e.to_numpy(); eda_df.loc[g.index, "clean_wk"] = clean.to_numpy()
    ev = e.to_numpy()
    for s, t in promo_runs(pw.to_numpy()):
        for j, i in enumerate(range(s, t + 1), start=1):
            ev_rows.append((int(u), f"promo week {min(j, 3)}" + ("+" if j >= 3 else ""), ev[i]))
        for k in range(1, 7):
            if t + k < len(ev): ev_rows.append((int(u), f"post +{k}", ev[t + k]))
        for k in (2, 1):
            if s - k >= 0: ev_rows.append((int(u), f"pre -{k}", ev[s - k]))
ev = pd.DataFrame(ev_rows, columns=["upc", "when", "e"]).dropna()
order = ["pre -2", "pre -1", "promo week 1", "promo week 2", "promo week 3+"] + [f"post +{k}" for k in range(1, 7)]
per = ev.groupby(["upc", "when"])["e"].mean().unstack().reindex(columns=order)               # one average per SKU first, so SKUs (not events) are the units
agg = pd.DataFrame({"mean": per.mean(), "se": per.std() / np.sqrt(per.count()), "skus": per.count(), "events": ev.groupby("when")["e"].count().reindex(order)})
agg["effect_%"] = (np.exp(agg["mean"]) - 1) * 100; agg["t"] = agg["mean"] / agg["se"]
display(agg[["skus", "events", "effect_%", "t"]].round(2))
print("t-statistics use one average per SKU (events inside a SKU are averaged first), which is more conservative than treating every event as independent.")

fig, ax = plt.subplots(figsize=(11, 3.8))
ax.bar(range(len(agg)), agg["effect_%"], yerr=1.96 * agg["se"] * 100, color=["#888"] * 2 + ["tab:green"] * 3 + ["tab:red"] * 6, capsize=3)
ax.axhline(0, color="k", lw=.7); ax.set_xticks(range(len(agg))); ax.set_xticklabels(order, rotation=30); ax.set_ylabel("% vs clean baseline"); ax.set_title("event study around promos (all SKUs, 95% bands)")
plt.tight_layout(); plt.show()

rows = []
for u, d in ev.groupby("upc"):
    k1 = d.loc[d["when"] == "post +1", "e"]; k2 = d.loc[d["when"] == "post +2", "e"]
    rec = dict(sku=label[u], events=int(k1.count()), post_1_pct=(np.exp(k1.mean()) - 1) * 100, post_2_pct=(np.exp(k2.mean()) - 1) * 100)
    put(u, post_promo_k1_pct=rec["post_1_pct"], post_promo_k2_pct=rec["post_2_pct"])
    if rec["events"] >= 5 and (k1.mean() + k2.mean()) / 2 < -0.05:
        flag(u, "DYN_POST_PROMO_DIP", f"sales run {rec['post_1_pct']:.1f}% / {rec['post_2_pct']:.1f}% below baseline in the 2 weeks after a promo")
    rows.append(rec)
dip_tbl = pd.DataFrame(rows).set_index("sku"); display(dip_tbl.round(1))
k1p = agg.loc["post +1"]
rec_lag = bool(k1p["t"] < -2 and k1p["effect_%"] < -3)
print(f"pooled dip one week after a promo: {k1p['effect_%']:.1f}% (t = {k1p['t']:.1f})  ->  lagged-promo regressor " + ("RECOMMENDED" if rec_lag else "not clearly needed"))
print("promo fatigue: week 1 = {:.1f}%, week 2 = {:.1f}%, week 3+ = {:.1f}% above baseline".format(*[agg.loc[k, 'effect_%'] for k in ("promo week 1", "promo week 2", "promo week 3+")]))


# %% [markdown]
# ### Module E — Cross-SKU effects
# **E1. Are promos synchronised?** If two SKUs always promote in the same weeks, the model cannot tell “my promo lifted me” from “their promo hurt me”, and a cross-price effect for that pair cannot be identified separately. The heatmap shows the correlation (phi coefficient) between SKUs’ promo calendars; the histogram shows how much of the category is on promo in a typical week.

# %%
pm = eda_df.pivot(index="week", columns="upc", values="promo_wk").fillna(False).astype(float)
fam = eda_df.drop_duplicates("upc").set_index("upc")["brand_family"]
ordr = sorted(pm.columns, key=lambda c: (fam[c], c))
phi = pm[ordr].corr()
fig, ax = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.3, 1]})
im = ax[0].imshow(phi.values, vmin=-0.3, vmax=1, cmap="viridis"); ax[0].set_xticks(range(len(ordr))); ax[0].set_yticks(range(len(ordr)))
ax[0].set_xticklabels([label[int(c)] for c in ordr], rotation=90, fontsize=7); ax[0].set_yticklabels([label[int(c)] for c in ordr], fontsize=7); plt.colorbar(im, ax=ax[0], fraction=.046)
ax[0].set_title("promo-calendar correlation (phi) between SKUs")
cat_int = pm.mean(axis=1); ax[1].hist(cat_int * 100, bins=20); ax[1].set_xlabel("% of selected SKUs on promo in a week"); ax[1].set_title(f"category promo intensity (average {cat_int.mean():.0%})")
plt.tight_layout(); plt.show()

pairs = []
for i, a in enumerate(ordr):
    for b in ordr[i + 1:]:
        pairs.append((phi.loc[a, b], label[int(a)], label[int(b)], "same brand" if fam[a] == fam[b] else "different brands"))
pairs = pd.DataFrame(pairs, columns=["phi", "SKU A", "SKU B", "relation"]).sort_values("phi", ascending=False)
print("most synchronised pairs:"); display(pairs.head(8).round(2))
for u in pm.columns:
    others = phi.loc[u].drop(u)
    put(u, max_promo_sync=float(others.max()))
    if others.max() > EDA_THR["sync_phi"]:
        flag(u, "COL_PROMO_SYNC", f"promo calendar correlates {others.max():.2f} with {label[int(others.idxmax())]}")
print("share of the selected SKUs on promo in a typical week: {:.0%}; weeks with at least half of them on promo: {:.0%}".format(cat_int.mean(), (cat_int >= 0.5).mean()))


# %% [markdown]
# **E2. Do rivals’ promos hurt a SKU?** For every SKU we take only its **clean** weeks (itself not on promo, no holiday, not just after a promo) and compare its gap to baseline when (a) a **rival-brand** SKU is on a deep promo (15% or more) and (b) a **same-brand** SKU is, against weeks when nobody is on a deep promo. A negative gap is substitution (rival) or cannibalisation (same brand). The size and t-statistic say whether a cross-price term is even **detectable**, and whether to model same-brand and rival effects separately.

# %%
E = eda_df.pivot(index="week", columns="upc", values="e_base")
clean_p = eda_df.pivot(index="week", columns="upc", values="clean_wk").fillna(False).astype(bool)
deep = eda_df.assign(deep=eda_df["promo_dip"] >= 0.15).pivot(index="week", columns="upc", values="deep").fillna(False).astype(bool)
rows = []
for u in E.columns:
    same = [c for c in deep.columns if c != u and fam[c] == fam[u]]; riv = [c for c in deep.columns if fam[c] != fam[u]]
    s_on = deep[same].any(axis=1) if same else pd.Series(False, index=deep.index); r_on = deep[riv].any(axis=1) if riv else pd.Series(False, index=deep.index)
    own = E[u].where(clean_p[u])
    base = own[~s_on & ~r_on].dropna(); rv = own[r_on & ~s_on].dropna(); sm_ = own[s_on & ~r_on].dropna()
    rec = dict(sku=label[int(u)], baseline_weeks=len(base), rival_promo_weeks=len(rv), same_brand_promo_weeks=len(sm_))
    for nm, grp in (("rival", rv), ("same_brand", sm_)):
        if len(grp) >= 5 and len(base) >= 5:
            t, p = stats.ttest_ind(grp, base, equal_var=False); rec[f"{nm}_effect_pct"] = (np.exp(grp.mean() - base.mean()) - 1) * 100; rec[f"{nm}_t"] = float(t)
        else:
            rec[f"{nm}_effect_pct"], rec[f"{nm}_t"] = np.nan, np.nan
    put(u, cross_rival_pct=rec["rival_effect_pct"], cross_rival_t=rec["rival_t"], cross_same_pct=rec["same_brand_effect_pct"], cross_same_t=rec["same_brand_t"])
    rows.append(rec)
cx = pd.DataFrame(rows).set_index("sku"); display(cx.round(2))
det_r = int((cx["rival_t"] < -2).sum()); det_s = int((cx["same_brand_t"] < -2).sum())
print(f"SKUs where a rival-brand promo clearly hurts (t < -2): {det_r} of {len(cx)} | same-brand cannibalisation clearly visible: {det_s} of {len(cx)}")
for u in E.columns:
    m = eda_metrics[int(u)]
    if not (m.get("cross_rival_t", np.nan) < -1.5 or m.get("cross_same_t", np.nan) < -1.5):
        flag(u, "INFO_CROSS_NOT_DETECTABLE", "no clear sales dip when other SKUs are on deep promo: a cross-price term will be hard to estimate")
fig, ax = plt.subplots(figsize=(9, 3.4)); xx = np.arange(len(cx)); ax.bar(xx - .2, cx["rival_effect_pct"], .4, label="rival brand on deep promo"); ax.bar(xx + .2, cx["same_brand_effect_pct"], .4, label="same brand on deep promo")
ax.axhline(0, color="k", lw=.6); ax.set_xticks(xx); ax.set_xticklabels(range(1, len(cx) + 1)); ax.set_ylabel("% vs baseline"); ax.legend(fontsize=8); ax.set_title("own sales when another SKU is on deep promo (clean weeks)")
plt.tight_layout(); plt.show()


# %% [markdown]
# ### Module F — Regressor diagnostics before the UCM
# **F1. Correlations between regressors.** For each SKU we correlate the exact regressor set the UCM will use, then average over SKUs. Pairs with |r| above 0.6 are listed: their separate effects are hard to tell apart.

# %%
corrs = []
for u, g in eda_df[eda_df["observed"]].groupby("upc"):
    Xg = g[EDA_X_COLS].loc[:, g[EDA_X_COLS].std() > 1e-3]
    corrs.append(Xg.corr().reindex(index=EDA_X_COLS, columns=EDA_X_COLS))
avg_corr = sum(c.fillna(0) for c in corrs) / len(corrs)
fig, ax = plt.subplots(figsize=(8.5, 6.5))
im = ax.imshow(avg_corr.values, vmin=-1, vmax=1, cmap="RdBu_r"); ax.set_xticks(range(len(EDA_X_COLS))); ax.set_yticks(range(len(EDA_X_COLS)))
ax.set_xticklabels(EDA_X_COLS, rotation=90, fontsize=8); ax.set_yticklabels(EDA_X_COLS, fontsize=8); plt.colorbar(im, ax=ax, fraction=.046); ax.set_title("average correlation of the UCM regressors across SKUs")
plt.tight_layout(); plt.show()
pairs = [(avg_corr.iloc[i, j], EDA_X_COLS[i], EDA_X_COLS[j]) for i in range(len(EDA_X_COLS)) for j in range(i + 1, len(EDA_X_COLS)) if abs(avg_corr.iloc[i, j]) > 0.6]
print("regressor pairs with |average correlation| > 0.6:"); display(pd.DataFrame(pairs, columns=["r", "regressor A", "regressor B"]).sort_values("r", key=abs, ascending=False).round(2) if pairs else "none")


# %% [markdown]
# **F2. VIF, rank and conditioning.** For each regressor the **variance inflation factor** is VIF = 1 ÷ (1 − R²), where R² comes from regressing that regressor on all the others. VIF 5 means the standard error is 2.2× larger than it would be with uncorrelated regressors; VIF 10 means 3.2×. We also check the **rank** of the design matrix (an exact duplicate or a dummy trap makes it deficient and the model can crash) and its **condition number** (above about 30 is a warning). Near-constant regressors (such as `distribution` for a SKU stocked everywhere) are reported separately, because the UCM’s level already soaks up any constant.

# %%
def vif_table(X):
    Xs = (X - X.mean()) / X.std()
    out = {}
    for c in Xs.columns:
        y = Xs[c].to_numpy(); Z = np.column_stack([np.ones(len(Xs)), Xs.drop(columns=c).to_numpy()])
        b = np.linalg.lstsq(Z, y, rcond=None)[0]
        r2 = 1 - ((y - Z @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out[c] = np.inf if r2 > 1 - 1e-10 else 1 / (1 - r2)
    return pd.Series(out)

rows, detail = [], {}
for u, g in eda_df[eda_df["observed"]].groupby("upc"):
    raw = g[EDA_X_COLS]
    const = [c for c in EDA_X_COLS if raw[c].std() <= 1e-3]
    Xg = raw.drop(columns=const)
    v = vif_table(Xg)
    Xs = ((Xg - Xg.mean()) / Xg.std()).to_numpy()
    rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Xs)), Xs]))); cond = float(np.linalg.cond(Xs))
    rec = dict(regressors_used=Xg.shape[1], rank_ok=rank == Xg.shape[1] + 1, condition_number=cond, max_vif=float(v.max()), worst=v.idxmax(),
               n_vif_gt5=int((v > 5).sum()), n_vif_gt10=int((v > EDA_THR["vif_max"]).sum()), constant_dropped=", ".join(const) if const else "-")
    put(u, n_regressors_used=rec["regressors_used"], rank_ok=bool(rec["rank_ok"]), cond=cond, max_vif=rec["max_vif"], worst_regressor=rec["worst"],
         rec_drop_regressors=", ".join(v[v > EDA_THR["vif_max"]].index))
    if not rec["rank_ok"]:
        flag(u, "COL_RANK_DEFICIENT", "the regressors are exactly linearly dependent")
    if rec["max_vif"] > EDA_THR["vif_max"]:
        flag(u, "COL_HIGH_VIF", f"{rec['worst']} has VIF {rec['max_vif']:.1f}")
    if cond > EDA_THR["cond_max"]:
        flag(u, "COL_HIGH_COND", f"condition number {cond:.0f}")
    detail[int(u)] = v
    rows.append(dict(sku=label[int(u)], **rec))
f2 = pd.DataFrame(rows).set_index("sku"); display(f2.round(1))
print(f"SKUs with max VIF above {EDA_THR['vif_max']}: {int((f2['max_vif'] > EDA_THR['vif_max']).sum())} of {len(f2)} | rank deficient: {int((~f2['rank_ok']).sum())}")
fv = detail[int(focus_upc)].sort_values(ascending=False)
print(f"\nVIF by regressor for the focus SKU ({label[int(focus_upc)]}):"); display(fv.round(2).to_frame("VIF").T)


# %% [markdown]
# **F3. Is cost a usable instrument?** Part 1’s Step 15 re-estimates each elasticity with the **average acquisition cost** as an instrument for price (Model D). That only works if:
# 1. **relevance:** cost explains price. We regress price on cost (and its lag) plus the exogenous controls and report the **first-stage F** and partial R² (F below 10 = weak);
# 2. **cost is not just price in disguise:** our cost is *derived* as price × (1 − margin). If it simply moves with price (correlation of weekly changes above 0.8), it is mechanical and useless as an instrument;
# 3. **cost has real variation:** at least a handful of cost changes of 2% or more;
# 4. **cost is not tied to promotions** (exclusion restriction): if manufacturer deals lower cost in exactly the promo weeks, cost affects demand through the promo itself. We compare how often promos occur in weeks when cost drops with how often they occur overall.

# %%
ctrl_all = HOL_COLS + ["temp_anom_z", "precip_z", "distribution"] + [f"{f}_{k}" for k in (1, 2, 3) for f in ("sin", "cos")]
rows = []
for u, g in eda_df[eda_df["observed"]].groupby("upc"):
    y = g["log_price_c"].to_numpy(); ctrl = [c for c in ctrl_all if g[c].std() > 1e-3]
    Zr = np.column_stack([np.ones(len(g))] + [g[c].to_numpy() for c in ctrl]); Zu = np.column_stack([Zr, g["log_cost_c"].to_numpy(), g["log_cost_lag1"].to_numpy()])
    def rss(Z):
        b = np.linalg.lstsq(Z, y, rcond=None)[0]; return ((y - Z @ b) ** 2).sum()
    rr, ru = rss(Zr), rss(Zu); dfu = len(y) - Zu.shape[1]
    F = ((rr - ru) / 2) / (ru / dfu) if dfu > 0 and ru > 0 else np.nan
    dlc = g["log_cost"].diff(); dlp = g["log_price"].diff()
    drop = (dlc <= -0.03)
    pw = g["promo_wk"]
    rec = dict(iv_F=float(F), iv_partial_r2=float((rr - ru) / rr), cost_price_corr=float(dlc.corr(dlp)), cost_changes_2pct=int((dlc.abs() >= 0.02).sum()),
               promo_share_overall=float(pw.mean()), promo_share_when_cost_drops=float(pw[drop].mean()) if drop.sum() >= 3 else np.nan, cost_drops=int(drop.sum()))
    rec["cost_promo_lift"] = rec["promo_share_when_cost_drops"] / rec["promo_share_overall"] if rec["promo_share_overall"] > 0 else np.nan
    put(u, iv_F=rec["iv_F"], iv_partial_r2=rec["iv_partial_r2"], cost_price_corr=rec["cost_price_corr"], cost_changes_2pct=rec["cost_changes_2pct"], cost_promo_lift=rec["cost_promo_lift"])
    if rec["iv_F"] < EDA_THR["iv_F_min"]:
        flag(u, "IV_WEAK", f"first-stage F = {rec['iv_F']:.1f} (< {EDA_THR['iv_F_min']})")
    if rec["cost_price_corr"] > EDA_THR["cost_mirror_corr"]:
        flag(u, "IV_COST_MIRRORS_PRICE", f"weekly cost changes correlate {rec['cost_price_corr']:.2f} with price changes: the derived cost just follows price")
    if rec["cost_changes_2pct"] < 5:
        flag(u, "IV_COST_FLAT", f"only {rec['cost_changes_2pct']} cost changes of 2% or more")
    if np.isfinite(rec["promo_share_when_cost_drops"]) and rec["promo_share_when_cost_drops"] >= 0.5 and rec["cost_promo_lift"] >= 1.5:
        flag(u, "IV_COST_PROMO_LINKED", f"promos occur in {rec['promo_share_when_cost_drops']:.0%} of cost-drop weeks vs {rec['promo_share_overall']:.0%} overall (if DATA_MARGIN_TRUNCATED_IN_PROMOS is also raised, the derived cost itself is distorted in promo weeks)")
    rows.append(dict(sku=label[int(u)], **rec))
f3 = pd.DataFrame(rows).set_index("sku"); display(f3.round(2))
print(f"weak instrument (F < {EDA_THR['iv_F_min']}): {int((f3['iv_F'] < EDA_THR['iv_F_min']).sum())} of {len(f3)} | cost mirrors price: {int((f3['cost_price_corr'] > EDA_THR['cost_mirror_corr']).sum())} | "
      f"cost changes in promo weeks (lift >= 1.5 and >= 50%): {sum(1 for f in eda_flags if f['flag'] == 'IV_COST_PROMO_LINKED')}")


# %% [markdown]
# ### Module G — Cross-store variation (optional extra pass over the raw file)
# The chain-level table averages over about 80 stores, which **hides** three things that can improve identification (or invalidate it): stores in different **price tiers**, **multi-buy** deals (“3 for $X”, `QTY > 1`), and stores promoting in **different weeks**. This module reads the raw movement file once more for the selected SKUs only (cached afterwards) and measures:
# - **within-week price dispersion:** how much of the total price variation is between stores *in the same week* (as opposed to over time), split into a **persistent store premium** (a price tier) and a **store-and-week-specific** part. A persistent tier alone does *not* help identification once store effects are included in a panel model (it is absorbed by the store effect); it is the **store-and-week-specific** variation (stores promoting in different weeks or to different depths) that adds identification and would make a **store × week panel** worthwhile;
# - **multi-buy share** of units;
# - **promo timing:** in weeks when some stores carry a SALE code, how often is it only *some* stores (partial promo weeks);
# - **SALE code against actual store-level discount** (precision and recall of the code).
#
# Set `RUN_STORE_LEVEL_EDA = False` in the first EDA cell to skip it.

# %%
store_file = INTERIM / "store_upc_week_sel.csv"
sl = None
if RUN_STORE_LEVEL_EDA:
    if store_file.exists() and not FORCE_REBUILD:
        sl = pd.read_csv(store_file); print("loaded cached store-level extract:", f"{len(sl):,} rows")
    else:
        keep, sel_set = [], {int(u) for u in selected.index}
        t0 = time.time()
        for i, ch in enumerate(pd.read_csv(move_path, usecols=lambda c: c.strip().lower() in WANTED, chunksize=CHUNK_ROWS, low_memory=False)):
            ch.columns = [c.strip().lower() for c in ch.columns]
            for c in ["store", "upc", "week", "move", "qty", "price"]:
                ch[c] = pd.to_numeric(ch[c], errors="coerce")
            ch = ch.dropna(subset=["store", "upc", "week"]); ch["upc"] = ch["upc"].astype("int64")
            ch = ch[ch["upc"].isin(sel_set)]
            ok = pd.to_numeric(ch["ok"], errors="coerce").fillna(0).eq(1) if "ok" in ch.columns else True
            ch = ch[ok & (ch["price"] > 0) & (ch["qty"] > 0) & (ch["move"] >= 0)].copy()
            ch["unit_price"] = ch["price"] / ch["qty"]; ch["sale"] = ch["sale"].fillna("").astype(str).str.strip().str.upper()
            keep.append(ch[["store", "upc", "week", "move", "qty", "unit_price", "sale"]])
            print(f"chunk {i+1} ({time.time()-t0:.0f}s)", end="\r")
        sl = pd.concat(keep, ignore_index=True); sl.to_csv(store_file, index=False); print(f"\nstore-level extract saved: {len(sl):,} rows")
    sl = sl[sl["week"].between(W0, W1)]
else:
    print("store-level EDA skipped (RUN_STORE_LEVEL_EDA = False)")


# %%
rows = []
if sl is not None:
    for u, g in sl.groupby("upc"):
        g = g.sort_values(["store", "week"]).copy(); g["lp"] = np.log(g["unit_price"])
        within = g["lp"] - g.groupby("week")["lp"].transform("mean")
        between_var = g.groupby("week")["lp"].mean().var(); within_var = within.var()
        premium = within.groupby(g["store"]).mean()
        idio = within - within.groupby(g["store"]).transform("mean")                    # store-and-week-specific deviation (persistent premium removed)
        sale_on = g["sale"].isin(["B", "C", "S"])
        share_on = sale_on.groupby(g["week"]).mean()
        reg_lp = g.groupby("store")["lp"].transform(lambda s: s.rolling(9, center=True, min_periods=5).quantile(0.8))
        disc = (1 - np.exp(g["lp"] - reg_lp)) >= EDA_THR["promo_depth"]
        rec = dict(multi_buy_share_pct=100 * g.loc[g["qty"] > 1, "move"].sum() / max(g["move"].sum(), 1),
                   within_week_price_share=float(within_var / (within_var + between_var)) if within_var + between_var > 0 else np.nan,
                   store_price_sd_pct=100 * float(premium.std()), store_week_specific_share=float(idio.var() / (idio.var() + between_var)) if idio.var() + between_var > 0 else np.nan, store_fe_share_of_within=float((within.groupby(g["store"]).transform("mean").var()) / within_var) if within_var > 0 else np.nan,
                   partial_promo_week_pct=100 * float(((share_on > 0.1) & (share_on < 0.9)).sum() / max((share_on > 0.1).sum(), 1)),
                   code_precision=float((disc & sale_on).sum() / max(sale_on.sum(), 1)), code_recall=float((disc & sale_on).sum() / max(disc.sum(), 1)))
        put(u, **rec)
        if rec["store_week_specific_share"] > 0.2:
            flag(u, "INFO_STORE_VARIATION", f"{rec['store_week_specific_share']:.0%} of price variance is store-and-week specific (persistent store premium sd {rec['store_price_sd_pct']:.1f}%): a store x week panel would add identification")
        rows.append(dict(sku=label[int(u)], **rec))
    g_tbl = pd.DataFrame(rows).set_index("sku"); display(g_tbl.round(2))
    print("median multi-buy share of units: {:.1f}% | within-week share of price variance: {:.0%} | store-and-week-specific share: {:.0%} | persistent store price-tier sd: {:.1f}%".format(
          g_tbl["multi_buy_share_pct"].median(), g_tbl["within_week_price_share"].median(), g_tbl["store_week_specific_share"].median(), g_tbl["store_price_sd_pct"].median()))
    gf = sl[sl["upc"] == focus_upc].copy(); gf["lp"] = np.log(gf["unit_price"]); gf["within"] = gf["lp"] - gf.groupby("week")["lp"].transform("mean")
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.6))
    ax[0].hist(gf.groupby("store")["within"].mean() * 100, bins=25); ax[0].set_xlabel("average store price vs chain in the same week (%)"); ax[0].set_title("store price tiers (focus SKU)")
    disp = gf.groupby("week")["lp"].std(); ax[1].plot(disp.index, disp.values * 100, lw=.8); ax[1].set_xlabel("week"); ax[1].set_ylabel("sd of price across stores (%)"); ax[1].set_title("price dispersion across stores over time")
    plt.tight_layout(); plt.show()


# %% [markdown]
# ## The SKU readiness scorecard
# Every flag raised in the modules above is collected here and given a **severity**:
#
# | Severity | Meaning | Effect on the verdict |
# |---|---|---|
# | **BLOCK** | the elasticity cannot be trusted at all (too little history, no price identification, rank-deficient regressors) | **NOT_READY** |
# | **WARN** | a real risk to the estimate (gaps, unreliable promo code, thin promo events, no permanent price steps, weak or promo-linked instrument, high collinearity, post-promo dip, level shift at the hole …) | **CAUTION** |
# | **INFO** | a modelling hint, not a risk (depth bands not feasible, weak weather effect, cross effect hard to detect, store variation worth exploiting) | none |
#
# The **verdict** is NOT_READY if there is any BLOCK flag, CAUTION if there is any WARN flag, and READY otherwise; `n_warn` shows how many, so a SKU with one warning is not confused with one with six. The scorecard also holds a **recommended setting** per SKU (price variable, promo form, lagged promo, cross-price form, harmonics, regressors to drop, panel model). These are *recommendations*: nothing in the UCM changes silently.
#
# **How Part 3 uses it.** `eda_scorecard.csv` is read by the elasticity gate: a SKU with verdict NOT_READY is **frozen at today’s price**, and CAUTION SKUs are reported with their flags next to the elasticity.

# %%
FLAG_SEVERITY = {
    "DATA_SHORT_HISTORY": "BLOCK", "ID_NO_PRICE_IDENTIFICATION": "BLOCK", "COL_RANK_DEFICIENT": "BLOCK",
    "DATA_SHORT_HISTORY_SOFT": "WARN", "DATA_GAPS": "WARN", "DATA_MARGIN_TRUNCATED_IN_PROMOS": "WARN", "DATA_UNEXPLAINED_OUTLIERS": "WARN", "DATA_SALE_CODE_UNRELIABLE": "WARN", "DATA_LEVEL_SHIFT_AT_GAP": "WARN",
    "ID_LOW_PRICE_VARIATION": "WARN", "ID_NO_PERMANENT_STEPS": "WARN", "ID_INFLATION_DRIVEN": "WARN", "ID_FEW_PROMO_EVENTS": "WARN", "ID_PROMO_HOLIDAY_CONFOUND": "WARN", "ID_THIN_DATA": "WARN",
    "COL_HIGH_VIF": "WARN", "COL_HIGH_COND": "WARN", "COL_PROMO_SYNC": "WARN",
    "IV_WEAK": "WARN", "IV_COST_MIRRORS_PRICE": "WARN", "IV_COST_PROMO_LINKED": "WARN", "IV_COST_FLAT": "WARN", "DYN_POST_PROMO_DIP": "WARN",
    "INFO_BANDS_THIN": "INFO", "INFO_WEATHER_WEAK": "INFO", "INFO_CROSS_NOT_DETECTABLE": "INFO", "INFO_STORE_VARIATION": "INFO",
}

# a BLOCK: no price identification at all (no variation, no permanent steps, almost no promos)
fl = pd.DataFrame(eda_flags) if eda_flags else pd.DataFrame(columns=["upc", "flag", "detail"])
for u in eda_metrics:
    have = set(fl.loc[fl["upc"] == u, "flag"])
    if {"ID_LOW_PRICE_VARIATION", "ID_NO_PERMANENT_STEPS", "ID_FEW_PROMO_EVENTS"} <= have:
        flag(u, "ID_NO_PRICE_IDENTIFICATION", "price barely varies, never takes a persistent step and has almost no promo events")
fl = pd.DataFrame(eda_flags) if eda_flags else pd.DataFrame(columns=["upc", "flag", "detail"])
fl["severity"] = fl["flag"].map(FLAG_SEVERITY).fillna("WARN")

sc = selected[["descrip", "size", "product_line"]].copy(); sc.index = sc.index.astype("int64"); sc.index.name = "upc"
sc = sc.join(pd.DataFrame.from_dict(eda_metrics, orient="index"))
cnt = (fl.pivot_table(index="upc", columns="severity", values="flag", aggfunc="count").reindex(sc.index).fillna(0).astype(int) if len(fl) else pd.DataFrame(0, index=sc.index, columns=["BLOCK", "WARN", "INFO"]))
for s in ("BLOCK", "WARN", "INFO"):
    sc[f"n_{s.lower()}"] = cnt[s] if s in cnt else 0
sc["verdict"] = np.where(sc["n_block"] > 0, "NOT_READY", np.where(sc["n_warn"] > 0, "CAUTION", "READY"))
sc["flags"] = fl.groupby("upc")["flag"].apply(lambda s: "; ".join(s)).reindex(sc.index).fillna("")

# ---------------- recommended settings ----------------
has = lambda u, f: bool(((fl["upc"] == u) & (fl["flag"] == f)).any())
pooled_lag = bool(rec_lag)
sc["rec_price_variable"] = ["delta_log_price (price level barely varies)" if has(u, "ID_LOW_PRICE_VARIATION") else "log_price_c (level)" for u in sc.index]
sc["rec_lagged_promo"] = [pooled_lag or has(u, "DYN_POST_PROMO_DIP") for u in sc.index]
def cross_rec(u):
    m = eda_metrics[u]
    if m.get("max_promo_sync", 0) > EDA_THR["sync_phi"]: return "aggregated rival index (promos are synchronised)"
    if m.get("cross_rival_t", 0) < -2 and m.get("cross_same_t", 0) < -2: return "separate rival-brand and same-brand indices"
    if m.get("cross_rival_t", 0) < -2: return "rival-brand index"
    if m.get("cross_same_t", 0) < -2: return "same-brand index"
    return "cross-price term not detectable: keep it only as a weak control"
sc["rec_cross"] = [cross_rec(u) for u in sc.index]
sc["rec_panel_model"] = [bool(eda_metrics[u].get("store_week_specific_share", 0) > 0.2) for u in sc.index]
sc["needs_pooling"] = sc["verdict"] == "NOT_READY"
if "rec_harmonics" in sc: sc["rec_harmonics"] = sc["rec_harmonics"].fillna(4)

sc.to_csv(PROCESSED / "eda_scorecard.csv")
fl.to_csv(PROCESSED / "eda_flags.csv", index=False)
print("written:", PROCESSED / "eda_scorecard.csv", f"({len(sc)} SKUs, {sc.shape[1]} columns)", "|", PROCESSED / "eda_flags.csv", f"({len(fl)} flags)")

show = ["descrip", "size", "verdict", "n_block", "n_warn", "n_info", "eff_weeks", "reg_steps", "promo_events", "max_vif", "iv_F", "rec_promo_form", "rec_harmonics", "flags"]
display(sc[[c for c in show if c in sc.columns]].round(1))
print("verdicts:", sc["verdict"].value_counts().to_dict())


# %%
# ---- flag matrix: which SKU has which flag (colour = severity) ----
sev_num = {"INFO": 1, "WARN": 2, "BLOCK": 3}
present = fl.groupby("flag")["severity"].first().map(sev_num).sort_values(ascending=False)
M = np.zeros((len(sc), len(present)))
for j, fname in enumerate(present.index):
    for i, u in enumerate(sc.index):
        if ((fl["upc"] == u) & (fl["flag"] == fname)).any(): M[i, j] = sev_num[FLAG_SEVERITY.get(fname, "WARN")]
from matplotlib.colors import ListedColormap
fig, ax = plt.subplots(figsize=(max(9, 0.5 * len(present) + 5), 0.45 * len(sc) + 2.5))
ax.imshow(M, aspect="auto", cmap=ListedColormap(["#f4f4f4", "#9ecae1", "#fdae61", "#d7191c"]), vmin=0, vmax=3)
ax.set_xticks(range(len(present))); ax.set_xticklabels(present.index, rotation=90, fontsize=8)
ax.set_yticks(range(len(sc))); ax.set_yticklabels([f"{label[int(u)]}  [{sc.loc[u, 'verdict']}]" for u in sc.index], fontsize=8)
ax.set_title("EDA flags per SKU (blue = info, orange = warning, red = blocking)")
plt.tight_layout(); plt.show()

if len(fl):
    print("the 12 most frequent flags:"); display(fl.groupby(["flag", "severity"]).size().rename("SKUs").sort_values(ascending=False).head(12).reset_index())


# %%
# ---- category-level findings and global recommendations ----
cat = dict(
    n_skus=int(len(sc)), verdicts=sc["verdict"].value_counts().to_dict(),
    longest_hole_weeks=list(hole) if hole else None,
    median_recommended_harmonics=float(sc["rec_harmonics"].median()) if "rec_harmonics" in sc else None,
    pooled_post_promo_dip_pct=float(k1p["effect_%"]), recommend_lagged_promo=bool(rec_lag),
    holidays_with_weak_evidence=weak,
    skus_without_permanent_price_steps=int((sc["reg_steps"] == 0).sum()) if "reg_steps" in sc else None,
    median_share_price_variance_permanent=float(sc["share_var_regular"].median()) if "share_var_regular" in sc else None,
    skus_depth_bands_feasible=int((sc["rec_promo_form"] == "depth bands").sum()) if "rec_promo_form" in sc else None,
    skus_weak_instrument=int(sum(1 for f in eda_flags if f["flag"] == "IV_WEAK")),
    median_share_discount_weeks_without_sale_code=float(sc["share_disc_without_code"].median()) if "share_disc_without_code" in sc else None,
    median_within_week_price_share=float(sc["within_week_price_share"].median()) if "within_week_price_share" in sc else None,
    median_store_week_specific_share=float(sc["store_week_specific_share"].median()) if "store_week_specific_share" in sc else None,
    skus_margin_truncated_in_promos=int(sum(1 for f in eda_flags if f["flag"] == "DATA_MARGIN_TRUNCATED_IN_PROMOS")),
    median_multi_buy_share_pct=float(sc["multi_buy_share_pct"].median()) if "multi_buy_share_pct" in sc else None,
    thresholds=EDA_THR)
with open(PROCESSED / "eda_category_summary.json", "w") as fh:
    json.dump(cat, fh, indent=2, default=str)

print("GLOBAL RECOMMENDATIONS FROM THE EDA")
print(f" 1. harmonics for the seasonal: the lowest-BIC rule suggests a median of {cat['median_recommended_harmonics']} (Step 12 uses 4)")
print(f" 2. lagged-promo regressor: {'YES' if rec_lag else 'not clearly needed'} (pooled dip one week after a promo = {k1p['effect_%']:.1f}%)")
print(f" 3. SALE code undercounts price cuts in {cat['median_share_discount_weeks_without_sale_code']:.0%} of discount weeks (median)" + (" -> prefer a price-based promo variable" if (cat['median_share_discount_weeks_without_sale_code'] or 0) > EDA_THR['sale_code_miss'] else ""))
print(f" 4. SKUs with no persistent regular-price step: {cat['skus_without_permanent_price_steps']} of {len(sc)} -> their elasticity describes promos, not shelf-price changes")
print(f" 5. depth bands feasible for {cat['skus_depth_bands_feasible']} of {len(sc)} SKUs; the rest should use a scalar promo variable")
print(f" 6. holidays without clear evidence: {weak or 'none'} (candidates to drop from the UCM regressors, or to keep only if business knowledge says they matter)")
if hole: print(f" 7. data hole at weeks {hole[0]}-{hole[1]}: see B4 for a level shift; consider GAP_POLICY='model_gaps' and a step dummy if the shift is large")
print(f" 8. cost instrument weak for {cat['skus_weak_instrument']} SKUs: Model D (Step 15) will be inconclusive for them")
n_panel = int(sc["rec_panel_model"].sum())
if cat["median_within_week_price_share"] is not None: print(f" 9. {cat['median_within_week_price_share']:.0%} of price variance is across stores within a week (median), but only the store-and-week-specific part adds identification: it is above 20% for {n_panel} of {len(sc)} SKUs -> " + ("a store x week panel is worth building" if n_panel >= len(sc) / 2 else "chain-level modelling loses little"))
if cat["skus_margin_truncated_in_promos"]: print(f"10. the margin-validity range truncates promo weeks for {cat['skus_margin_truncated_in_promos']} SKUs: widen MARGIN_VALID_RANGE in Step 1 and rebuild, otherwise unit cost (Part 3) and the cost instrument (Module F) are distorted")
print("\nsaved:", PROCESSED / "eda_category_summary.json")


# %%



# %%



# %%



# %% [markdown]
# ## Part 1 · Step 12 — What is a UCM? (read this before the code)
# An **Unobserved Components Model** says the thing we observe is the **sum of hidden parts**:
#
# $$\log(\text{units}_t) = \underbrace{\text{level}_t}_{\text{long-run size}} + \underbrace{\text{slope}}_{\text{growth}} + \underbrace{\text{seasonal}_t}_{\text{yearly pattern}} + \underbrace{\beta_1 \log\text{price}_t + \beta_2\,\text{promo}_t + \dots}_{\text{things we can explain}} + \underbrace{\text{noise}_t}_{\text{irregular}}$$
#
# - **Level + slope (`lltrend`)**: a trend that is allowed to drift over time.
# - **Seasonal**: a smooth yearly wave (period 52.18 weeks, 4 harmonics = up to 4 bumps per year). It is allowed to *evolve* slowly.
# - **Regressors** (price, promo, holidays, weather): their coefficients are estimated together with everything else. **β on `log_price_c` = price elasticity** (e.g. −2 means +1% price → about −2% units).
# - Hidden parts are estimated with the **Kalman filter/smoother**; the variances are estimated by maximum likelihood.
#
# We build it in two stages so you can see what the regressors add: **Model A** (no regressors — pure decomposition) and **Model C** (with price, promo, holidays, weather).

# %% [markdown]
# ### 12a — Prepare the series for the focus SKU
# The UCM needs `y` (the target as a time-indexed series) and `X` (a table of regressors with the same index).

# %%
sku = feat[feat["upc"] == focus_upc].sort_values("week")
assert (np.diff(sku["week"].values) == 1).all(), "weeks must be consecutive"

index = pd.date_range(sku["date"].iloc[0], periods=len(sku), freq="7D")
y = pd.Series(sku["log_units"].values, index=index, name="log_units")

PRICE_COLS = ["log_price_c", "comp_log_price"]
PROMO_COLS = ["promo_store_share"]
DIST_COLS  = ["distribution"]
WX_COLS    = ["temp_anom_z", "precip_z"]
X_cols = PRICE_COLS + PROMO_COLS + DIST_COLS + HOL_COLS + WX_COLS

X = sku[X_cols].astype(float).copy()
X.index = index
X = X.loc[:, X.std() > 1e-3]                      # drop columns that never change
print("y:", y.shape, "| X:", X.shape)
print("regressors used:", list(X.columns))
print("weeks with no observation (UCM treats them as missing):", int(y.isna().sum()))


# %% [markdown]
# ### 12b — Model A: pure decomposition (no regressors)
# Only trend + seasonality + noise. This shows how much of demand movement is "just trend and season".

# %%
seasonal_spec = [{"period": SEASONAL_PERIOD, "harmonics": 4}]

model_A = sm.tsa.UnobservedComponents(y, level="lltrend", freq_seasonal=seasonal_spec)
res_A = model_A.fit(method="lbfgs", maxiter=600, disp=False)
print("Model A | log-likelihood:", round(res_A.llf, 1), "| AIC:", round(res_A.aic, 1), "| converged:", res_A.mle_retvals.get("converged"))


# %% [markdown]
# ### 12c — Model C: add price, promo, distribution, holidays and weather
# Same structure, plus the regressors in `X`. If the model is useful, **AIC should drop** versus Model A (lower AIC = better trade-off between fit and complexity).

# %%
model_C = sm.tsa.UnobservedComponents(y, level="lltrend", freq_seasonal=seasonal_spec, exog=X)
res_C = model_C.fit(method="lbfgs", maxiter=600, disp=False)
print("Model C | log-likelihood:", round(res_C.llf, 1), "| AIC:", round(res_C.aic, 1), "| converged:", res_C.mle_retvals.get("converged"))

print("\nAIC comparison -> A:", round(res_A.aic, 1), " C:", round(res_C.aic, 1),
      "  => C is better" if res_C.aic < res_A.aic else "  => A is better (regressors add little)")
print(res_C.summary())


# %% [markdown]
# ### 12d — Read the coefficients (the elasticity!)
# Each `beta.<name>` is the effect of that regressor on **log units**. Look at:
# - `beta.log_price_c` → **own-price elasticity**. We expect it to be **negative** (price up → units down).
# - `p_value` < 0.05 → statistically distinguishable from zero.
# - Holiday betas → % lift in that week (e.g. 0.3 ≈ +35% units).

# %%
conf = res_C.conf_int()
coef_table = pd.DataFrame({
    "coef": [res_C.params[f"beta.{c}"] for c in X.columns],
    "std_err": [res_C.bse[f"beta.{c}"] for c in X.columns],
    "p_value": [res_C.pvalues[f"beta.{c}"] for c in X.columns],
    "ci_low": [conf.loc[f"beta.{c}", 0] for c in X.columns],
    "ci_high": [conf.loc[f"beta.{c}", 1] for c in X.columns],
}, index=X.columns)
display(coef_table.round(4))

elasticity = coef_table.loc["log_price_c", "coef"]
print(f"\nOwn-price elasticity of the focus SKU: {elasticity:.2f}")
print(f"=> a 1% price increase changes units by about {elasticity:.2f}%", "(sensible sign)" if elasticity < 0 else "(WRONG SIGN - see notes at the end)")


# %% [markdown]
# ## Part 1 · Step 13 — Decompose demand into its components
# **What & why:** this is the main deliverable. The model's hidden "state" holds the smoothed level, slope and seasonal pieces. We pull them out and add the regression effects (coefficient × regressor).
#
# In `statsmodels` the state vector is ordered: **level, slope, then the seasonal states** (8 = 4 harmonics × 2). Only every other seasonal state feeds the observation (design value 1), so we multiply by the design vector and sum.

# %%
state  = np.asarray(res_C.smoothed_state)                                   # shape: (number of states, weeks)
design = np.asarray(res_C.model.ssm["design"])
design = design.reshape(design.shape[0], design.shape[1], -1)[0, :, 0]      # observation weights of each state

n_level_states = 2                                                          # level + slope
n_seasonal_states = 8                                                       # 4 harmonics x 2
print("states:", state.shape[0], "(expected", n_level_states + n_seasonal_states, ")")

dec = pd.DataFrame(index=y.index)
dec["observed_log"] = y.values
dec["level"]        = state[0]
dec["slope"]        = state[1]
dec["seasonal"]     = sum(design[i] * state[i] for i in range(n_level_states, n_level_states + n_seasonal_states))

# regression effects = coefficient x regressor, grouped into business buckets
groups = {"price_effect": PRICE_COLS, "promo_effect": PROMO_COLS, "distribution_effect": DIST_COLS,
          "holiday_effect": HOL_COLS, "weather_effect": WX_COLS}
for name, cols in groups.items():
    dec[name] = 0.0
    for c in cols:
        if c in X.columns:
            dec[name] += X[c].values * res_C.params[f"beta.{c}"]

effect_cols = list(groups)
dec["fitted_log"] = dec[["level", "seasonal"] + effect_cols].sum(axis=1)       # model signal (defined even for weeks with no observation)
dec["irregular"]  = dec["observed_log"] - dec["fitted_log"]                    # NaN where the week was not observed
display(dec.head())

# check: our manual sum should match what the Kalman smoother itself reports as the signal
try:
    check = np.asarray(res_C.smoothed_forecasts).ravel()
    print("max difference vs smoother signal:", float(np.nanmax(np.abs(dec['fitted_log'].values - check))))
except Exception:
    print("(smoothed_forecasts not available in this statsmodels version - skip check)")


# %%
fig, ax = plt.subplots(7, 1, figsize=(12, 16), sharex=True)
ax[0].plot(dec["observed_log"], label="observed"); ax[0].plot(dec["fitted_log"], label="fitted", alpha=.8); ax[0].legend()
ax[0].set_title(f"UCM decomposition - SKU {focus_upc}: {f['descrip'].iloc[0]}  (log units per store)")
ax[1].plot(dec["level"], color="tab:blue");          ax[1].set_ylabel("level / trend")
ax[2].plot(dec["seasonal"], color="tab:orange");     ax[2].set_ylabel("seasonal")
ax[3].plot(dec["price_effect"], color="tab:green");  ax[3].set_ylabel("price effect")
ax[4].plot(dec["promo_effect"], color="tab:red");    ax[4].set_ylabel("promo effect")
ax[5].plot(dec["holiday_effect"], label="holiday"); ax[5].plot(dec["weather_effect"], label="weather")
ax[5].plot(dec["distribution_effect"], label="distribution"); ax[5].legend(ncol=3); ax[5].set_ylabel("other effects")
ax[6].plot(dec["irregular"], color="grey"); ax[6].axhline(0, color="k", lw=.5); ax[6].set_ylabel("irregular (noise)")
plt.tight_layout(); plt.show()


# %% [markdown]
# ### 13b — Which component matters most?
# Variance of each component shows how much of the **movement** in demand it explains. A large *price effect* means pricing is a real lever for this SKU; a large *seasonal* share means timing matters.

# %%
parts = ["level", "seasonal", "price_effect", "promo_effect", "distribution_effect", "holiday_effect", "weather_effect", "irregular"]
share = dec[parts].var() / dec[parts].var().sum() * 100
print("share of component variance (%):")
display(share.round(1).to_frame("percent"))

# average seasonal pattern across the year
seasonal_by_week = dec["seasonal"].groupby(dec.index.isocalendar().week.values).mean()
plt.figure(figsize=(11, 3.2))
plt.plot(seasonal_by_week.index, np.exp(seasonal_by_week.values - seasonal_by_week.mean()))
plt.axhline(1, color="k", lw=.5); plt.xlabel("week of year"); plt.ylabel("seasonal index")
plt.title("average seasonal index (1.0 = average week)"); plt.show()


# %% [markdown]
# ### 13c — The RGM view: baseline vs price-driven volume
# **Baseline** = what we'd sell with no price/promo effect (level + seasonality + distribution + holidays + weather).
# **Price/promo-driven volume** = the extra (or lost) units because of the price and promo that week. This is the language revenue-growth-management teams use for *promo lift* and *price impact*.

# %%
baseline_log = dec["level"] + dec["seasonal"] + dec["distribution_effect"] + dec["holiday_effect"] + dec["weather_effect"]
dec["baseline_units"]    = np.exp(baseline_log)
dec["price_promo_units"] = np.exp(baseline_log + dec["price_effect"] + dec["promo_effect"]) - dec["baseline_units"]

plt.figure(figsize=(12, 3.8))
plt.stackplot(dec.index, dec["baseline_units"], dec["price_promo_units"].clip(lower=0),
              labels=["baseline units/store", "price+promo uplift units/store"], alpha=.85)
plt.legend(loc="upper left"); plt.title("baseline vs price/promo-driven volume"); plt.show()


# %% [markdown]
# ## Part 1 · Step 13d — Decomposition waterfall chart
# **What it shows:** how we get from the **base level** (the trend only) to the **actual units sold**, one driver at a time: seasonality, distribution, holidays, weather, price, promo, and unexplained noise. Green bars add units, red bars remove them.
#
# **Why a special method is needed.** The UCM is additive in **logs**, but a waterfall must add up in **units**. Converting each log effect to units one after another gives different answers depending on the order you pick. To avoid that we use the **logarithmic-mean (LMDI) split**:
#
# - start = `exp(level)`, end = `exp(observed)`; the total change is `end − start`
# - each driver gets a share of the change in proportion to its log effect:
#   `contribution = (end − start) / (sum of log effects) × log effect`
# - the shares add up **exactly** to `end − start`, and the result doesn't depend on any ordering. (When the total effect is about zero the factor simply becomes `start`, so there is no divide-by-zero.)
#
# **One fix first:** in Step 13 the `distribution_effect` contains a big constant (~β × average distribution), and `level` holds the opposite constant. For a waterfall we want *deviations from normal*, so we move that constant back into the base level before splitting.

# %%
# 1. re-centre the distribution effect: move its constant back into the base level
beta_dist = res_C.params["beta.distribution"]
dist_mean = X["distribution"].mean()

wf = pd.DataFrame(index=dec.index)
wf["level_adj"]    = dec["level"] + beta_dist * dist_mean
wf["seasonal"]     = dec["seasonal"]
wf["distribution"] = dec["distribution_effect"] - beta_dist * dist_mean
wf["holiday"]      = dec["holiday_effect"]
wf["weather"]      = dec["weather_effect"]
wf["price"]        = dec["price_effect"]
wf["promo"]        = dec["promo_effect"]
wf["noise"]        = dec["irregular"]
driver_cols  = ["seasonal", "distribution", "holiday", "weather", "price", "promo", "noise"]
driver_names = ["Seasonality", "Distribution", "Holidays", "Weather", "Price", "Promo (non-price)", "Unexplained noise"]

# 2. LMDI split of (actual - base) into one contribution per driver, in units per store
base_units   = np.exp(wf["level_adj"])
actual_units = np.exp(dec["observed_log"])
total_log    = wf[driver_cols].sum(axis=1)                       # = log(actual) - log(base)
weight       = pd.Series(np.where(total_log.abs() > 1e-9, (actual_units - base_units) / total_log, base_units),
                         index=wf.index)
contrib = wf[driver_cols].mul(weight, axis=0)                    # units per store, one column per driver

# 3. check: base + contributions must equal actual, every week
err = (base_units + contrib.sum(axis=1) - actual_units).abs().max()
print(f"max reconstruction error: {err:.2e} units  (should be ~0)")

display(pd.DataFrame({"base": base_units.mean(), "actual": actual_units.mean(), **contrib.mean().to_dict()},
                     index=["average week (units per store)"]).round(2).T)


# %%
# 4. draw two waterfalls: the average week, and the week with the biggest price cut
big_cut_week = dec.loc[dec["observed_log"].notna(), "price_effect"].idxmax()
panels = [
    (f"Average week ({len(dec)} weeks) - SKU {focus_upc}", base_units.mean(), contrib.mean(), actual_units.mean()),
    (f"Week of {big_cut_week:%d %b %Y} (deepest price cut)", base_units[big_cut_week], contrib.loc[big_cut_week], actual_units[big_cut_week]),
]
labels = ["Base level\n(trend)"] + driver_names + ["Actual"]

fig, axes = plt.subplots(1, 2, figsize=(17, 6))
for ax, (title, start, deltas, end) in zip(axes, panels):
    running = start
    ax.bar(0, start, color="#4c72b0")
    ax.text(0, start, f"{start:.0f}", ha="center", va="bottom", fontsize=9)
    for j, delta in enumerate(deltas.values, start=1):
        ax.bar(j, delta, bottom=running, color="#55a868" if delta >= 0 else "#c44e52")
        ax.text(j, running + max(delta, 0), f"{delta:+.1f}", ha="center", va="bottom", fontsize=9)
        ax.plot([j - 1 + 0.4, j - 0.4], [running, running], color="grey", lw=0.8)      # connector line
        running += delta
    ax.plot([len(deltas) - 0.6, len(deltas) + 0.4], [running, running], color="grey", lw=0.8)
    ax.bar(len(deltas) + 1, end, color="#4c72b0")
    ax.text(len(deltas) + 1, end, f"{end:.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.margins(y=0.15); ax.set_ylabel("units per store per week"); ax.set_title(title)
plt.tight_layout(); plt.show()


# %% [markdown]
# **How to read it**
# - *Base level* is what the SKU would sell in a typical store in a typical week with normal distribution, no holiday, average price, no promo and no weather shock.
# - *Price* is large and can be positive or negative: weeks priced below the SKU's average add units, weeks above subtract. The **right-hand chart** isolates the deepest price cut, so you can see the price effect on its own.
# - *Unexplained noise* is what the model can't explain. If it is as big as the price bar, there is a lot of week-to-week movement the model doesn't capture (see the accuracy section below).
# - Bars are **in units per store**. For chain level, multiply by the number of stores.

# %% [markdown]
# ## Part 1 · Step 14 — Is the model any good? Out-of-sample test
# **What & why:** a model can fit the past perfectly and still fail on new data. We hide the **last 26 weeks**, fit on the rest, forecast the hidden weeks and compare with:
# - **Seasonal naive** = "same as the same week last year" (a hard-to-beat simple baseline)
#
# Metric: **WAPE** = total absolute error ÷ total actual units (lower is better).
# Note: we give the model the *actual* future price, holiday and weather values — price is the thing the optimiser will choose, and a real deployment would use a weather forecast.

# %%
y_train, y_test = y.iloc[:-HOLDOUT_WEEKS], y.iloc[-HOLDOUT_WEEKS:]
X_train, X_test = X.iloc[:-HOLDOUT_WEEKS], X.iloc[-HOLDOUT_WEEKS:]

model_bt = sm.tsa.UnobservedComponents(y_train, level="lltrend", freq_seasonal=seasonal_spec, exog=X_train)
res_bt = model_bt.fit(method="lbfgs", maxiter=600, disp=False)
forecast = res_bt.get_forecast(steps=HOLDOUT_WEEKS, exog=X_test.values)
pred_units  = np.exp(np.asarray(forecast.predicted_mean))
naive_units = np.exp(y.shift(52).iloc[-HOLDOUT_WEEKS:].values)       # same week last year
actual_units = np.exp(y_test.values)

seen = ~np.isnan(actual_units)                                         # weeks with no observation cannot be scored
seen_n = seen & ~np.isnan(naive_units)
wape_ucm   = np.abs(actual_units[seen] - pred_units[seen]).sum() / actual_units[seen].sum()
wape_naive = np.abs(actual_units[seen_n] - naive_units[seen_n]).sum() / actual_units[seen_n].sum()
bias_ucm   = (pred_units[seen].sum() - actual_units[seen].sum()) / actual_units[seen].sum()
print(f"WAPE  UCM: {wape_ucm:.3f}   seasonal-naive: {wape_naive:.3f}   UCM bias: {bias_ucm:+.1%}")

plt.figure(figsize=(11, 3.8))
plt.plot(y_test.index, actual_units, label="actual", marker="o", ms=3)
plt.plot(y_test.index, pred_units, label="UCM forecast", marker="o", ms=3)
plt.plot(y_test.index, naive_units, label="seasonal naive", ls="--")
plt.legend(); plt.title("hold-out forecast (units per store)"); plt.show()


# %% [markdown]
# ## Part 1 · Step 14b — How accurate is the UCM? Four checks
# "Accuracy" means different things, and for a pricing project the one that matters most is **whether the price coefficient is right**, not just whether the forecast is close. We check four things:
#
# | # | Check | Question it answers |
# |---|---|---|
# | 1 | One-step-ahead fit | How well does the model predict next week, given what it has seen? |
# | 2 | Residual diagnostics | Is there structure left in the errors that the model missed? |
# | 3 | Rolling-origin backtest | Does it beat simple baselines on data it never saw, repeatedly? |
# | 4 | Elasticity stability | Does the price coefficient stay about the same when the training window changes? |
#
# **Metrics.** *WAPE* = total absolute error / total actual units (lower is better). *Bias* = total predicted / total actual − 1 (0% is ideal). Baselines: **seasonal naive** (same week last year) and **Model A** (UCM without regressors), so you can see what the regressors add out of sample.

# %%
# ---- Check 1: one-step-ahead accuracy (honest in-sample: each week predicted only from the past) ----
burn_in = 26                                              # first weeks are poor while the model "warms up"
pred_1step = res_C.fittedvalues.iloc[burn_in:]
act_1step  = y.iloc[burn_in:]
seen1 = act_1step.notna()

err_log = (act_1step - pred_1step)[seen1]
r2 = 1 - (err_log ** 2).sum() / ((act_1step[seen1] - act_1step[seen1].mean()) ** 2).sum()
print(f"R-squared (log scale, one-step-ahead):   {r2:.3f}")
print(f"typical error on the log scale (RMSE):   {np.sqrt((err_log ** 2).mean()):.3f}  (~{np.sqrt((err_log ** 2).mean()) * 100:.0f}% per week)")
print(f"WAPE in units (one-step-ahead):          {np.abs(np.exp(act_1step[seen1]) - np.exp(pred_1step[seen1])).sum() / np.exp(act_1step[seen1]).sum():.3f}")

plt.figure(figsize=(12, 3.8))
plt.plot(np.exp(act_1step), label="actual"); plt.plot(np.exp(pred_1step), label="one-step-ahead prediction", alpha=.85)
plt.legend(); plt.title("one-step-ahead prediction vs actual (units per store)"); plt.show()


# %%
# ---- Check 2: residual diagnostics ----
res_C.plot_diagnostics(figsize=(13, 7), lags=26)
plt.tight_layout(); plt.show()

lb   = res_C.test_serial_correlation("ljungbox", lags=[13])
het  = res_C.test_heteroskedasticity("breakvar")
norm = res_C.test_normality("jarquebera")
print(f"Ljung-Box p-value (13 lags):  {float(np.asarray(lb)[0][1][-1]):.3f}   -> p < 0.05 means leftover autocorrelation")
print(f"Heteroskedasticity p-value:   {float(np.asarray(het)[0][1]):.3f}   -> p < 0.05 means error size changes over time")
print(f"Normality (Jarque-Bera) p:    {float(np.asarray(norm)[0][1]):.3f}   -> p < 0.05 means errors are not bell-shaped")


# %%
# ---- Check 3 + 4: rolling-origin backtest (4 folds x 13 weeks) and elasticity stability ----
H, n_folds = 13, 4
fold_rows, plot_dates, plot_act, plot_C, plot_A, plot_N = [], [], [], [], [], []

for k in range(n_folds, 0, -1):
    cut = len(y) - k * H
    y_tr, y_te = y.iloc[:cut], y.iloc[cut:cut + H]
    X_tr, X_te = X.iloc[:cut], X.iloc[cut:cut + H]

    fit_C = sm.tsa.UnobservedComponents(y_tr, level="lltrend", freq_seasonal=seasonal_spec, exog=X_tr).fit(method="lbfgs", maxiter=600, disp=False)
    fit_A = sm.tsa.UnobservedComponents(y_tr, level="lltrend", freq_seasonal=seasonal_spec).fit(method="lbfgs", maxiter=600, disp=False)

    pred_C = np.exp(np.asarray(fit_C.get_forecast(steps=H, exog=X_te.values).predicted_mean))
    pred_A = np.exp(np.asarray(fit_A.get_forecast(steps=H).predicted_mean))
    pred_N = np.exp(y.shift(52).iloc[cut:cut + H].values)                 # same week last year
    actual = np.exp(y_te.values)

    seen = ~np.isnan(actual)                                                   # skip weeks with no observation
    wape = lambda p: np.nansum(np.abs(actual[seen] - p[seen])) / actual[seen].sum()
    fold_rows.append(dict(fold=n_folds - k + 1, test_start=y_te.index[0].date(),
                          WAPE_C=wape(pred_C), WAPE_A=wape(pred_A), WAPE_seasonal_naive=wape(pred_N),
                          bias_C=pred_C[seen].sum() / actual[seen].sum() - 1,
                          price_elasticity=fit_C.params["beta.log_price_c"]))
    plot_dates += list(y_te.index); plot_act += list(actual); plot_C += list(pred_C); plot_A += list(pred_A); plot_N += list(pred_N)

backtest = pd.DataFrame(fold_rows).set_index("fold")
display(backtest.round(3))
print("mean WAPE   C (with regressors): {:.3f} | A (no regressors): {:.3f} | seasonal naive: {:.3f}".format(
      backtest["WAPE_C"].mean(), backtest["WAPE_A"].mean(), backtest["WAPE_seasonal_naive"].mean()))
print("mean bias   C: {:+.1%}".format(backtest["bias_C"].mean()))
print("price elasticity across folds: min {:.2f}, max {:.2f}  (full-sample estimate: {:.2f})".format(
      backtest["price_elasticity"].min(), backtest["price_elasticity"].max(), res_C.params["beta.log_price_c"]))

fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
ax[0].plot(plot_dates, plot_act, "o-", ms=3, label="actual"); ax[0].plot(plot_dates, plot_C, "o-", ms=3, label="UCM C")
ax[0].plot(plot_dates, plot_N, "--", label="seasonal naive"); ax[0].legend(); ax[0].set_title("hold-out folds, units per store")
ax[1].scatter(plot_act, plot_C, s=14); lim = [0, max(plot_act + plot_C)]
ax[1].plot(lim, lim, "k--", lw=.8); ax[1].set_xlabel("actual"); ax[1].set_ylabel("UCM C forecast"); ax[1].set_title("forecast vs actual")
plt.tight_layout(); plt.show()


# %% [markdown]
# **How to read the checks**
# 1. **One-step-ahead:** a high R² on the log scale mostly reflects that price explains a lot; the "% per week" line tells you the typical miss. Large week-to-week noise (the `sigma2.irregular` estimate in the summary) puts a ceiling on forecast accuracy.
# 2. **Diagnostics:** the Ljung-Box p-value is the key one for time series. If it is below 0.05, the model is missing some pattern (for example post-promo dips or competitor activity).
# 3. **Backtest:** the model should beat *seasonal naive* in most folds, and **C should beat A**, otherwise the regressors aren't earning their place. Note the forecasts are given the **actual** future price, promo, holiday and weather, so they show how well the model works *given known drivers*, which is the situation an optimiser is in. A real forecast would be less accurate.
# 4. **Elasticity stability:** if the price elasticity moves a lot between folds, treat it with caution. A stable coefficient is more important for the MILP than a small WAPE.

# %% [markdown]
# ## Part 1 · Step 15 — Repeat for every selected SKU (with the checks that make the result trustworthy)
# Part 3 needs a *reliable* elasticity for **every** SKU, so for each product we now do more than fit one model:
#
# | Check | What it tests |
# |---|---|
# | **Convergence & coefficient availability** | Did the optimiser converge? Is the price coefficient present, finite and does it have a standard error? Failed SKUs are listed, never silently dropped. |
# | **Elasticity stability** | The model is re-fitted on shorter histories (without the last 52 weeks, without the last 26 weeks, and the full sample). A trustworthy elasticity keeps its sign and stays roughly the same. |
# | **Endogeneity (control function)** | Retailers set prices knowing demand. We instrument price with the **average acquisition cost** (and its lag): a first-stage regression predicts price from cost plus the exogenous controls; its residual is added to the UCM as an extra regressor. The price coefficient of this model (**Model D**) is the endogeneity-adjusted elasticity. The first-stage **F-statistic** says how strong the instrument is (F < 10 = weak, treat with caution). |
# | **Hold-out forecast and one-step-ahead predictions** | Stored for every SKU so the **cockpit** can show actual vs predicted for any SKU. |
#
# **Honest limits of the instrument:** acquisition cost also moves with manufacturer trade deals that are tied to promotions, so cost is not a perfect instrument. Treat Model D as a robustness check: if C and D agree, good; if they differ a lot, the elasticity is endogeneity-sensitive. Standard errors of Model D ignore the first-stage estimation.
#
# This is the slow cell (3–4 model fits per SKU). Set `RUN_STABILITY_CHECK` / `RUN_ENDOGENEITY_CHECK` to `False` in Step 1 to skip those parts.

# %%
H_SEAS = seasonal_spec[0]["harmonics"]

def fit_ucm(y, X, maxiter=600):
    """Fit the UCM; try L-BFGS first, then Nelder-Mead if it did not converge. Returns (result, info)."""
    best, info = None, dict(converged=False, method=None, error=None)
    for method in ("lbfgs", "nm"):
        try:
            mod = sm.tsa.UnobservedComponents(y, level="lltrend", freq_seasonal=seasonal_spec, exog=X)
            r = mod.fit(method=method, maxiter=maxiter, disp=False)
            conv = bool((r.mle_retvals or {}).get("converged", False)) and bool(np.isfinite(r.llf))
            if best is None or conv:
                best, info["converged"], info["method"] = r, conv, method
            if conv:
                break
        except Exception as e:
            info["error"] = f"{type(e).__name__}: {str(e)[:100]}"
    return best, info

def make_xy(sdf, cols):
    """Target series (log units, NaN where unobserved) and regressor table for one SKU."""
    sdf = sdf.sort_values("week")
    idx = pd.date_range(sdf["date"].iloc[0], periods=len(sdf), freq="7D")
    y = pd.Series(sdf["log_units"].values, index=idx)
    X = sdf[cols].astype(float).copy(); X.index = idx
    return y, X.loc[:, X.std() > 1e-3]

def components(res, y, X):
    """Smoothed components on the log scale (same recipe as Step 13)."""
    st = np.asarray(res.smoothed_state)
    dz = np.asarray(res.model.ssm["design"]); dz = dz.reshape(dz.shape[0], dz.shape[1], -1)[0, :, 0]
    d = pd.DataFrame(index=y.index)
    d["observed_log"] = y.values
    d["level"] = st[0]
    d["seasonal"] = sum(dz[i] * st[i] for i in range(2, 2 + 2 * H_SEAS))
    for gname, cols in groups.items():
        d[gname] = 0.0
        for c in cols:
            if c in X.columns:
                d[gname] += X[c].values * res.params[f"beta.{c}"]
    d["fitted_log"] = d[["level", "seasonal"] + list(groups)].sum(axis=1)
    d["irregular"] = d["observed_log"] - d["fitted_log"]
    return d

def wape_nan(actual, pred):
    m = ~(np.isnan(actual) | np.isnan(pred))
    return np.nan if m.sum() == 0 else np.abs(actual[m] - pred[m]).sum() / actual[m].sum()

print("helpers defined: fit_ucm, make_xy, components, wape_nan")


# %%
IV_CONTROLS = HOL_COLS + WX_COLS + DIST_COLS + [f"{f}_{k}" for k in (1, 2, 3) for f in ("sin", "cos")]
catalog_cols = ["size", "size_flag", "pack_count", "unit_oz", "total_oz", "brand_family", "is_diet", "product_line"]

elasticity_rows, status_rows, stab_rows, decomp_parts = [], [], [], []

for upc in selected.index:
    s = feat[feat["upc"] == upc].sort_values("week").reset_index(drop=True)
    row = dict(upc=upc, descrip=s["descrip"].iloc[0], avg_price=s["price"].mean(), avg_unit_cost=s["unit_cost"].mean(),
               avg_margin_pct=s["margin_pct"].mean(), avg_units_per_store=s["units_per_store"].mean(),
               **selected.loc[upc, catalog_cols].to_dict(), converged=False, price_coef_available=False)
    stat = dict(upc=upc, descrip=row["descrip"], status="ok", problem="")
    try:
        y_s, X_s = make_xy(s, X_cols)
        n_obs = len(y_s)

        # ---- full-sample Model C ----
        res_f, info = fit_ucm(y_s, X_s)
        if res_f is None:
            raise RuntimeError("no model could be fitted: " + str(info["error"]))
        coef_ok = ("beta.log_price_c" in res_f.params.index) and bool(np.isfinite(res_f.bse.get("beta.log_price_c", np.nan)))
        row.update(converged=info["converged"], optimiser=info["method"], n_weeks=n_obs, n_observed=int(y_s.notna().sum()),
                   price_coef_available=bool(coef_ok), aic=res_f.aic)
        if not info["converged"]: stat["problem"] += "optimiser did not converge; "
        if not coef_ok:           stat["problem"] += "price coefficient missing or no standard error; "

        if coef_ok:
            ci = res_f.conf_int(); g = lambda nme: res_f.params.get(f"beta.{nme}", np.nan)
            row.update(own_price_elasticity=g("log_price_c"), std_err=res_f.bse["beta.log_price_c"], p_value=res_f.pvalues["beta.log_price_c"],
                       ci_low=ci.loc["beta.log_price_c", 0], ci_high=ci.loc["beta.log_price_c", 1],
                       cross_price_coef=g("comp_log_price"), promo_coef=g("promo_store_share"), distribution_coef=g("distribution"),
                       temp_anom_coef=g("temp_anom_z"), precip_coef=g("precip_z"))
            row.update({k.replace(".", "_"): v for k, v in res_f.params.items() if k.startswith("sigma2")})
            stab_rows.append(dict(upc=upc, origin="full", train_weeks=n_obs, elasticity=g("log_price_c"), converged=info["converged"]))

        # ---- origin fits: n-26 (needed for the hold-out forecast) and n-52 (stability) ----
        hold_log = pd.Series(np.nan, index=y_s.index)
        origins = [("n-26", n_obs - 26)] + ([("n-52", n_obs - 52)] if RUN_STABILITY_CHECK else [])
        for label, cut in origins:
            if cut < 104:
                continue
            r_cut, i_cut = fit_ucm(y_s.iloc[:cut], X_s.iloc[:cut])
            if r_cut is None:
                continue
            if "beta.log_price_c" in r_cut.params.index:
                stab_rows.append(dict(upc=upc, origin=label, train_weeks=cut, elasticity=r_cut.params["beta.log_price_c"], converged=i_cut["converged"]))
            if label == "n-26":
                fc = r_cut.get_forecast(steps=n_obs - cut, exog=X_s.iloc[cut:].values)
                hold_log.iloc[cut:] = np.asarray(fc.predicted_mean)

        # ---- endogeneity: control function with cost as the instrument (Model D) ----
        if RUN_ENDOGENEITY_CHECK and coef_ok:
            d = s.copy(); d.index = y_s.index
            controls = [c for c in IV_CONTROLS if d[c].std() > 1e-3]
            fs = sm.OLS(d["log_price_c"], sm.add_constant(d[["log_cost_c", "log_cost_lag1"] + controls].astype(float))).fit()
            iv_F = float(np.asarray(fs.f_test("log_cost_c = 0, log_cost_lag1 = 0").fvalue).ravel()[0])
            X_D = X_s.copy(); X_D["iv_resid"] = fs.resid.values
            res_D, info_D = fit_ucm(y_s, X_D)
            row.update(iv_first_stage_F=iv_F, iv_weak=bool(iv_F < 10),
                       elasticity_iv=res_D.params.get("beta.log_price_c", np.nan) if res_D is not None else np.nan,
                       iv_resid_p=res_D.pvalues.get("beta.iv_resid", np.nan) if res_D is not None else np.nan,
                       iv_converged=info_D["converged"])

        # ---- decomposition + predictions for the cockpit ----
        dec_s = components(res_f, y_s, X_s)
        dec_s["pred_1step_log"] = res_f.fittedvalues.values
        dec_s.iloc[:26, dec_s.columns.get_loc("pred_1step_log")] = np.nan                  # warm-up weeks
        dec_s["pred_holdout_log"] = hold_log.values
        dec_s["dist_const"] = res_f.params.get("beta.distribution", 0.0) * X_s["distribution"].mean() if "distribution" in X_s.columns else 0.0
        dec_s["upc"] = upc; dec_s["descrip"] = row["descrip"]; dec_s["size"] = row["size"]
        decomp_parts.append(dec_s.reset_index().rename(columns={"index": "date"}))
        print(f"{upc}: elasticity {row.get('own_price_elasticity', np.nan):6.2f} | converged {info['converged']} | {row['descrip'][:28]}")
    except Exception as e:
        stat["status"] = "FAILED"; stat["problem"] += f"{type(e).__name__}: {str(e)[:120]}"
        print(f"{upc}: FAILED -> {stat['problem']}")
    status_rows.append(dict(stat, converged=row["converged"], price_coef_available=row["price_coef_available"]))
    elasticity_rows.append(row)

elasticities = pd.DataFrame(elasticity_rows)
status = pd.DataFrame(status_rows)
stab = pd.DataFrame(stab_rows)
dc = pd.concat(decomp_parts, ignore_index=True)
print(f"\n{len(elasticities)} SKUs processed | decomposition rows: {len(dc):,}")


# %% [markdown]
# ### 15a — Did every fit work? Convergence, coefficients, stability, endogeneity
# Read the four tables top to bottom. **Any SKU with a problem in the first table should not be trusted blindly** — Part 3 re-checks these flags before it optimises anything.

# %%
# ---- 1. convergence and coefficient availability ----
display(status.assign(problem=status["problem"].replace("", "-")))
n_bad = int((~status["converged"] | ~status["price_coef_available"]).sum())
print(f"SKUs with a convergence or coefficient problem: {n_bad} of {len(status)}")

# ---- 2. elasticity stability across training windows ----
stab_wide = stab.pivot_table(index="upc", columns="origin", values="elasticity")
stab_sum = pd.DataFrame({"elasticity_min": stab_wide.min(axis=1), "elasticity_max": stab_wide.max(axis=1)})
stab_sum["elasticity_range"] = stab_sum["elasticity_max"] - stab_sum["elasticity_min"]
stab_sum["sign_consistent"] = (stab_wide < 0).all(axis=1)
stab_sum["elasticity_n26"] = stab_wide["n-26"] if "n-26" in stab_wide else np.nan
stab_sum["elasticity_n52"] = stab_wide["n-52"] if "n-52" in stab_wide else np.nan
elasticities = elasticities.drop(columns=[c for c in stab_sum.columns if c in elasticities.columns]).merge(stab_sum.reset_index(), on="upc", how="left")
elasticities["stable"] = elasticities["sign_consistent"].fillna(False) & (elasticities["elasticity_range"] <= 0.5 * elasticities["own_price_elasticity"].abs())
print("\nElasticity by training window (n-52 = history without the last 52 weeks, n-26 = without the last 26 weeks):")
display(stab_wide.join(elasticities.set_index("upc")[["descrip", "stable"]]).round(2))
print(f"stable SKUs (same sign everywhere and range <= 50% of |elasticity|): {int(elasticities['stable'].sum())} of {len(elasticities)}")

# ---- 3. endogeneity: Model C (ordinary) vs Model D (control function) ----
if "elasticity_iv" in elasticities.columns:
    cols = ["descrip", "own_price_elasticity", "elasticity_iv", "iv_first_stage_F", "iv_weak", "iv_resid_p"]
    display(elasticities[cols].round(3))
    ok_iv = elasticities["elasticity_iv"].notna()
    print(f"median elasticity: Model C {elasticities.loc[ok_iv, 'own_price_elasticity'].median():.2f} | Model D {elasticities.loc[ok_iv, 'elasticity_iv'].median():.2f}")
    print(f"weak instrument (first-stage F < 10): {int(elasticities['iv_weak'].fillna(False).sum())} of {int(ok_iv.sum())} SKUs")
    print("iv_resid_p < 0.05 means the residual is significant: price is endogenous and Model D is the more credible estimate.")

# ---- 4. plot ----
e = elasticities.dropna(subset=["own_price_elasticity"]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 5.5)); yy = np.arange(len(e))
ax.errorbar(e["own_price_elasticity"], yy, xerr=[e["own_price_elasticity"] - e["ci_low"], e["ci_high"] - e["own_price_elasticity"]], fmt="o", color="tab:blue", capsize=3, label="Model C (95% CI)")
if "elasticity_iv" in e: ax.plot(e["elasticity_iv"], yy + 0.15, "D", color="tab:red", label="Model D (control function)")
if "elasticity_n26" in e: ax.plot(e["elasticity_n26"], yy - 0.15, "s", color="tab:green", ms=5, label="Model C, history without last 26 wks")
if "elasticity_n52" in e: ax.plot(e["elasticity_n52"], yy - 0.3, "^", color="tab:orange", ms=5, label="Model C, history without last 52 wks")
ax.set_yticks(yy); ax.set_yticklabels([d[:28] for d in e["descrip"]]); ax.axvline(0, color="k", lw=.7); ax.legend(fontsize=8)
ax.set_xlabel("own-price elasticity"); ax.set_title("elasticity: confidence, stability and endogeneity check"); plt.tight_layout(); plt.show()


# %% [markdown]
# ## Part 1 · Step 15d — Model cockpit
# Pick one or more SKUs, a date range and the prediction types, and the charts update.
#
# - **Left: actual vs predicted** (units per store per week). Solid line = actual. Dashed = **one-step-ahead** prediction (each week predicted from the past only — the honest in-sample view). Dotted = **smoothed fit** (uses all the data, so it is optimistic). Dots = the **hold-out forecast** for the last 26 weeks, made by a model that never saw those weeks (grey band).
# - **Right: decomposition waterfall.** How the *average week* in the selected range gets from the **base level** (trend only) to the **actual** units, driver by driver: seasonality, distribution, holidays, weather, price, promo (non-price), and unexplained noise. If several SKUs are selected, bars are the **sum** of their per-store units. The split uses the logarithmic-mean (LMDI) method from Step 13d, so the bars add up exactly and do not depend on ordering.
# - Below the charts: WAPE and bias for each selected SKU in the selected range.
#
# It uses `ipywidgets` (works in Jupyter, VS Code and Colab). Without it, a static chart of the first SKU is drawn.

# %%
# ---- prepare the SKU-week table: units, predictions and LMDI contributions for every driver ----
dc["level_adj"]       = dc["level"] + dc["dist_const"]                           # move the distribution constant back into the base level
dc["distribution_c"]  = dc["distribution_effect"] - dc["dist_const"]
drivers = {"seasonal": "seasonal", "distribution": "distribution_c", "holiday": "holiday_effect",
           "weather": "weather_effect", "price": "price_effect", "promo": "promo_effect", "noise": "irregular"}
logs = pd.DataFrame({k: dc[v] for k, v in drivers.items()})

dc["base_units"]   = np.exp(dc["level_adj"])
dc["actual_units"] = np.exp(dc["observed_log"])
total_log = logs.sum(axis=1)                                                      # = log(actual) - log(base)
weight = np.where(total_log.abs() > 1e-9, (dc["actual_units"] - dc["base_units"]) / total_log, dc["base_units"])
for k in drivers:
    dc[f"c_{k}"] = logs[k] * weight                                               # units per store attributed to each driver
dc["pred_1step_units"]   = np.exp(dc["pred_1step_log"])
dc["pred_smooth_units"]  = np.exp(dc["fitted_log"])
dc["pred_holdout_units"] = np.exp(dc["pred_holdout_log"])
dc["date"] = pd.to_datetime(dc["date"])

check = (dc["base_units"] + dc[[f"c_{k}" for k in drivers]].sum(axis=1) - dc["actual_units"]).abs().max()
print(f"waterfall check: base + contributions = actual (max error {check:.2e} units)")

cockpit = dc
names = cockpit.drop_duplicates("upc").set_index("upc")["descrip"].to_dict()
sizes = cockpit.drop_duplicates("upc").set_index("upc")["size"].to_dict()
driver_labels = ["Seasonality", "Distribution", "Holidays", "Weather", "Price", "Promo (non-price)", "Unexplained noise"]

def draw_cockpit(upcs, date_range, show_one, show_smooth, show_hold):
    d = cockpit[cockpit["upc"].isin(upcs) & cockpit["date"].between(date_range[0], date_range[1])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19, 6), gridspec_kw={"width_ratios": [1.6, 1]})
    colors = plt.cm.tab10.colors
    for j, upc in enumerate(upcs):
        g = d[d["upc"] == upc]; col = colors[j % 10]; nm = f"{names[upc]} {sizes[upc]}"
        ax1.plot(g["date"], g["actual_units"], color=col, lw=1.7, label=f"{nm} - actual")
        if show_one:    ax1.plot(g["date"], g["pred_1step_units"], color=col, ls="--", lw=1.1, label=f"{nm} - one-step-ahead")
        if show_smooth: ax1.plot(g["date"], g["pred_smooth_units"], color=col, ls=":", lw=1.4, label=f"{nm} - smoothed fit")
        if show_hold:   ax1.plot(g["date"], g["pred_holdout_units"], color=col, marker="o", ms=3, lw=1.8, alpha=.85, label=f"{nm} - hold-out forecast")
    ho = cockpit.loc[cockpit["pred_holdout_units"].notna(), "date"]
    if len(ho): ax1.axvspan(ho.min(), cockpit["date"].max(), color="grey", alpha=.12)
    ax1.set_ylabel("units per store per week"); ax1.set_title("actual vs predicted (grey band = hold-out period)")
    ax1.legend(fontsize=7, ncol=2, loc="upper left"); ax1.tick_params(axis="x", rotation=25)

    # waterfall: average week of each SKU in the range, summed over the selected SKUs
    cols = ["base_units"] + [f"c_{k}" for k in drivers] + ["actual_units"]
    tot = d.groupby("upc")[cols].mean().sum()
    explained = tot["base_units"] + sum(tot[f"c_{k}"] for k in drivers if k != "noise")
    labels = ["Base level\n(trend)"] + driver_labels[:-1] + ["Explained\nby model", "Unexplained\nnoise", "Actual"]
    deltas = [tot[f"c_{k}"] for k in drivers if k != "noise"]
    running = tot["base_units"]
    ax2.bar(0, running, color="#4c72b0"); ax2.text(0, running, f"{running:.1f}", ha="center", va="bottom", fontsize=9)
    for j, dl in enumerate(deltas, start=1):
        ax2.bar(j, dl, bottom=running, color="#55a868" if dl >= 0 else "#c44e52")
        ax2.text(j, running + max(dl, 0), f"{dl:+.1f}", ha="center", va="bottom", fontsize=9)
        ax2.plot([j - 0.6, j - 0.4], [running, running], color="grey", lw=.8); running += dl
    k_ex = len(deltas) + 1
    ax2.bar(k_ex, explained, color="#8172b2"); ax2.text(k_ex, explained, f"{explained:.1f}", ha="center", va="bottom", fontsize=9)
    nz = tot["c_noise"]
    ax2.bar(k_ex + 1, nz, bottom=explained, color="#55a868" if nz >= 0 else "#c44e52"); ax2.text(k_ex + 1, explained + max(nz, 0), f"{nz:+.1f}", ha="center", va="bottom", fontsize=9)
    ax2.bar(k_ex + 2, tot["actual_units"], color="#4c72b0"); ax2.text(k_ex + 2, tot["actual_units"], f"{tot['actual_units']:.1f}", ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(range(len(labels))); ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax2.margins(y=0.15); ax2.set_ylabel("units per store per week (sum of selected SKUs)")
    ax2.set_title(f"decomposition waterfall - average week, {pd.Timestamp(date_range[0]):%b %Y} to {pd.Timestamp(date_range[1]):%b %Y}")
    plt.tight_layout(); plt.show()

    rows = []
    for upc in upcs:
        g = d[d["upc"] == upc]
        a, p1, ph = g["actual_units"].values, g["pred_1step_units"].values, g["pred_holdout_units"].values
        mh = ~(np.isnan(a) | np.isnan(ph))
        rows.append({"SKU": f"{names[upc]} {sizes[upc]}", "WAPE one-step-ahead": wape_nan(a, p1), "WAPE hold-out": wape_nan(a, ph),
                     "bias hold-out": (ph[mh].sum() / a[mh].sum() - 1) if mh.sum() else np.nan, "weeks in range": int(len(g))})
    return pd.DataFrame(rows).set_index("SKU")


# %%
cockpit_upcs = list(names)
all_dates = list(pd.DatetimeIndex(sorted(cockpit["date"].unique())))
try:
    import ipywidgets as widgets
    from IPython.display import display, clear_output

    w_sku   = widgets.SelectMultiple(options=[(f"{names[u]} {sizes[u]}", u) for u in cockpit_upcs], value=(cockpit_upcs[0],),
                                     rows=min(12, len(cockpit_upcs)), description="SKUs", layout=widgets.Layout(width="430px"))
    w_dates = widgets.SelectionRangeSlider(options=[(d.strftime("%Y-%m-%d"), d) for d in all_dates], index=(0, len(all_dates) - 1),
                                           description="Dates", layout=widgets.Layout(width="720px"))
    w_one    = widgets.Checkbox(value=True,  description="one-step-ahead")
    w_smooth = widgets.Checkbox(value=False, description="smoothed fit (optimistic)")
    w_hold   = widgets.Checkbox(value=True,  description="hold-out forecast")
    b_all    = widgets.Button(description="select all SKUs")
    out = widgets.Output()

    def refresh(_=None):
        with out:
            clear_output(wait=True)
            if not w_sku.value:
                print("select at least one SKU"); return
            metrics = draw_cockpit(list(w_sku.value), w_dates.value, w_one.value, w_smooth.value, w_hold.value)
            display(metrics.round(3))

    def select_all(_):
        w_sku.value = tuple(cockpit_upcs)

    b_all.on_click(select_all)
    for w in (w_sku, w_dates, w_one, w_smooth, w_hold):
        w.observe(refresh, names="value")
    display(widgets.VBox([widgets.HBox([widgets.VBox([w_sku, b_all]), widgets.VBox([w_dates, widgets.HBox([w_one, w_smooth, w_hold])])]), out]))
    refresh()
except ImportError:
    print("ipywidgets not installed: showing a static cockpit for the first SKU (pip install ipywidgets for the interactive version)")
    display(draw_cockpit([cockpit_upcs[0]], (all_dates[0], all_dates[-1]), True, False, True).round(3))


# %% [markdown]
# ### 15b — Sanity-check the elasticities
# Before optimising prices, the elasticities must be believable: **negative**, **significant**, and in a plausible range (soft drinks are typically around −1 to −4). If many are positive or tiny, the model is probably picking up promo timing instead of true price response (the "endogeneity" problem described below).

# %%
usable = elasticities[elasticities["converged"] & elasticities["price_coef_available"]]
n = len(usable)
print(f"SKUs with a converged model and a price coefficient: {n} of {len(elasticities)}")
print(f"negative elasticity:                 {(usable['own_price_elasticity'] < 0).sum()}/{n}")
print(f"negative AND significant (p<0.05):   {((usable['own_price_elasticity'] < 0) & (usable['p_value'] < 0.05)).sum()}/{n}")
print(f"in plausible band [-6, -0.2]:        {usable['own_price_elasticity'].between(-6, -0.2).sum()}/{n}")
print(f"median elasticity:                   {usable['own_price_elasticity'].median():.2f}")
print("(the elasticity chart is in Step 15a above)")


# %% [markdown]
# ### Part 1 · Step 15c — Does the elasticity make business sense? (profit-maximising margin check)
# For constant elasticity ε and constant cost, the profit-maximising margin is **−1/ε** (the Lerner rule). So an elasticity of −5 implies an optimal margin of 20%. If the retailer's actual margins are in the same area, the elasticity is believable and the optimiser won't produce wild price changes. If the implied optimal margin is far above the actual margin, the elasticity may be overstated: promos in this data also come with ads and displays, which the price coefficient picks up. (Also: `PROFIT` in Dominick's is based on average acquisition cost, not replacement cost, so margins are approximate.)

# %%
lerner = elasticities[["upc", "descrip", "own_price_elasticity", "avg_margin_pct"]].copy()
lerner["implied_optimal_margin_pct"] = -100 / lerner["own_price_elasticity"]
lerner["gap_points"] = lerner["implied_optimal_margin_pct"] - lerner["avg_margin_pct"]
display(lerner.round(2))
print(f"average gap (implied optimal minus actual margin): {lerner['gap_points'].mean():+.1f} percentage points")


# %% [markdown]
# ## Part 1 · Step 16 — Save the outputs for Part 2
# These files feed the MILP price optimiser: elasticities (demand response), unit costs, and the baseline volume from the decomposition.

# %%
elasticities.to_csv(PROCESSED / "ucm_elasticities.csv", index=False)
dc.to_csv(PROCESSED / "ucm_decomposition_sku_week.csv", index=False)       # includes predictions and LMDI waterfall contributions
status.to_csv(PROCESSED / "ucm_fit_status.csv", index=False)
print("saved in", PROCESSED.resolve())
for p in sorted(PROCESSED.iterdir()):
    print(" -", p.name, f"({p.stat().st_size/1e3:.0f} KB)")


# %% [markdown]
# ## What to remember (limitations)
# - **Endogeneity:** Dominick's chose prices and promos knowing demand was coming. Model D (cost as instrument) is a robustness check, not a proof: acquisition cost also moves with manufacturer trade deals tied to promotions. Large gaps between Model C and Model D mean the elasticity is sensitive to this.
# - **Chain-level averaging** hides store/zone price differences; the store-level data can be used in a later panel model.
# - **Not modelled:** post-promo dips and stockpiling, competitor stores' prices, unrecorded ads/displays (the manual warns the `SALE` code is applied inconsistently).
# - **Zero-sales weeks and gaps** are treated as unobserved weeks, not as data (see `GAP_POLICY`).
# - **Weather** is reanalysis data for central Chicago; the anomaly is computed against the sample's own annual cycle (a small look-ahead).
# - **Data are from 1989–1997**: this demonstrates the *method*, not today's prices.

# %% [markdown]
# # RGM Pricing Capstone — Part 2: Deep Learning Demand Model (PyTorch)
# **Course requirement met here:** a neural network **trained from scratch** (PyTorch), compared against baselines.
#
# **The idea.** A plain neural network can fit sales well and still learn *nonsense price behaviour* (for example "demand goes up when price goes up"), which would break any price optimiser. So we compare:
#
# | Model | What it is |
# |---|---|
# | **Monotone price-aware net** (our model) | `log demand = base(…) + gain_sku × f(price, promo, competitor price)` where `f` is built from **non-negative weights and increasing activations**, so demand can **never rise when own price rises** (and never falls when a competitor's price rises). |
# | **Unconstrained MLP** | Same inputs, ordinary network, no sign rules. |
# | **Ablation: no price inputs** | The monotone net with price/promo inputs switched off: shows how much price information is worth. |
# | **XGBoost, monotone and unconstrained** | Gradient-boosted trees as a strong tabular benchmark; XGBoost also supports monotone constraints, so it is a fair rival to our network. |
#
# **What was tightened in this version**
# - **Training-only preprocessing:** every centring and scaling statistic (SKU averages, price centring, competitor-price centring, weather and feature scaling) now comes from the **training rows only**.
# - **Training diagnostics:** NaN losses, runs that never early-stopped, and runs that stopped immediately are detected and reported; bad runs are discarded.
# - **Gradient-based monotonicity tests:** autograd checks that the sign rule really holds, on the data **and** on a wide random grid far outside it.
# - **Honest uncertainty:** the spread across training seeds is *training variability*, not a statistical confidence interval, and is labelled that way.
#
# **Evaluation matches the UCM test:** the last **26 observed weeks** of every SKU are held out and forecast *without seeing recent sales* (only the sales of the same week a year earlier, `lag_52`). Price, promo, holiday and weather are supplied as known drivers.
#
# | Step | What happens |
# |---|---|
# | 1–2 | Libraries, settings, load the Part 1 feature table |
# | 3 | Modelling table and the time split (train / validation / test) |
# | 4 | Training-only scaling and arrays |
# | 5–6 | The network; training with diagnostics |
# | 6b | Gradient-based monotonicity tests |
# | 6c | XGBoost benchmarks |
# | 7 | Accuracy on the 26-week test set |
# | 8 | Price elasticities from every model (and how often the unconstrained ones break the rule) |
# | 9 | Plots and saving the elasticities for the MILP |
#
# > **Note:** run Part 1 first; this part reads `rgm_pricing/data/processed/features_sku_week.csv` (so it can also be re-run on its own later).

# %% [markdown]
# ## Part 2 · Step 1 — Libraries and settings

# %%
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
BASE = Path("rgm_pricing"); PROCESSED = BASE / "data" / "processed"

TEST_WEEKS  = 26                 # last 26 observed weeks of each SKU = test (same as the UCM hold-out)
VAL_WEEKS   = 26                 # the 26 weeks before that = validation (for early stopping)
SEEDS       = [0, 1, 2]          # train every network 3 times and average
MAX_EPOCHS  = 400
PATIENCE    = 40                 # stop if validation loss has not improved for 40 epochs
BATCH_SIZE  = 128
LR          = 3e-3
UCM_FOCUS_WAPE = wape_ucm if "wape_ucm" in globals() else 0.539     # Part 1 Step 14 hold-out WAPE for the focus SKU (0.539 in the first run)

print("torch", torch.__version__, "| cpu is enough for this data size")


# %% [markdown]
# ## Part 2 · Step 2 — Load the feature table
# This is the table Part 1 saved (SKU × week).

# %%
feat = pd.read_csv(PROCESSED / "features_sku_week.csv", parse_dates=["date"])
print(feat.shape, "| SKUs:", feat["upc"].nunique(), "| rows per SKU:", feat.groupby("upc").size().min(), "-", feat.groupby("upc").size().max())
display(feat[["upc", "descrip", "date", "units_per_store", "price", "log_price", "promo_store_share", "distribution", "lag_52"]].head())


# %% [markdown]
# ## Part 2 · Step 3 — Modelling table and time split
# - Keep rows that have `lag_52` and an observed target (zero-sales and unobserved weeks have no target).
# - **Split by time inside each SKU**: last 26 observed weeks = test, the 26 before = validation, everything earlier = train. No random shuffling — that would leak the future.
# - SKU id (0…n-1) is used by the network's embedding.

# %%
HOL_COLS = [c for c in feat.columns if c.startswith("hol_")]
CAL_COLS = [f"{f}_{k}" for k in (1, 2, 3) for f in ("sin", "cos")]

data = feat.dropna(subset=["lag_52", "log_units"]).sort_values(["upc", "week"]).reset_index(drop=True)
data["sku_id"] = data["upc"].astype("category").cat.codes
n_sku = data["sku_id"].nunique()

rank_from_end = data.groupby("upc").cumcount(ascending=False)          # 0 = last observed week of the SKU
data["split"] = np.where(rank_from_end < TEST_WEEKS, "test",
                 np.where(rank_from_end < TEST_WEEKS + VAL_WEEKS, "val", "train"))
print(data["split"].value_counts().to_dict())
print("test period:", data.loc[data["split"] == "test", "date"].min().date(), "->", data.loc[data["split"] == "test", "date"].max().date())


# %% [markdown]
# ## Part 2 · Step 4 — Training-only scaling and arrays
# **Rule: nothing learned from validation or test rows may influence an input.** So every statistic below is computed on the **training rows only**:
#
# - SKU average of log units (the target is the *deviation* from it; same for `lag_52`)
# - SKU average of log price (so `neg_logp = −(log price − training average)`)
# - the **competitor price** for each row = average of the *other* SKUs' training-centred log prices in the same week
# - the mean and standard deviation used to standardise the base inputs (distribution, weather, last year's sales, holidays, calendar)
#
# Two groups of inputs: **base inputs** (unconstrained part) and **monotone inputs** (`−log price`, promo share, competitor price), which are not rescaled so the network's price slope keeps its meaning (change in log units per change in log price).
#
# *Small remaining look-ahead:* the weather anomaly in Part 1 uses a seasonal curve fitted on all years; this is minor and is the same for every model.

# %%
train_mask = data["split"] == "train"

# 1. SKU averages from TRAINING rows only
sku_mean = data[train_mask].groupby("sku_id")["log_units"].mean()
lp_mean  = data[train_mask].groupby("sku_id")["log_price"].mean()
data["y"]        = data["log_units"] - data["sku_id"].map(sku_mean)
data["lag52_c"]  = data["lag_52"] - data["sku_id"].map(sku_mean)
data["neg_logp"] = -(data["log_price"] - data["sku_id"].map(lp_mean))

# 2. competitor price: average training-centred log price of the OTHER SKUs in the same week
wide = data.pivot(index="week", columns="sku_id", values="log_price") - lp_mean
tot, cnt = wide.sum(axis=1), wide.notna().sum(axis=1)
others = (tot.values[:, None] - wide.fillna(0).values) / np.maximum(cnt.values[:, None] - wide.notna().values, 1)
comp = pd.DataFrame(others, index=wide.index, columns=wide.columns).stack().rename("comp_train").reset_index()
data = data.merge(comp, on=["week", "sku_id"], how="left")
data["comp_train"] = data["comp_train"].fillna(0.0)

# 3. base inputs standardised with TRAINING mean / std
base_cols = ["distribution", "temp_anom", "precip", "lag52_c"] + HOL_COLS + CAL_COLS
mono_cols = ["neg_logp", "promo_store_share", "comp_train"]            # demand is non-decreasing in each of these

train_mask = (data["split"] == "train").values
mu = data.loc[train_mask, base_cols].mean()
sd = data.loc[train_mask, base_cols].std().replace(0, 1)
Xb = ((data[base_cols] - mu) / sd).values.astype("float32")
Xm = data[mono_cols].values.astype("float32")
S  = data["sku_id"].values.astype("int64")
Y  = data["y"].values.astype("float32")
assert not (np.isnan(Xb).any() or np.isnan(Xm).any() or np.isnan(Y).any()), "NaN in model inputs"

idx = {s: np.where(data["split"].values == s)[0] for s in ("train", "val", "test")}
delta = float(np.log(1.01))                         # +1% price step, used for elasticities (Steps 6c and 8)
print({s: len(i) for s, i in idx.items()}, "| base inputs:", Xb.shape[1], "| monotone inputs:", Xm.shape[1])
print("training mean of monotone inputs (should be ~0 for price and competitor price):", dict(zip(mono_cols, Xm[idx['train']].mean(0).round(3))))


# %% [markdown]
# ## Part 2 · Step 5 — The network
# One class, two behaviours (`monotone=True/False`):
#
# ```
# SKU embedding ──┐
# base inputs ────┴─> small MLP ─────────────────────────────┐
#                                                              + ──> predicted log demand (deviation)
# monotone inputs ─> [non-negative weights, tanh] ─> × gain_sku ┘      (price part, only if monotone)
# ```
#
# **How the sign rule is enforced.** Every weight in the price part goes through `softplus`, so it is positive. A positive combination of increasing functions (`tanh`) is increasing. So the price part is non-decreasing in `−log price`, promo share and competitor price. A positive `gain` per SKU lets each SKU have its own price sensitivity. A direct linear path is added so steep slopes (elasticity of −4 to −5) are easy to learn. The unconstrained version feeds the same three inputs into an ordinary MLP.

# %%
class DemandNet(nn.Module):
    def __init__(self, n_sku, n_base, n_mono, emb_dim=8, hidden=32, monotone=True):
        super().__init__()
        self.monotone = monotone
        self.emb = nn.Embedding(n_sku, emb_dim)
        self.base = nn.Sequential(nn.Linear(emb_dim + n_base, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        if monotone:
            self.w1 = nn.Parameter(torch.randn(n_mono, 16) * 0.3); self.b1 = nn.Parameter(torch.zeros(16))
            self.w2 = nn.Parameter(torch.randn(16, 16) * 0.3);     self.b2 = nn.Parameter(torch.zeros(16))
            self.w3 = nn.Parameter(torch.randn(16, 1) * 0.3)
            self.w_lin = nn.Parameter(torch.zeros(n_mono, 1))             # direct linear path
            self.gain = nn.Embedding(n_sku, 1); nn.init.constant_(self.gain.weight, 0.5)
        else:
            self.free = nn.Sequential(nn.Linear(emb_dim + n_mono, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, sku, xb, xm):
        e = self.emb(sku)
        out = self.base(torch.cat([e, xb], dim=1)).squeeze(1)
        if self.monotone:
            h = torch.tanh(xm @ F.softplus(self.w1) + self.b1)           # softplus => weights >= 0
            h = torch.tanh(h @ F.softplus(self.w2) + self.b2)
            m = (h @ F.softplus(self.w3)).squeeze(1) + (xm @ F.softplus(self.w_lin)).squeeze(1)
            out = out + F.softplus(self.gain(sku)).squeeze(1) * m
        else:
            out = out + self.free(torch.cat([e, xm], dim=1)).squeeze(1)
        return out

# quick shape check on a dummy batch
net = DemandNet(n_sku, Xb.shape[1], Xm.shape[1])
print("output shape:", net(torch.tensor(S[:5]), torch.tensor(Xb[:5]), torch.tensor(Xm[:5])).shape, "| parameters:", sum(p.numel() for p in net.parameters()))


# %% [markdown]
# ## Part 2 · Step 6 — Train, with diagnostics
# Three network types × three seeds. For each run: Adam, mean-squared error on the (deviation of) log demand, mini-batches and **early stopping** on the validation loss (we keep the weights of the best validation epoch).
#
# **Every run is checked and logged:**
# - `nan_loss` — a loss became NaN/inf: the run is **discarded**
# - `early_stopped` — healthy: validation stopped improving
# - `max_epochs_reached` — early stopping never triggered: validation was still improving (or noisy); the run is kept but **flagged** — consider more epochs or a lower learning rate
# - a best epoch below 5 means the model barely trained: flagged too
#
# For the ablation, price inputs are multiplied by 0 (the network can't see them).

# %%
configs = [("Monotone price-aware", True, 1.0), ("MLP unconstrained", False, 1.0), ("Monotone, no price inputs", True, 0.0)]

tS, tXb, tXm, tY = torch.tensor(S), torch.tensor(Xb), torch.tensor(Xm), torch.tensor(Y)
tr, va = torch.tensor(idx["train"]), torch.tensor(idx["val"])

preds, elast, histories, trained, run_log = {}, {}, {}, {}, []
for name, monotone, price_on in configs:
    preds[name], elast[name], histories[name] = [], [], []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        model = DemandNet(n_sku, Xb.shape[1], Xm.shape[1], monotone=monotone)
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        best_val, best_state, best_epoch, wait, hist = np.inf, None, -1, 0, []
        status = "max_epochs_reached"

        for epoch in range(MAX_EPOCHS):
            model.train()
            perm = tr[torch.randperm(len(tr))]
            for i in range(0, len(perm), BATCH_SIZE):
                b = perm[i:i + BATCH_SIZE]
                loss = F.mse_loss(model(tS[b], tXb[b], tXm[b] * price_on), tY[b])
                opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                tr_loss = F.mse_loss(model(tS[tr], tXb[tr], tXm[tr] * price_on), tY[tr]).item()
                va_loss = F.mse_loss(model(tS[va], tXb[va], tXm[va] * price_on), tY[va]).item()
            if not (np.isfinite(tr_loss) and np.isfinite(va_loss)):
                status = "nan_loss"; break
            hist.append((tr_loss, va_loss))
            if va_loss < best_val - 1e-5:
                best_val, best_state, best_epoch, wait = va_loss, copy.deepcopy(model.state_dict()), epoch, 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    status = "early_stopped"; break

        note = "barely trained: best epoch < 5" if 0 <= best_epoch < 5 else ""
        run_log.append(dict(model=name, seed=seed, epochs_run=len(hist), best_epoch=best_epoch,
                            best_val_mse=best_val if np.isfinite(best_val) else np.nan, status=status, note=note))
        if status == "nan_loss" or best_state is None:
            print(f"{name} seed {seed}: {status} - run discarded"); continue

        model.load_state_dict(best_state); model.eval()
        trained[(name, seed)] = model
        histories[name].append(hist)
        with torch.no_grad():
            preds[name].append(model(tS, tXb, tXm * price_on).numpy())
            xm_up = (tXm * price_on).clone(); xm_up[:, 0] -= delta                   # price +1% -> -log price falls by delta
            elast[name].append(((model(tS, tXb, xm_up) - model(tS, tXb, tXm * price_on)) / delta).numpy())

run_log = pd.DataFrame(run_log)
display(run_log.round(4))
for name in preds:
    if len(preds[name]) == 0:
        raise RuntimeError(f"every training run failed for '{name}' - see the run log above")
    preds[name] = np.mean(preds[name], axis=0)                     # average the valid seeds
n_flag = int((run_log["status"] != "early_stopped").sum() + (run_log["note"] != "").sum())
print(f"runs: {len(run_log)} | discarded (NaN): {int((run_log['status'] == 'nan_loss').sum())} | never early-stopped: {int((run_log['status'] == 'max_epochs_reached').sum())} | flagged: {n_flag}")


# %%
import pickle
torch.save({k: m.state_dict() for k, m in trained.items()}, "trained_models_backup.pt")
with open("part2_results_backup.pkl", "wb") as fh:
    pickle.dump(dict(preds=preds, elast=elast, run_log=run_log, histories=histories), fh)
print("saved: trained_models_backup.pt and part2_results_backup.pkl")


# %% [markdown]
# ## Part 2 · Step 6b — Gradient-based monotonicity test
# Telling the network to be monotone is not the same as *checking* it. For every trained monotone network we compute, with autograd, the **derivative of the prediction with respect to each monotone input** (`−log price`, promo share, competitor price). The rule says all three must be ≥ 0. We test it on:
# - the **real data rows**, and
# - **5,000 random points drawn from a box 50% wider than the data range in every direction** — the optimiser may probe prices the history never saw.
#
# The unconstrained MLP is tested the same way, to show what "no constraint" looks like.

# %%
rng = np.random.default_rng(0)
lo, hi = Xm.min(0), Xm.max(0); span = hi - lo
n_grid = 5000
grid_xm  = rng.uniform(lo - 0.5 * span, hi + 0.5 * span, size=(n_grid, Xm.shape[1])).astype("float32")
grid_sku = rng.integers(0, n_sku, n_grid)
grid_xb  = Xb[rng.integers(0, len(Xb), n_grid)]
tests = {"data rows": (tS, tXb, tXm),
         "wide random grid": (torch.tensor(grid_sku), torch.tensor(grid_xb), torch.tensor(grid_xm))}

mono_rows = []
for (name, seed), model in trained.items():
    if "no price" in name:
        continue
    model.eval()
    for where, (s_, xb_, xm_) in tests.items():
        xm_ = xm_.clone().requires_grad_(True)
        out = model(s_, xb_, xm_)
        grad, = torch.autograd.grad(out.sum(), xm_)               # row-wise d(prediction)/d(each monotone input)
        viol = (grad < -1e-6).float().mean(0).numpy() * 100        # % of rows with a NEGATIVE slope, per input
        mono_rows.append(dict(model=name, seed=seed, tested_on=where,
                              **{f"% negative slope: {c}": v for c, v in zip(mono_cols, viol)}, most_negative_slope=float(grad.min())))
mono_tbl = pd.DataFrame(mono_rows)
display(mono_tbl.round(3))

m_ok = mono_tbl[mono_tbl["model"] == "Monotone price-aware"]
worst = m_ok[[c for c in m_ok.columns if c.startswith("% negative")]].max().max()
print("Monotone price-aware net: worst share of rows with a negative slope =", f"{worst:.3f}%", "-> PASS" if worst == 0 else "-> FAIL (investigate)")
mlp_ok = mono_tbl[mono_tbl["model"] == "MLP unconstrained"]
print("Unconstrained MLP:        worst share of rows with a negative slope =", f"{mlp_ok[[c for c in mlp_ok.columns if c.startswith('% negative')]].max().max():.1f}%")


# %% [markdown]
# ## Part 2 · Step 6c — XGBoost benchmark (monotone and unconstrained)
# A strong tabular benchmark on exactly the same inputs (base inputs + monotone inputs + SKU id). **XGBoost can also be told that the prediction may only increase with certain features** (`monotone_constraints`), so we train it both ways, exactly like the network: constrained on `−log price`, promo share and competitor price, and unconstrained. Early stopping uses the validation rows. If `xgboost` is not installed, the cell falls back to scikit-learn's gradient boosting (which supports the same constraints) and says so.

# %%
# feat_mat = np.column_stack([Xb, Xm, S.astype("float32")])            # base inputs + monotone inputs + SKU id
# n_base, n_mono = Xb.shape[1], Xm.shape[1]
# cons_mono = tuple([0] * n_base + [1] * n_mono + [0])                  # +1 = prediction may only increase with that feature
# cons_free = tuple([0] * len(cons_mono))
# tr_i, va_i = idx["train"], idx["val"]

# tree_preds, tree_elast, tree_info = {}, {}, {}
# for tname, constraints in [("XGBoost monotone", cons_mono), ("XGBoost unconstrained", cons_free)]:
#     try:
#         from xgboost import XGBRegressor
#         mdl = XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
#                            min_child_weight=3, reg_lambda=1.0, monotone_constraints=constraints,
#                            early_stopping_rounds=50, random_state=0, n_jobs=-1)
#         mdl.fit(feat_mat[tr_i], Y[tr_i], eval_set=[(feat_mat[va_i], Y[va_i])], verbose=False)
#         tree_info[tname] = f"xgboost, best iteration {mdl.best_iteration}"
#     except ImportError:
#         from sklearn.ensemble import HistGradientBoostingRegressor
#         mdl = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=4, monotonic_cst=list(constraints), random_state=0)
#         mdl.fit(feat_mat[tr_i], Y[tr_i])
#         tree_info[tname] = "scikit-learn HistGradientBoosting (xgboost not installed; fixed 400 iterations)"
#     tree_preds[tname] = mdl.predict(feat_mat)
#     shifted = feat_mat.copy(); shifted[:, n_base] -= delta            # neg_logp is the first monotone column: price +1%
#     tree_elast[tname] = (mdl.predict(shifted) - tree_preds[tname]) / delta
#     print(f"{tname:24s} -> {tree_info[tname]}")


# %%
# %pip install scikit-learn  # notebook magic (commented out)


# %%
feat_mat = np.column_stack([Xb, Xm, S.astype("float32")])            # base inputs + monotone inputs + SKU id
n_base, n_mono = Xb.shape[1], Xm.shape[1]
cons_mono = tuple([0] * n_base + [1] * n_mono + [0])                  # +1 = prediction may only increase with that feature
cons_free = tuple([0] * len(cons_mono))
tr_i, va_i = idx["train"], idx["val"]

# ---- try to import XGBoost ONCE and keep the real reason if it fails ----
try:
    from xgboost import XGBRegressor
    xgb_error = None
except Exception as err:                                              # not only ImportError: a broken install raises other errors too
    XGBRegressor, xgb_error = None, f"{type(err).__name__}: {err}"
print("XGBoost import:", "OK" if XGBRegressor is not None else f"FAILED -> {xgb_error}")

tree_preds, tree_elast, tree_info = {}, {}, {}
for tname, constraints in [("XGBoost monotone", cons_mono), ("XGBoost unconstrained", cons_free)]:
    if XGBRegressor is not None:
        mdl = XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                           min_child_weight=3, reg_lambda=1.0, monotone_constraints=constraints,
                           early_stopping_rounds=50, random_state=0, n_jobs=-1)
        mdl.fit(feat_mat[tr_i], Y[tr_i], eval_set=[(feat_mat[va_i], Y[va_i])], verbose=False)
        tree_info[tname] = f"xgboost, best iteration {mdl.best_iteration}"
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor
        mdl = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=4, monotonic_cst=list(constraints), random_state=0)
        mdl.fit(feat_mat[tr_i], Y[tr_i])
        tree_info[tname] = f"scikit-learn HistGradientBoosting (xgboost unavailable: {xgb_error})"
    tree_preds[tname] = mdl.predict(feat_mat)
    shifted = feat_mat.copy(); shifted[:, n_base] -= delta            # neg_logp is the first monotone column: price +1%
    tree_elast[tname] = (mdl.predict(shifted) - tree_preds[tname]) / delta
    print(f"{tname:24s} -> {tree_info[tname]}")


# %%
import sys, importlib
importlib.invalidate_caches()
import sklearn
print("scikit-learn", sklearn.__version__, "from", sklearn.__file__)

for name in [m for m in sys.modules if m == "xgboost" or m.startswith("xgboost.")]:
    del sys.modules[name]                      # forget the stale XGBoost so it is imported afresh

import xgboost
print("xgboost", xgboost.__version__, "re-imported")
from xgboost import XGBRegressor
XGBRegressor(n_estimators=2)                   # raises the same ImportError if scikit-learn is still not visible
print("XGBRegressor can be created: OK")


# %% [markdown]
# ## Part 2 · Step 7 — Accuracy on the 26-week test set
# Predictions are turned back into **units per store** (`exp(prediction + SKU training average)`):
# - **WAPE** = total absolute error ÷ total actual units (lower is better)
# - **Bias** = total predicted ÷ total actual − 1
#
# Baseline: **seasonal naive** = same week last year (`exp(lag_52)`).

# %%
test = data.iloc[idx["test"]].copy()
test["actual"] = np.exp(test["log_units"])
test["naive"]  = np.exp(test["lag_52"])
sku_off = test["sku_id"].map(sku_mean).values
for name in preds:
    test[name] = np.exp(preds[name][idx["test"]] + sku_off)
for name in tree_preds:
    test[name] = np.exp(tree_preds[name][idx["test"]] + sku_off)

models = list(preds) + list(tree_preds) + ["naive"]
rows = []
for upc, g in test.groupby("upc"):
    r = {"upc": upc, "name": g["descrip"].iloc[0]}
    for m in models:
        r[f"WAPE {m}"] = np.abs(g["actual"] - g[m]).sum() / g["actual"].sum()
    rows.append(r)
per_sku = pd.DataFrame(rows)
display(per_sku.round(3))

summary = pd.DataFrame({
    "WAPE": {m: np.abs(test["actual"] - test[m]).sum() / test["actual"].sum() for m in models},
    "bias": {m: test[m].sum() / test["actual"].sum() - 1 for m in models},
})
display(summary.round(3))

focus_upc = int((data["units_per_store"] * data["price"]).groupby(data["upc"]).sum().idxmax())     # same rule as the UCM notebook: highest revenue
f_g = test[test["upc"] == focus_upc]
wf = lambda m: np.abs(f_g["actual"] - f_g[m]).sum() / f_g["actual"].sum()
print(f"\nfocus SKU {focus_upc} ({f_g['descrip'].iloc[0]}):")
print(f"  monotone net {wf('Monotone price-aware'):.3f} | MLP {wf('MLP unconstrained'):.3f} | XGBoost monotone {wf('XGBoost monotone'):.3f} | "
      f"XGBoost unconstrained {wf('XGBoost unconstrained'):.3f} | seasonal naive {wf('naive'):.3f} | UCM (Part 1) {UCM_FOCUS_WAPE:.3f}")


# %% [markdown]
# ## Part 2 · Step 8 — Price elasticities from every model
# A neural network or a tree ensemble has no single "elasticity coefficient", so we measure it directly: raise each week's price by 1%, see how much predicted log demand changes, divide by the log price change, and average over the test weeks.
#
# The key check is the **share of observations with the wrong (positive) sign**. For the monotone network and monotone XGBoost it must be **0% by construction**; for the unconstrained models it shows how often an ordinary model breaks the rule.
#
# *"seed std"* is the standard deviation of the elasticity **across training seeds**: it measures how much the *training procedure* moves the answer. It is **not** a statistical confidence interval (it ignores sampling error in the data), so it is never used as one downstream.

# %%
ucm_el = pd.read_csv(PROCESSED / "ucm_elasticities.csv")[["upc", "own_price_elasticity"]].rename(columns={"own_price_elasticity": "UCM"})
test_mask = data["split"].values == "test"
el_models = ["Monotone price-aware", "MLP unconstrained", "XGBoost monotone", "XGBoost unconstrained"]

el_tab = pd.DataFrame({"upc": data.loc[test_mask, "upc"].values})
for name in ["Monotone price-aware", "MLP unconstrained"]:
    stack = np.array(elast[name])[:, test_mask]                  # (valid seeds, test rows)
    el_tab[name] = stack.mean(0)
    el_tab[name + " seed_std"] = stack.std(0)                    # training variability across seeds, per row
for name in tree_elast:
    el_tab[name] = tree_elast[name][test_mask]

by_sku = el_tab.groupby("upc")[el_models].mean()
by_sku["Monotone seed_std"] = el_tab.groupby("upc")["Monotone price-aware seed_std"].mean()
wrong = el_tab.groupby("upc")[el_models].agg(lambda s: (s > 0).mean() * 100).add_suffix(" %wrong sign")
by_sku = by_sku.join(wrong).reset_index().merge(ucm_el, on="upc", how="left")
by_sku["name"] = by_sku["upc"].map(data.drop_duplicates("upc").set_index("upc")["descrip"])
display(by_sku[["upc", "name", "UCM"] + el_models + ["Monotone seed_std"]].round(2))

print("share of test rows with a POSITIVE (wrong-sign) elasticity:")
for m in el_models:
    print(f"  {m:24s} {(el_tab[m] > 0).mean():6.1%}")
print("median elasticity -> UCM {:.2f} | ".format(by_sku["UCM"].median()) + " | ".join(f"{m} {by_sku[m].median():.2f}" for m in el_models))


# %% [markdown]
# ## Part 2 · Step 9 — Plots and saving the elasticities for the MILP

# %%
fig, ax = plt.subplots(1, 3, figsize=(18, 4.2))
for name in histories:
    if not histories[name]: continue
    h = np.array([np.pad(np.array(x), ((0, MAX_EPOCHS - len(x)), (0, 0)), mode="edge") for x in histories[name]]).mean(0)
    ax[0].plot(h[:, 1], label=name)
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("validation MSE"); ax[0].set_title("learning curves (validation)"); ax[0].legend()

ax[1].plot(f_g["date"], f_g["actual"], "o-", ms=3, label="actual")
for m, ls in [("Monotone price-aware", "-"), ("MLP unconstrained", "-"), ("XGBoost monotone", "-")]:
    ax[1].plot(f_g["date"], f_g[m], ls, label=m)
ax[1].plot(f_g["date"], f_g["naive"], "--", label="seasonal naive")
ax[1].set_title(f"test weeks - {f_g['descrip'].iloc[0]}"); ax[1].legend(fontsize=8); ax[1].tick_params(axis="x", rotation=30)

x = np.arange(len(by_sku)); w = 0.2
for k, (col, lab) in enumerate([("UCM", "UCM"), ("Monotone price-aware", "Monotone net"), ("XGBoost monotone", "XGBoost monotone"), ("MLP unconstrained", "MLP")]):
    ax[2].bar(x + (k - 1.5) * w, by_sku[col], w, label=lab)
ax[2].axhline(0, color="k", lw=.6); ax[2].set_xticks(x); ax[2].set_xticklabels(by_sku["name"].str[:12], rotation=60, ha="right")
ax[2].set_title("own-price elasticity by method"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.show()

out = by_sku[["upc", "Monotone price-aware", "Monotone seed_std", "XGBoost monotone"]].rename(columns={
    "Monotone price-aware": "nn_elasticity_monotone",
    "Monotone seed_std": "nn_elasticity_seed_std",          # training variability, NOT a confidence interval
    "XGBoost monotone": "xgb_elasticity_monotone"})
out.to_csv(PROCESSED / "nn_elasticities.csv", index=False)
print("saved", PROCESSED / "nn_elasticities.csv", "(Part 3 can use these instead of the UCM elasticities)")


# %% [markdown]
# ## How to read the results
# - **Accuracy:** a good result is the monotone net beating *seasonal naive* and the "no price inputs" ablation clearly (the gap is the value of price information). The unconstrained models may fit equally well or slightly better — the point of the constraint is **sensible, optimiser-safe elasticities**, not necessarily a lower error.
# - **Monotonicity test:** the monotone network must show **0%** negative slopes on both the data and the wide random grid. Any other value is a bug.
# - **Elasticities:** compare with the UCM column. Agreement between very different model families is reassuring; large disagreement means the elasticity is model-dependent and Part 3's gate will treat it with caution.
# - **Wrong-sign share:** anything above 0% for an unconstrained model shows it can produce price behaviour an optimiser would exploit.
# - **Training log:** check Step 6 for discarded or never-early-stopped runs before trusting an average.
#
# **Limits.** One shared network for the SKUs trained on about 150 rows each; results vary with the seed. No recent-sales inputs are used (to match the 26-week-ahead UCM test), so the network can drift from the current sales level. The same endogeneity caveat applies as for the UCM: promo price cuts also carried ads and displays that the data does not record.

# %% [markdown]
# # RGM Pricing Capstone — Part 3: MILP Price Optimisation
# **Input:** the elasticities from Part 1 (`ucm_elasticities.csv`, optionally Part 2's `nn_elasticities.csv`) and the run metadata saved by Part 1.
# **Goal:** choose one price per SKU from a discrete **price ladder** to maximise weekly profit, subject to retail guardrails.
#
# **Why a MILP (mixed-integer linear program)?** Each SKU gets a ladder of candidate prices (for example −10% … +10% in 1% steps). A binary variable `x[i,k] = 1` means "SKU *i* uses ladder point *k*". Profit, revenue and volume at every ladder point are **numbers computed in advance** from the demand curve, so the objective and every guardrail are **linear in the binaries**. That makes the problem solvable to proven optimality with a standard solver (HiGHS, via `scipy.optimize.milp`).
#
# **Demand curve:** constant elasticity, `units(p) = Q0 · (p / p0)^ε`.
#
# **What was tightened in this version**
# - **Elasticity gate first:** an SKU is only optimised if its elasticity passes explicit checks (finite, elastic, converged, significant, stable). Others are **frozen at today's price** and reported, never silently trusted.
# - **Store count read from disk** (`run_metadata.json` from Part 1), never a hard-coded fallback.
# - **Pairs identified from product data:** price-parity groups and the price-pack ladder are built from the parsed **pack size, unit size and product line**, not from hard-coded UPC codes or price levels, and every rule is validated against today's prices before use.
# - **Per-SKU volume safeguard** on top of the category volume floor.
# - **Infeasible or timed-out solves are handled:** a feasibility pre-check, a diagnosis of which rule family causes infeasibility, and explicit solver status everywhere.
#
# | Step | What happens |
# |---|---|
# | 1 | Load elasticities and metadata, settings |
# | 1b | **Elasticity validation gate** |
# | 2 | SKU economics today |
# | 3 | One demand and profit curve |
# | 4 | Price ladder, matrices and per-SKU masks |
# | 5 | Check the ladder against the textbook optimum |
# | 5b | **Build and validate price-pack and parity rules from product sizes** |
# | 6 | The MILP: feasibility pre-check, solve, diagnose |
# | 7 | Scenarios and the effect of the per-SKU safeguard |
# | 8 | Robustness to the elasticity |
# | 9 | Save |

# %% [markdown]
# ## Part 3 · Step 1 — Libraries, inputs and settings

# %%
import json, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)

BASE = Path("rgm_pricing")
PROCESSED = BASE / "data" / "processed"
ELAS_FILE = PROCESSED / "ucm_elasticities.csv"         # written by Part 1 Step 16
META_FILE = PROCESSED / "run_metadata.json"            # written by Part 1 Step 9d

ELASTICITY_SOURCE = "ucm"      # "ucm" = UCM coefficients | "nn" = monotone neural network (Part 2)

LADDER_MIN, LADDER_MAX, LADDER_STEP = -0.10, +0.10, 0.01   # allowed price change vs today
MIN_MARGIN          = 0.10     # never price below 10% gross margin
PARITY_PCT          = 0.03     # SKUs with the same pack format stay within 3% of each other
PACK_DISCOUNT       = 0.05     # a larger pack must be >= 5% cheaper per ounce than the next smaller pack of the same line
SKU_MAX_VOLUME_DROP = 0.20     # no single SKU may lose more than 20% of its volume
N_STORES_OVERRIDE   = None     # leave None: the store count comes from Part 1

# ---- store count: read from Part 1, never guess ----
if not META_FILE.exists():
    raise FileNotFoundError(f"{META_FILE} is missing. Run Part 1 (Step 9d) first. "
                            "If you really must run Part 3 alone, set N_STORES_OVERRIDE to the real number of stores.")
meta = json.load(open(META_FILE))
N_STORES = int(N_STORES_OVERRIDE) if N_STORES_OVERRIDE else int(meta["n_stores_recent"])
print(f"stores: {N_STORES}  (median over the last 26 weeks of the modelled series, ending {meta['modelled_last_date']}; gap policy in Part 1: {meta['gap_policy']})")

# ---- elasticities ----
el = pd.read_csv(ELAS_FILE)
if ELASTICITY_SOURCE == "nn":
    nn_el = pd.read_csv(PROCESSED / "nn_elasticities.csv")
    el = el.merge(nn_el, on="upc", how="left")
    el["ucm_elasticity"] = el["own_price_elasticity"]
    el["own_price_elasticity"] = el["nn_elasticity_monotone"]
    for c in ("ci_low", "ci_high", "p_value", "elasticity_iv"):    # a neural net has no statistical CI; seed spread is NOT one
        if c in el.columns: el[c] = np.nan
print(len(el), "SKUs loaded | elasticity source:", ELASTICITY_SOURCE)
display(el[["upc", "descrip", "avg_price", "avg_unit_cost", "avg_margin_pct", "avg_units_per_store", "own_price_elasticity"]].round(3))


# %% [markdown]
# ## Part 3 · Step 1b — Elasticity validation gate (before any optimisation)
# The optimiser exploits whatever elasticity it is given, so a bad elasticity gives a confidently wrong price. Each SKU must pass these **blocking** checks (a check is skipped, and reported as skipped, if the column does not exist in the file):
#
# | Check | Why |
# |---|---|
# | finite | a number must exist |
# | elastic (ε ≤ −1) | with −1 < ε < 0 profit rises with price forever and the optimiser would always pick the cap |
# | model converged and price coefficient available | the UCM fit worked (UCM source only) |
# | significant (p ≤ 0.05) | the coefficient is distinguishable from zero |
# | stable across training windows | same sign and a similar size when the model is re-fitted on shorter histories (Part 1 Step 15a) |
# | EDA verdict is not NOT_READY | the SKU’s data passed the readiness scorecard of Part 1 Step 11b (enough history, price identification, no exact collinearity) |
#
# **Warnings** (reported, not blocking): the endogeneity-adjusted estimate (Model D) differs by more than 50%; weak instrument; (NN source) UCM and network disagree by more than 50%.
#
# SKUs that fail are **frozen at today's price**: they stay in the volume and parity rules but the optimiser cannot move them.

# %%
eps = el["own_price_elasticity"]
checks = {"finite": np.isfinite(eps), "elastic (<= -1)": eps <= -1.0}
skipped = []

if ELASTICITY_SOURCE == "ucm" and {"converged", "price_coef_available"} <= set(el.columns):
    checks["converged + coefficient"] = el["converged"].fillna(False).astype(bool) & el["price_coef_available"].fillna(False).astype(bool)
else: skipped.append("converged + coefficient")
if "p_value" in el.columns and el["p_value"].notna().any():
    checks["significant (p<=0.05)"] = el["p_value"].fillna(1.0) <= 0.05
else: skipped.append("significance")
if ELASTICITY_SOURCE == "ucm" and "stable" in el.columns:
    checks["stable across windows"] = el["stable"].fillna(False).astype(bool)
else: skipped.append("stability")

warns = {}
if "elasticity_iv" in el.columns and el["elasticity_iv"].notna().any():
    warns["IV estimate differs >50%"] = ((el["elasticity_iv"] - eps).abs() > 0.5 * eps.abs()).fillna(False)
if "iv_weak" in el.columns:
    warns["weak instrument"] = el["iv_weak"].fillna(False).astype(bool)
if ELASTICITY_SOURCE == "nn" and "ucm_elasticity" in el.columns:
    warns["UCM vs NN differ >50%"] = ((el["ucm_elasticity"] - eps).abs() > 0.5 * eps.abs()).fillna(False)

# ---- EDA scorecard from Part 1 Step 11b: NOT_READY SKUs are blocked, CAUTION SKUs are reported with their flags ----
eda_file = PROCESSED / "eda_scorecard.csv"
eda_flags_col = pd.Series("", index=el.index)
if eda_file.exists():
    eda_sc = el[["upc"]].merge(pd.read_csv(eda_file)[["upc", "verdict", "n_warn", "flags"]], on="upc", how="left")
    checks["EDA verdict is not NOT_READY"] = pd.Series((eda_sc["verdict"] != "NOT_READY").to_numpy(), index=el.index)
    warns["EDA verdict is CAUTION"] = pd.Series((eda_sc["verdict"] == "CAUTION").to_numpy(), index=el.index)
    eda_flags_col = pd.Series(eda_sc["flags"].fillna("").to_numpy(), index=el.index)
    print("EDA scorecard loaded:", eda_sc["verdict"].value_counts(dropna=False).to_dict())
else:
    skipped.append("EDA scorecard (run Part 1 Step 11b)")

gate = pd.DataFrame(checks); gate.insert(0, "descrip", el["descrip"].values); gate.insert(0, "upc", el["upc"].values)
gate["eligible"] = gate[list(checks)].all(axis=1)
gate["failed_checks"] = [", ".join(c for c in checks if not gate.loc[i, c]) for i in gate.index]
for k, v in warns.items(): gate["warn: " + k] = v.values
gate["eda_flags"] = eda_flags_col.values
display(gate)

print(f"eligible for optimisation: {int(gate['eligible'].sum())} of {len(gate)}")
if skipped: print("checks skipped (column not in the file):", ", ".join(skipped))
if (~gate["eligible"]).any():
    print("FROZEN at today's price:", "; ".join(f"{r.descrip} [{r.failed_checks}]" for r in gate[~gate["eligible"]].itertuples()))


# %% [markdown]
# ## Part 3 · Step 2 — SKU economics today
# - `p0` = today's price (the average price in the data), `cost` = average unit cost
# - `Q0` = weekly **chain** units = units per store × number of stores (read from Part 1)
# - `eps` = own-price elasticity (frozen SKUs keep `eps = 0`: they are not moved, so it is never used)
#
# Pack size, unit size and product line come from Part 1's product catalogue.

# %%
need = ["pack_count", "unit_oz", "total_oz", "product_line"]
missing_cols = [c for c in need if c not in el.columns]
if missing_cols:
    raise KeyError(f"{missing_cols} missing from {ELAS_FILE.name}: re-run Part 1 Step 16 (this version saves the product catalogue columns).")
if el[need].isna().any().any():
    raise ValueError("some SKUs have no parsed pack size / product line: check Part 1 Step 6b before optimising")

if "size_flag" in el.columns:
    shaky = el.loc[el["size_flag"] != "exact", ["descrip", "size", "size_flag", "total_oz"]]
    if len(shaky):
        print("WARNING: price-pack and parity rules for these SKUs rely on an assumed or guessed size - check them:")
        display(shaky)

sku = el.rename(columns={"descrip": "name", "avg_price": "p0", "avg_unit_cost": "cost", "avg_units_per_store": "units_per_store",
                         "own_price_elasticity": "eps", "ci_low": "eps_ci_low", "ci_high": "eps_ci_high"}).copy()
keep = ["upc", "name", "p0", "cost", "units_per_store", "eps", "eps_ci_low", "eps_ci_high"] + need + (["elasticity_iv"] if "elasticity_iv" in sku.columns else [])
sku = sku[keep].reset_index(drop=True)
sku["eligible"] = gate["eligible"].values
sku["eps"] = np.where(sku["eligible"], sku["eps"], 0.0)
sku["Q0"] = sku["units_per_store"] * N_STORES                     # weekly chain units today
sku["margin0"] = 1 - sku["cost"] / sku["p0"]
sku["profit0"] = (sku["p0"] - sku["cost"]) * sku["Q0"]
sku["revenue0"] = sku["p0"] * sku["Q0"]
n = len(sku)

display(sku[["name", "p0", "cost", "Q0", "margin0", "profit0", "revenue0", "eps", "eligible"]].round(2))
print(f"TODAY (weekly, {N_STORES} stores): units {sku['Q0'].sum():,.0f} | revenue ${sku['revenue0'].sum():,.0f} | profit ${sku['profit0'].sum():,.0f}")
low = sku[sku["margin0"] < MIN_MARGIN]
if len(low): print("NOTE: these SKUs are already below the margin floor, so 'no change' is allowed for them:", list(low["name"]))


# %% [markdown]
# ## Part 3 · Step 3 — What the demand and profit curves look like (one SKU)
# With constant elasticity `ε`, units fall smoothly as price rises. **Profit = (p − cost) × units** first rises (margin grows) and then falls (volume collapses). For constant elasticity the peak has a closed form: `p* = cost · ε / (1 + ε)` (valid for `ε < −1`). Step 5 uses it as a check on the ladder.

# %%
i = int(np.argmax(sku["eligible"].values))                 # first eligible SKU; change to look at another
prices = np.linspace(sku.loc[i, "p0"] * 0.8, sku.loc[i, "p0"] * 1.3, 200)
units  = sku.loc[i, "Q0"] * (prices / sku.loc[i, "p0"]) ** sku.loc[i, "eps"]
profit = (prices - sku.loc[i, "cost"]) * units
p_star = sku.loc[i, "cost"] * sku.loc[i, "eps"] / (1 + sku.loc[i, "eps"])

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(prices, units); ax[0].axvline(sku.loc[i, "p0"], color="grey", ls="--", label="today")
ax[0].set_xlabel("price"); ax[0].set_ylabel("weekly units"); ax[0].set_title(f"demand - {sku.loc[i, 'name']}"); ax[0].legend()
ax[1].plot(prices, profit); ax[1].axvline(sku.loc[i, "p0"], color="grey", ls="--", label="today")
ax[1].axvline(p_star, color="green", ls=":", label=f"analytic optimum {p_star:.2f}")
ax[1].set_xlabel("price"); ax[1].set_ylabel("weekly profit ($)"); ax[1].set_title("profit"); ax[1].legend()
plt.tight_layout(); plt.show()


# %% [markdown]
# ## Part 3 · Step 4 — Price ladder, pre-computed matrices and per-SKU masks
# For every SKU `i` and ladder point `k` we compute in advance: price `P`, units `Q`, profit `PROFIT`, revenue `REV`. A ladder point is **allowed** only if it passes all the per-SKU rules, which are implemented as variable bounds (an excluded point gets upper bound 0):
#
# 1. **margin floor:** margin at that price ≥ `MIN_MARGIN`
# 2. **per-SKU volume safeguard:** units at that price ≥ (1 − `SKU_MAX_VOLUME_DROP`) × today's units
# 3. **gate:** SKUs that failed the elasticity gate may only stay at today's price
# 4. "no change" is always allowed, so doing nothing is always feasible for each SKU

# %%
ladder = np.round(np.arange(LADDER_MIN, LADDER_MAX + 1e-9, LADDER_STEP), 4)
K = len(ladder); k0 = int(np.argmin(np.abs(ladder)))
nv = n * K

cost_c = sku["cost"].values[:, None]; p0_c = sku["p0"].values[:, None]; Q0_c = sku["Q0"].values[:, None]
P = np.round(p0_c * (1 + ladder[None, :]), 2)                                       # (n, K) prices, rounded to the cent
P[:, k0] = sku["p0"].values                                                          # "no change" keeps today's exact price (so today's plan is exactly feasible)
Q = Q0_c * (P / p0_c) ** sku["eps"].values[:, None]                                  # (n, K) units
PROFIT = (P - cost_c) * Q
REV = P * Q

margin_ok = ((P - cost_c) / P) >= MIN_MARGIN
vol_ok    = Q >= (1 - SKU_MAX_VOLUME_DROP) * Q0_c - 1e-9
frozen    = ~sku["eligible"].values

def make_allowed(use_margin=True, use_volume=True, use_gate=True):
    a = np.ones((n, K), dtype=bool)
    if use_margin: a &= margin_ok
    if use_volume: a &= vol_ok
    if use_gate:   a[frozen, :] = False
    a[:, k0] = True                                                                  # "no change" is always allowed
    return a.astype(float)

allowed = make_allowed()
removed = pd.DataFrame({"SKU": sku["name"], "eligible": sku["eligible"],
                        "points removed by margin floor": (~margin_ok & ~frozen[:, None]).sum(1),
                        "points removed by SKU volume safeguard": (~vol_ok & margin_ok & ~frozen[:, None]).sum(1),
                        "points left": allowed.sum(1).astype(int)})
display(removed)
print(f"{n} SKUs x {K} ladder points = {nv} binary variables; no-change index = {k0}; allowed points in total: {int(allowed.sum())}")


# %% [markdown]
# ## Part 3 · Step 5 — Sanity check: does the ladder agree with the textbook optimum?
# Without any coupling constraints each eligible SKU can be solved on its own: take the allowed ladder point with the highest profit. Where the analytic optimum lies inside the ladder range, the pick should land at (or one step from) `p* = cost · ε/(1+ε)`. The *unrestricted* pick (ignoring the per-SKU volume safeguard) is shown too, so you can see what the safeguard costs.

# %%
masked_profit = np.where(allowed > 0, PROFIT, -np.inf)
best_k = masked_profit.argmax(axis=1)
free_k = np.where(make_allowed(use_volume=False) > 0, PROFIT, -np.inf).argmax(axis=1)
check = pd.DataFrame({
    "name": sku["name"], "eligible": sku["eligible"], "p0": sku["p0"],
    "analytic_p_star": np.where(sku["eps"] <= -1, sku["cost"] * sku["eps"] / (1 + sku["eps"]), np.nan),
    "ladder_best_change": ladder[best_k], "without_volume_safeguard": ladder[free_k]})
check["analytic_change"] = check["analytic_p_star"] / check["p0"] - 1
display(check.round(3))
el_ = check["eligible"]
print("eligible SKUs where the analytic optimum is above the +cap:", int((check.loc[el_, "analytic_change"] > LADDER_MAX).sum()),
      "| ladder pick = cap for", int((check.loc[el_, "ladder_best_change"] == LADDER_MAX).sum()),
      "| held back by the SKU volume safeguard:", int((check.loc[el_, "ladder_best_change"] < check.loc[el_, "without_volume_safeguard"]).sum()))


# %% [markdown]
# ## Part 3 · Step 5b — Build and validate price-pack and parity rules from product sizes
# **No hard-coded UPCs.** The rules come from the parsed product data:
#
# - **Price parity:** SKUs with the same **pack format** (pack count × unit size, e.g. `6 x 12.0 oz`) must stay within `PARITY_PCT` of each other.
# - **Price-pack ladder:** within the same **product line** and the same **container size**, a bigger pack must be at least `PACK_DISCOUNT` cheaper **per ounce** than the next smaller pack. Per-ounce prices use the real total ounces (`pack_count × unit_oz`).
#
# **Validation.** Before a rule is used we compare it with *today's* prices. If today's prices already break a rule, the rule is **relaxed to today's level** (it may not get worse) and flagged, otherwise even "do nothing" would be infeasible. Check the two tables below — if a pairing looks wrong, fix the product data in Part 1 (Step 6) rather than the rule.

# %%
sku["format"] = sku["pack_count"].astype(int).astype(str) + " x " + sku["unit_oz"].round(1).astype(str) + " oz"
sku["price_per_oz"] = sku["p0"] / sku["total_oz"]

# ---- price-pack ladder pairs: same product line, same container size, different pack count ----
pack_pairs = []
for line, g in sku.groupby("product_line"):
    for unit, gg in g.groupby(g["unit_oz"].round(1)):
        gg = gg.sort_values("pack_count")
        for small, large in zip(gg.index[:-1], gg.index[1:]):
            if sku.loc[large, "pack_count"] > sku.loc[small, "pack_count"]:
                pack_pairs.append((large, small))
pair_rows = []
for L, S_ in pack_pairs:
    cur = 1 - sku.loc[L, "price_per_oz"] / sku.loc[S_, "price_per_oz"]                 # today's per-ounce discount of the bigger pack
    req = PACK_DISCOUNT if cur >= PACK_DISCOUNT else cur - 1e-6                          # relax to today's level if already violated
    pair_rows.append(dict(product_line=sku.loc[L, "product_line"], larger_pack=f"{sku.loc[L, 'name']} ({sku.loc[L, 'format']})",
                          smaller_pack=f"{sku.loc[S_, 'name']} ({sku.loc[S_, 'format']})",
                          per_oz_larger=sku.loc[L, "price_per_oz"], per_oz_smaller=sku.loc[S_, "price_per_oz"],
                          discount_today=cur, discount_required=req, today_compliant=bool(cur >= PACK_DISCOUNT),
                          ratio=sku.loc[L, "total_oz"] / sku.loc[S_, "total_oz"], L=L, S=S_))
pair_tbl = pd.DataFrame(pair_rows)
print("PRICE-PACK LADDER PAIRS (bigger pack must be cheaper per oz):")
display(pair_tbl.drop(columns=["L", "S"]).round(4) if len(pair_tbl) else "none found")

# ---- parity groups: same pack format ----
parity_rows, parity_pairs = [], []
for fmt, g in sku.groupby("format"):
    if len(g) < 2: continue
    spread = g["p0"].max() / g["p0"].min() - 1
    parity_rows.append(dict(format=fmt, n_skus=len(g), skus="; ".join(g["name"]), spread_today=spread, allowed_spread=max(PARITY_PCT, spread), today_compliant=bool(spread <= PARITY_PCT)))
    for a, b in itertools.combinations(g.index, 2):
        gap_pct = max(PARITY_PCT, abs(sku.loc[a, "p0"] - sku.loc[b, "p0"]) / min(sku.loc[a, "p0"], sku.loc[b, "p0"]))
        parity_pairs.append((a, b, gap_pct * min(sku.loc[a, "p0"], sku.loc[b, "p0"])))
parity_tbl = pd.DataFrame(parity_rows)
print("\nPRICE PARITY GROUPS (same pack format):")
display(parity_tbl.round(4))
n_viol = int((~pair_tbl["today_compliant"]).sum() if len(pair_tbl) else 0) + int((~parity_tbl["today_compliant"]).sum())
print(f"rules already violated by today's prices (relaxed to today's level): {n_viol}")

# ---- turn the rules into linear constraints on the binaries ----
parity_cons, pack_cons = [], []
for a, b, gap in parity_pairs:                                   # |p_a - p_b| <= gap
    row = np.zeros(nv); row[a*K:(a+1)*K] = P[a]; row[b*K:(b+1)*K] = -P[b]
    parity_cons.append(LinearConstraint(row[None, :], lb=[-gap], ub=[gap]))
for r in pair_rows:                                              # p_large/oz_large <= (1-d) * p_small/oz_small
    row = np.zeros(nv); L, S_ = r["L"], r["S"]
    row[L*K:(L+1)*K] = P[L]; row[S_*K:(S_+1)*K] = -(1 - r["discount_required"]) * r["ratio"] * P[S_]
    pack_cons.append(LinearConstraint(row[None, :], lb=[-np.inf], ub=[0.0]))
print(f"constraints built: {len(parity_cons)} parity, {len(pack_cons)} price-pack")


# %% [markdown]
# ## Part 3 · Step 6 — The MILP, step by step
# **Variables:** `x[i,k]` ∈ {0,1}, flattened as index `i*K + k`.
# **Objective:** maximise `Σ PROFIT[i,k] · x[i,k]` (`milp` minimises, so we minimise the negative).
# **Constraint families:** (1) exactly one price per SKU; (2) category **volume floor**; (3) price **parity**; (4) **price-pack** ladder; (5) maximum **number of SKUs that change price**. The margin floor, per-SKU volume safeguard and the gate are variable bounds (Step 4).
#
# Two small helper functions are used here and in Step 7 so the rules are written once.

# %%
A_assign = np.kron(np.eye(n), np.ones((1, K)))
status_names = {0: "optimal", 1: "time/iteration limit", 2: "infeasible", 3: "unbounded", 4: "other"}

def build_constraints(volume_floor, max_changes, drop=()):
    cons = [LinearConstraint(A_assign, lb=np.ones(n), ub=np.ones(n))]                       # 1. one price per SKU
    if "volume" not in drop:
        cons.append(LinearConstraint(Q.flatten()[None, :], lb=[volume_floor * sku["Q0"].sum()], ub=[np.inf]))   # 2. category volume floor
    if "parity" not in drop: cons += parity_cons                                            # 3. price parity
    if "pack" not in drop:   cons += pack_cons                                              # 4. price-pack ladder
    if "changes" not in drop:
        row = np.zeros(nv); row[[i * K + k0 for i in range(n)]] = 1                         # 5. limit on number of SKUs that change
        cons.append(LinearConstraint(row[None, :], lb=[n - max_changes], ub=[n]))
    return cons

def solve_plan(objective, volume_floor, max_changes, drop=(), allowed_mask=None):
    ub = (allowed if allowed_mask is None else allowed_mask).flatten()
    return milp(c=-objective.flatten(), constraints=build_constraints(volume_floor, max_changes, drop),
                integrality=np.ones(nv), bounds=Bounds(np.zeros(nv), ub), options={"time_limit": 60, "mip_rel_gap": 1e-6})
print("helpers defined: build_constraints, solve_plan")


# %%
VOLUME_FLOOR  = 0.90         # base scenario: keep >= 90% of today's category volume
N_MAX_CHANGES = n            # base scenario: any number of SKUs may change

# ---- feasibility pre-check: does 'do nothing' satisfy every constraint? ----
x_now = np.zeros((n, K)); x_now[:, k0] = 1; x_now = x_now.flatten()
bad = []
for j, c in enumerate(build_constraints(VOLUME_FLOOR, N_MAX_CHANGES)):
    val = (np.atleast_2d(c.A) @ x_now)
    if np.any(val < np.atleast_1d(c.lb) - 1e-6) or np.any(val > np.atleast_1d(c.ub) + 1e-6):
        bad.append(j)
print("'do nothing' violates", len(bad), "constraint rows" + ("" if not bad else f" (rows {bad[:10]}...) -> the model may be infeasible; check the rules in Step 5b"))

# ---- solve ----
res = solve_plan(PROFIT, VOLUME_FLOOR, N_MAX_CHANGES)
print("solver status:", res.status, "-", status_names.get(res.status, "?"), "|", res.message)

if res.status == 2 or res.x is None:
    print("\nINFEASIBLE. Diagnosing which rule family is responsible (solving again with one family removed at a time):")
    tests = {"category volume floor": dict(drop=("volume",)), "price parity": dict(drop=("parity",)),
             "price-pack ladder": dict(drop=("pack",)), "limit on number of changes": dict(drop=("changes",)),
             "per-SKU volume safeguard": dict(allowed_mask=make_allowed(use_volume=False)),
             "margin floor": dict(allowed_mask=make_allowed(use_margin=False))}
    for label, kw in tests.items():
        r = solve_plan(PROFIT, VOLUME_FLOOR, N_MAX_CHANGES, **kw)
        print(f"  without {label:28s} -> {'FEASIBLE' if r.status == 0 else status_names.get(r.status, '?')}")
    raise RuntimeError("No feasible plan under these rules. Relax one of the families that restores feasibility (see the list above).")
if res.status == 1:
    print("WARNING: time limit reached - the plan is feasible but NOT proven optimal.")


# %%
x = np.round(res.x).reshape(n, K)
chosen = x.argmax(axis=1)
rec = pd.DataFrame({
    "name": sku["name"], "format": sku["format"], "eligible": sku["eligible"],
    "price_today": sku["p0"], "price_new": P[np.arange(n), chosen],
    "change_%": ladder[chosen] * 100,
    "units_today": sku["Q0"], "units_new": Q[np.arange(n), chosen],
    "profit_today": sku["profit0"], "profit_new": PROFIT[np.arange(n), chosen],
})
rec["units_change_%"] = (rec["units_new"] / rec["units_today"] - 1) * 100
rec["profit_change_%"] = (rec["profit_new"] / rec["profit_today"] - 1) * 100
display(rec.round(2))

tot0 = dict(units=sku["Q0"].sum(), revenue=sku["revenue0"].sum(), profit=sku["profit0"].sum())
tot1 = dict(units=Q[np.arange(n), chosen].sum(), revenue=REV[np.arange(n), chosen].sum(), profit=PROFIT[np.arange(n), chosen].sum())
print(f"{'':10s}{'today':>12s}{'new':>12s}{'change':>9s}")
for m in ("units", "revenue", "profit"):
    print(f"{m:10s}{tot0[m]:12,.0f}{tot1[m]:12,.0f}{(tot1[m]/tot0[m]-1):9.1%}")
print("largest single-SKU volume drop:", f"{rec['units_change_%'].min():.1f}%", f"(safeguard: -{SKU_MAX_VOLUME_DROP:.0%})")


# %% [markdown]
# **Reading the result.** Compare each price change with the unconstrained optimum from Step 5: SKUs held back from it are being held back by a guardrail (volume floor, parity within the pack format, price-pack ladder, per-SKU safeguard or the cap). The total row shows the trade-off the guardrails create.

# %% [markdown]
# ## Part 3 · Step 7 — Scenarios and the effect of the per-SKU safeguard
# **7a. Profit–volume frontier.** The volume floor is the guardrail that matters most to a retailer, so the MILP is re-solved for a range of floors (and for a revenue objective, with any number of changes or at most 4). Infeasible or timed-out solves are recorded with their status, never skipped silently.

# %%
scenarios = []
for floor in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
    for objective_name, objective in (("profit", PROFIT), ("revenue", REV)):
        for n_max in (n, 4):
            r = solve_plan(objective, floor, n_max)
            rec_s = dict(floor=floor, objective=objective_name, max_changes=n_max, status=status_names.get(r.status, "?"))
            if r.x is not None and r.status in (0, 1):
                ch = np.round(r.x).reshape(n, K).argmax(axis=1)
                rec_s.update(units_chg=Q[np.arange(n), ch].sum() / sku["Q0"].sum() - 1, revenue_chg=REV[np.arange(n), ch].sum() / sku["revenue0"].sum() - 1,
                             profit_chg=PROFIT[np.arange(n), ch].sum() / sku["profit0"].sum() - 1, skus_changed=int((ch != k0).sum()),
                             avg_price_chg=float(np.mean(ladder[ch])))
            scenarios.append(rec_s)
sc = pd.DataFrame(scenarios)
print("solver status counts:", sc["status"].value_counts().to_dict())
display(sc[sc["max_changes"] == n].round(3))


# %%
okm = sc["status"].isin(["optimal", "time/iteration limit"])
fr  = sc[okm & (sc["objective"] == "profit") & (sc["max_changes"] == n)]
fr4 = sc[okm & (sc["objective"] == "profit") & (sc["max_changes"] == 4)]
rv  = sc[okm & (sc["objective"] == "revenue") & (sc["max_changes"] == n)]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
ax[0].plot(fr["units_chg"] * 100, fr["profit_chg"] * 100, "o-", label="any number of changes")
if len(fr4): ax[0].plot(fr4["units_chg"] * 100, fr4["profit_chg"] * 100, "s--", label="max 4 SKUs change")
ax[0].axhline(0, color="k", lw=.5); ax[0].axvline(0, color="k", lw=.5)
ax[0].set_xlabel("change in weekly units (%)"); ax[0].set_ylabel("change in weekly profit (%)"); ax[0].set_title("profit-maximising plans: profit vs volume"); ax[0].legend()
ax[1].plot(fr["floor"] * 100, fr["revenue_chg"] * 100, "o-", label="profit objective")
if len(rv): ax[1].plot(rv["floor"] * 100, rv["revenue_chg"] * 100, "s-", label="revenue objective")
ax[1].set_xlabel("volume floor (% of today)"); ax[1].set_ylabel("change in revenue (%)"); ax[1].set_title("revenue under each objective"); ax[1].legend()
plt.tight_layout(); plt.show()


# %% [markdown]
# **7b. What does the per-SKU volume safeguard cost?** The base scenario is re-solved with the safeguard at different strengths (the category floor stays at the base value). A tight safeguard protects individual products but gives up profit; "none" shows what the optimiser would do without it.

# %%
rows = []
for drop in (0.10, 0.20, 0.30, None):
    vol_ok_v = np.ones((n, K), dtype=bool) if drop is None else (Q >= (1 - drop) * Q0_c - 1e-9)
    a = (margin_ok & vol_ok_v); a[frozen, :] = False; a[:, k0] = True
    r = solve_plan(PROFIT, VOLUME_FLOOR, N_MAX_CHANGES, allowed_mask=a.astype(float))
    row = dict(sku_max_volume_drop="none" if drop is None else f"{drop:.0%}", status=status_names.get(r.status, "?"))
    if r.x is not None and r.status in (0, 1):
        ch = np.round(r.x).reshape(n, K).argmax(axis=1)
        row.update(profit_chg=PROFIT[np.arange(n), ch].sum() / sku["profit0"].sum() - 1, units_chg=Q[np.arange(n), ch].sum() / sku["Q0"].sum() - 1,
                   worst_sku_units_chg=(Q[np.arange(n), ch] / sku["Q0"].values - 1).min(), skus_changed=int((ch != k0).sum()))
    rows.append(row)
display(pd.DataFrame(rows).round(3))


# %% [markdown]
# ## Part 3 · Step 8 — Robustness: what if the true elasticity is different?
# The optimiser trusts the elasticity completely. But it was estimated from **temporary promo price cuts** that also came with ads, displays and coupons that are not in the data (the Dominick's manual warns that its `SALE` code is applied inconsistently), and a permanent price change probably has a smaller effect. So we take the recommended prices from Step 6 and **re-evaluate the profit under other elasticities**:
#
# - 50% and 75% of the estimate (less elastic) and the estimate itself
# - the ends of the **95% confidence interval** (UCM source only — a neural network has no statistical interval, and the seed spread is not one)
# - the **endogeneity-adjusted** estimate (Model D, if Part 1 produced it)

# %%
cases = {"50% of estimate": 0.50 * sku["eps"], "75% of estimate": 0.75 * sku["eps"], "estimate used": sku["eps"]}
if ELASTICITY_SOURCE == "ucm" and sku["eps_ci_low"].notna().any():
    cases["UCM 95% CI: less elastic"] = sku["eps_ci_high"].where(sku["eligible"], 0.0)
    cases["UCM 95% CI: more elastic"] = sku["eps_ci_low"].where(sku["eligible"], 0.0)
else:
    print("no statistical confidence interval for this elasticity source: CI cases skipped (use the scale cases)")
if "elasticity_iv" in sku.columns and sku["elasticity_iv"].notna().any():
    cases["endogeneity-adjusted (Model D)"] = sku["elasticity_iv"].where(sku["eligible"] & sku["elasticity_iv"].notna(), sku["eps"])

new_prices = P[np.arange(n), chosen]
rows = []
for label, eps_true in cases.items():
    q_new = sku["Q0"] * (new_prices / sku["p0"]) ** eps_true               # demand under the "true" elasticity
    profit_new = ((new_prices - sku["cost"]) * q_new).sum()
    rows.append(dict(true_elasticity_case=label, units_chg=q_new.sum() / sku["Q0"].sum() - 1, profit_chg=profit_new / sku["profit0"].sum() - 1))
robust = pd.DataFrame(rows).set_index("true_elasticity_case")
display((robust * 100).round(1))

plt.figure(figsize=(9, 3.8))
plt.bar(robust.index, robust["profit_chg"] * 100, color=np.where(robust["profit_chg"] >= 0, "#55a868", "#c44e52"))
plt.axhline(0, color="k", lw=.6); plt.ylabel("profit change vs today (%)"); plt.xticks(rotation=25, ha="right")
plt.title("recommended prices evaluated under different true elasticities"); plt.tight_layout(); plt.show()


# %% [markdown]
# **How to read it:** if the profit change stays positive in every column, the recommendation is robust to the elasticity error. If it turns negative only in the "more elastic" case, the plan is a bet that demand is not *more* price-sensitive than estimated. Note this tests elasticity error only, not whether the model structure is right. A prudent next step is a small store test before a chain-wide change (the Dominick's data itself came from such store experiments).

# %% [markdown]
# ## Part 3 · Step 9 — Save

# %%
rec.to_csv(PROCESSED / "milp_recommended_prices.csv", index=False)
sc.to_csv(PROCESSED / "milp_scenarios.csv", index=False)
gate.to_csv(PROCESSED / "milp_validation_gate.csv", index=False)
print("saved:", PROCESSED.resolve())


# %% [markdown]
# ## Limits of this model (read before presenting)
# - **One typical week.** Every number is per week at average baseline demand. A multi-week version would use the UCM baseline and seasonal index by week, and add limits on week-to-week price changes.
# - **No cross-price effects.** The UCM cross-price coefficients were insignificant or inconsistent, so each SKU's demand responds only to its own price. The parity rule keeps related SKUs moving together, which limits this simplification.
# - **Constant elasticity** means no price thresholds, no stockpiling, and no post-promo dips.
# - **Cost** is Dominick's average acquisition cost, not replacement cost.
# - **Frozen SKUs** (failed gate) are held at today's price; their cost to the plan is whatever profit they would have added.
# - **Not validated against reality.** You can only test the plan through the model; there is no ground truth for the optimised prices. State this in the report.

# %% [markdown]
#
