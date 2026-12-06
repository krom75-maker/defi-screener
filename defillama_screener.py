import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

# =============================================================================
# НАСТРОЙКИ СКРИНЕРА (ПОРОГИ НАШЕГО СВЕТОФОРА)
# =============================================================================
MIN_REV_30D_USD = 100_000          # Предфильтр: от $100k выручки/мес (~$1.2M/год)
EXCLUDE_CATEGORIES = {"CEX", "Chain"}  # Исключить CEX и L1-сети (оставьте пустым set(), если нужны все)

# Пороги светофора
FDV_GREEN_MIN = 50_000_000         # $50M
FDV_GREEN_MAX = 1_500_000_000      # $1.5B
FDV_YELLOW_MAX = 5_000_000_000     # $5B

PS_GREEN_MAX = 15.0                # FDV / Ann. Revenue <= 15x
PS_YELLOW_MAX = 40.0               # 15x - 40x

TAKE_RATE_GREEN_MIN = 0.15         # >= 15% (Revenue / Fees)
TAKE_RATE_YELLOW_MIN = 0.05        # 5% - 15%

MCAP_FDV_GREEN_MIN = 0.55          # >= 55% токенов в обороте
MCAP_FDV_YELLOW_MIN = 0.30         # 30% - 55%

UNLOCKS_GREEN_MAX = 20.0           # <= 20% инфляции к обороту за 12 мес.
UNLOCKS_YELLOW_MAX = 35.0

# Необязательные параметры
COINGECKO_DEMO_KEY = os.getenv("COINGECKO_DEMO_KEY", "")  # Бесплатный ключ CG (если нужен выше лимит)
OVERRIDES_CSV = "overrides.csv"    # Опционально: ручные incentives_1y_usd и unlocks_12m_pct
OUTPUT_CSV = "screener_results.csv"

LLAMA_BASE = "https://api.llama.fi"
CG_BASE = "https://api.coingecko.com/api/v3"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "DeFi-Fundamental-Screener/1.0"})


def fetch_json(url: str, params: Optional[dict] = None, headers: Optional[dict] = None, retries: int = 4) -> Any:
    """GET-запрос с экспоненциальной паузой при 429/5xx."""
    for attempt in range(retries):
        resp = SESSION.get(url, params=params, headers=headers, timeout=45)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = 2 ** (attempt + 1)
            print(f"  [retry {attempt + 1}/{retries}] HTTP {resp.status_code} от {url}, жду {wait}с...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
    raise RuntimeError(f"Не удалось получить данные после {retries} попыток: {url}")


def load_protocols_meta() -> tuple[dict, dict, dict, dict]:
    """
    Загружает /protocols и строит единый индекс по gecko_id,
    чтобы корректно склеивать версии одного протокола (напр. Aave V2 + V3).
    """
    print("1/4 Загрузка списка протоколов DefiLlama...")
    raw = fetch_json(f"{LLAMA_BASE}/protocols")

    slug_to_gecko: Dict[str, str] = {}
    id_to_gecko: Dict[str, str] = {}
    parent_to_gecko: Dict[str, str] = {}
    meta_by_gecko: Dict[str, Dict[str, Any]] = {}

    for p in raw:
        gecko_id = p.get("gecko_id")
        slug = p.get("slug")
        pid = str(p.get("id", ""))
        parent = p.get("parentProtocol")

        if gecko_id:
            if slug:
                slug_to_gecko[slug] = gecko_id
            if pid:
                id_to_gecko[pid] = gecko_id
            if parent:
                parent_to_gecko[parent] = gecko_id

            entry = meta_by_gecko.setdefault(
                gecko_id,
                {
                    "name": p.get("name") or gecko_id,
                    "symbol": p.get("symbol") or "",
                    "category": p.get("category") or "",
                    "tvl_usd": 0.0,
                    "mcap_llama": 0.0,
                },
            )
            entry["tvl_usd"] += float(p.get("tvl") or 0.0)
            entry["mcap_llama"] = max(entry["mcap_llama"], float(p.get("mcap") or 0.0))
            if not entry["symbol"] and p.get("symbol"):
                entry["symbol"] = p["symbol"]
            if not entry["category"] and p.get("category"):
                entry["category"] = p["category"]

    return slug_to_gecko, id_to_gecko, parent_to_gecko, meta_by_gecko


def fetch_llama_metric(
    data_type: str,
    slug_to_gecko: dict,
    id_to_gecko: dict,
    parent_to_gecko: dict,
) -> Dict[str, Dict[str, float]]:
    """Выгружает overview/fees для dailyFees | dailyRevenue | dailyHoldersRevenue и суммирует по gecko_id."""
    params = {
        "excludeTotalDataChart": "true",
        "excludeTotalDataChartBreakdown": "true",
        "dataType": data_type,
    }
    data = fetch_json(f"{LLAMA_BASE}/overview/fees", params=params)
    agg: Dict[str, Dict[str, float]] = defaultdict(lambda: {"24h": 0.0, "30d": 0.0, "1y": 0.0})
    seen_slugs = set()

    for item in data.get("protocols", []):
        slug = item.get("slug") or ""
        pid = str(item.get("defillamaId", ""))
        parent = item.get("parentProtocol") or ""

        gecko_id = slug_to_gecko.get(slug) or id_to_gecko.get(pid) or parent_to_gecko.get(parent)
        if not gecko_id:
            continue

        # Защита от двойного учета одного и того же адаптера
        dedup_key = (gecko_id, slug or pid)
        if dedup_key in seen_slugs:
            continue
        seen_slugs.add(dedup_key)

        agg[gecko_id]["24h"] += float(item.get("total24h") or 0.0)
        agg[gecko_id]["30d"] += float(item.get("total30d") or 0.0)
        agg[gecko_id]["1y"] += float(item.get("total1y") or 0.0)

    return agg


def fetch_coingecko_markets(gecko_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Батчами запрашивает цену, Market Cap и FDV в CoinGecko (100 токенов за 1 запрос)."""
    print(f"3/4 Загрузка Market Cap и FDV из CoinGecko для {len(gecko_ids)} протоколов...")
    results: Dict[str, Dict[str, Any]] = {}
    headers = {"x-cg-demo-api-key": COINGECKO_DEMO_KEY} if COINGECKO_DEMO_KEY else None

    chunk_size = 100
    for i in range(0, len(gecko_ids), chunk_size):
        batch = gecko_ids[i : i + chunk_size]
        params = {
            "vs_currency": "usd",
            "ids": ",".join(batch),
            "per_page": chunk_size,
            "page": 1,
            "sparkline": "false",
        }
        rows = fetch_json(f"{CG_BASE}/coins/markets", params=params, headers=headers)
        for r in rows:
            results[r["id"]] = r
        if i + chunk_size < len(gecko_ids):
            time.sleep(2.5)  # Бережем лимит публичного API CoinGecko

    return results


def load_overrides(path: str) -> Dict[str, Dict[str, float]]:
    """
    Читает ручные правки из overrides.csv (если файл создан).
    Ожидаемые колонки: gecko_id,incentives_1y_usd,unlocks_12m_pct
    """
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    out = {}
    for _, row in df.iterrows():
        gid = str(row["gecko_id"]).strip()
        out[gid] = {
            "incentives_1y_usd": float(row["incentives_1y_usd"]) if pd.notna(row.get("incentives_1y_usd")) else None,
            "unlocks_12m_pct": float(row["unlocks_12m_pct"]) if pd.notna(row.get("unlocks_12m_pct")) else None,
        }
    return out


def grade_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Присваивает сигналы светофора по каждой метрике и выводит общий статус."""
    flags = {}

    # 1. Размер FDV (запас на 5x-10x)
    fdv = row["fdv_usd"]
    if not fdv or fdv <= 0:
        flags["sig_fdv"] = "⚪"
    elif FDV_GREEN_MIN <= fdv <= FDV_GREEN_MAX:
        flags["sig_fdv"] = "🟢"
    elif (10_000_000 <= fdv < FDV_GREEN_MIN) or (FDV_GREEN_MAX < fdv <= FDV_YELLOW_MAX):
        flags["sig_fdv"] = "🟡"
    else:
        flags["sig_fdv"] = "🔴"

    # 2. FDV P/S (Ann.)
    ps = row["fdv_ps_ann"]
    if ps is None or ps <= 0:
        flags["sig_ps"] = "🔴"
    elif ps <= PS_GREEN_MAX:
        flags["sig_ps"] = "🟢"
    elif ps <= PS_YELLOW_MAX:
        flags["sig_ps"] = "🟡"
    else:
        flags["sig_ps"] = "🔴"

    # 3. Take Rate (Revenue / Fees за 30д)
    tr = row["take_rate"]
    if tr is None:
        flags["sig_tr"] = "⚪"
    elif tr >= TAKE_RATE_GREEN_MIN:
        flags["sig_tr"] = "🟢"
    elif tr >= TAKE_RATE_YELLOW_MIN:
        flags["sig_tr"] = "🟡"
    else:
        flags["sig_tr"] = "🔴"

    # 4. Holder Revenue (выкуп/сжигание/доля держателей)
    hrev = row["holder_rev_30d"]
    rev = row["rev_30d"]
    if hrev > 0 and rev > 0 and (hrev / rev) >= 0.10:
        flags["sig_holder"] = "🟢"
    elif hrev > 0:
        flags["sig_holder"] = "🟡"
    else:
        flags["sig_holder"] = "🔴"

    # 5. MCap / FDV
    ratio = row["mcap_fdv_ratio"]
    if ratio is None:
        flags["sig_float"] = "⚪"
    elif ratio >= MCAP_FDV_GREEN_MIN:
        flags["sig_float"] = "🟢"
    elif ratio >= MCAP_FDV_YELLOW_MIN:
        flags["sig_float"] = "🟡"
    else:
        flags["sig_float"] = "🔴"

    # 6. Net Earnings (если заданы стимулы в overrides.csv)
    ne = row["net_earnings_1y"]
    if ne is None:
        flags["sig_earnings"] = "⚪"
    elif ne > 0:
        flags["sig_earnings"] = "🟢"
    else:
        flags["sig_earnings"] = "🔴"

    # 7. Разлоки за 12 мес. (если заданы в overrides.csv)
    unl = row["unlocks_12m_pct"]
    if unl is None:
        flags["sig_unlocks"] = "⚪"
    elif unl <= UNLOCKS_GREEN_MAX:
        flags["sig_unlocks"] = "🟢"
    elif unl <= UNLOCKS_YELLOW_MAX:
        flags["sig_unlocks"] = "🟡"
    else:
        flags["sig_unlocks"] = "🔴"

    # Итоговый скор по 5 автоматическим фильтрам (+ учет ручных, если есть)
    all_vals = list(flags.values())
    greens = all_vals.count("🟢")
    reds = all_vals.count("🔴")

    if reds == 0 and greens >= 4:
        verdict = "🟢 КАНДИДАТ"
    elif reds <= 1 and greens >= 3:
        verdict = "🟡 НАБЛЮДЕНИЕ"
    else:
        verdict = "🔴 ОТСЕВ"

    flags["greens"] = greens
    flags["reds"] = reds
    flags["verdict"] = verdict
    return flags


def run_screener() -> pd.DataFrame:
    slug_to_gecko, id_to_gecko, parent_to_gecko, meta_by_gecko = load_protocols_meta()

    print("2/4 Загрузка Fees, Revenue и Holders Revenue из DefiLlama...")
    fees_map = fetch_llama_metric("dailyFees", slug_to_gecko, id_to_gecko, parent_to_gecko)
    rev_map = fetch_llama_metric("dailyRevenue", slug_to_gecko, id_to_gecko, parent_to_gecko)
    hrev_map = fetch_llama_metric("dailyHoldersRevenue", slug_to_gecko, id_to_gecko, parent_to_gecko)

    # Предварительный отбор токенов с реальной выручкой, чтобы не перегружать CoinGecko
    candidate_ids = []
    for gid, rev in rev_map.items():
        meta = meta_by_gecko.get(gid, {})
        if meta.get("category") in EXCLUDE_CATEGORIES:
            continue
        if rev["30d"] >= MIN_REV_30D_USD:
            candidate_ids.append(gid)

    if not candidate_ids:
        raise RuntimeError("Не найдено протоколов, проходящих предфильтр MIN_REV_30D_USD.")

    cg_map = fetch_coingecko_markets(candidate_ids)
    overrides = load_overrides(OVERRIDES_CSV)

    print("4/4 Расчет мультипликаторов и скоринг по светофору...")
    records = []
    for gid in candidate_ids:
        meta = meta_by_gecko.get(gid, {})
        cg = cg_map.get(gid, {})

        mcap = float(cg.get("market_cap") or meta.get("mcap_llama") or 0.0)
        fdv = float(cg.get("fully_diluted_valuation") or 0.0)
        if fdv <= 0 and mcap > 0 and cg.get("total_supply") and cg.get("current_price"):
            fdv = float(cg["total_supply"]) * float(cg["current_price"])

        fees_30d = fees_map.get(gid, {}).get("30d", 0.0)
        rev_30d = rev_map.get(gid, {}).get("30d", 0.0)
        rev_1y = rev_map.get(gid, {}).get("1y", 0.0)
        hrev_30d = hrev_map.get(gid, {}).get("30d", 0.0)

        # Годовая выручка: приоритет факту за 1Y; если протокол моложе года — аннуализация 30d * 12
        rev_ann = rev_1y if rev_1y > 0 else rev_30d * 12.0
        rev_30d_ann = rev_30d * 12.0

        fdv_ps_ann = (fdv / rev_ann) if (fdv > 0 and rev_ann > 0) else None
        fdv_ps_30d = (fdv / rev_30d_ann) if (fdv > 0 and rev_30d_ann > 0) else None
        take_rate = (rev_30d / fees_30d) if fees_30d > 0 else None
        mcap_fdv = (mcap / fdv) if (mcap > 0 and fdv > 0) else None

        ov = overrides.get(gid, {})
        incentives_1y = ov.get("incentives_1y_usd")
        net_earnings_1y = (rev_ann - incentives_1y) if incentives_1y is not None else None
        unlocks_12m_pct = ov.get("unlocks_12m_pct")

        row = {
            "gecko_id": gid,
            "symbol": (cg.get("symbol") or meta.get("symbol") or "").upper(),
            "name": meta.get("name") or cg.get("name") or gid,
            "category": meta.get("category", ""),
            "price_usd": cg.get("current_price"),
            "tvl_usd": meta.get("tvl_usd", 0.0),
            "mcap_usd": mcap,
            "fdv_usd": fdv,
            "mcap_fdv_ratio": mcap_fdv,
            "fees_30d": fees_30d,
            "rev_30d": rev_30d,
            "rev_ann_usd": rev_ann,
            "holder_rev_30d": hrev_30d,
            "take_rate": take_rate,
            "fdv_ps_ann": fdv_ps_ann,
            "fdv_ps_30d_ann": fdv_ps_30d,
            "incentives_1y_usd": incentives_1y,
            "net_earnings_1y": net_earnings_1y,
            "unlocks_12m_pct": unlocks_12m_pct,
        }
        row.update(grade_row(row))
        records.append(row)

    df = pd.DataFrame(records)
    df = df.sort_values(by=["reds", "greens", "fdv_ps_ann"], ascending=[True, False, True], na_position="last")
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    df_all = run_screener()
    shortlist = df_all[df_all["verdict"].isin(["🟢 КАНДИДАТ", "🟡 НАБЛЮДЕНИЕ"])].copy()

    # Форматированный вывод в консоль
    view = pd.DataFrame({
        "Токен": shortlist["symbol"],
        "Категория": shortlist["category"],
        "FDV ($M)": (shortlist["fdv_usd"] / 1e6).round(1),
        "P/S (1Y)": shortlist["fdv_ps_ann"].round(1),
        "P/S (30d)": shortlist["fdv_ps_30d_ann"].round(1),
        "TakeRate%": (shortlist["take_rate"] * 100).round(1),
        "HoldRev30d($k)": (shortlist["holder_rev_30d"] / 1e3).round(1),
        "Float%": (shortlist["mcap_fdv_ratio"] * 100).round(1),
        "Светофор": (
            shortlist["sig_fdv"] + shortlist["sig_ps"] + shortlist["sig_tr"]
            + shortlist["sig_holder"] + shortlist["sig_float"]
            + shortlist["sig_earnings"] + shortlist["sig_unlocks"]
        ),
        "Статус": shortlist["verdict"],
    })

    print(f"\nНайдено кандидатов (🟢/🟡): {len(shortlist)} из {len(df_all)} проверенных протоколов.")
    print("Порядок иконок в 'Светофор': [FDV | P/S | TakeRate | HolderRev | Float | NetEarn | Unlocks]\n")
    print(view.head(25).to_string(index=False))
    print(f"\nПолная выгрузка сохранена в: {OUTPUT_CSV}")
