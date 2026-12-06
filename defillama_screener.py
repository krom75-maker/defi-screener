import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

# =============================================================================
# НАСТРОЙКИ СКРИНЕРА (ПОРОГИ СВЕТОФОРА)
# =============================================================================
MIN_REV_30D_USD = 100_000          # Предфильтр: от $100k выручки/мес (~$1.2M/год)
EXCLUDE_CHAIN_FEES = True          # Исключать газ L1/L2 (protocolType == "chain")
EXCLUDE_CATEGORIES = {"CEX", "Chain", "Canonical Bridge"}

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
COINGECKO_DEMO_KEY = os.getenv("COINGECKO_DEMO_KEY", "")
OVERRIDES_CSV = "overrides.csv"
OUTPUT_CSV = "screener_results.csv"
OUTPUT_MD = "README.md"

LLAMA_BASE = "https://api.llama.fi"
CG_BASE = "https://api.coingecko.com/api/v3"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "DeFi-Fundamental-Screener/2.0"})


def fetch_json(
    url: str,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    retries: int = 4,
    allow_404: bool = False,
) -> Any:
    """GET-запрос с экспоненциальной паузой при 429/5xx."""
    for attempt in range(retries):
        resp = SESSION.get(url, params=params, headers=headers, timeout=45)
        if resp.status_code == 200:
            return resp.json()
        if allow_404 and resp.status_code in (400, 404):
            return None
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = 2 ** (attempt + 1)
            print(f"  [retry {attempt + 1}/{retries}] HTTP {resp.status_code} от {url}, жду {wait}с...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
    raise RuntimeError(f"Не удалось получить данные после {retries} попыток: {url}")


def ensure_meta_entry(meta_by_gecko: Dict[str, Dict[str, Any]], gecko_id: str) -> Dict[str, Any]:
    return meta_by_gecko.setdefault(
        gecko_id,
        {
            "name": "",
            "parent_name": "",
            "symbol": "",
            "category": "",
            "cat_tvl_weights": defaultdict(float),
            "tvl_usd": 0.0,
            "mcap_llama": 0.0,
        },
    )


def load_protocols_meta() -> Dict[str, Any]:
    """
    Строит полный индекс привязок (slug / id / parentProtocol -> gecko_id)
    с учетом родительских протоколов из /lite/protocols2 и всех дочерних версий из /protocols.
    """
    print("1/5 Загрузка parentProtocols (/lite/protocols2) и списка протоколов (/protocols)...")

    parent_meta: Dict[str, Dict[str, Any]] = {}
    parent_to_gecko: Dict[str, str] = {}
    slug_to_gecko: Dict[str, str] = {}
    id_to_gecko: Dict[str, str] = {}
    slug_to_parent: Dict[str, str] = {}
    id_to_parent: Dict[str, str] = {}
    meta_by_gecko: Dict[str, Dict[str, Any]] = {}

    # 1. Родительские протоколы (где DefiLlama хранит gecko_id для мультиверсионных систем)
    try:
        lite = fetch_json(f"{LLAMA_BASE}/lite/protocols2")
        for pp in lite.get("parentProtocols", []):
            pid = pp.get("id") or ""
            if not pid:
                continue
            gid = pp.get("gecko_id")
            parent_meta[pid] = {
                "name": pp.get("name") or "",
                "gecko_id": gid,
                "mcap": float(pp.get("mcap") or 0.0),
            }
            if gid:
                parent_to_gecko[pid] = gid
                entry = ensure_meta_entry(meta_by_gecko, gid)
                if pp.get("name"):
                    entry["parent_name"] = pp["name"]
                    entry["name"] = pp["name"]
                entry["mcap_llama"] = max(entry["mcap_llama"], float(pp.get("mcap") or 0.0))
        print(f"    Загружено parentProtocols: {len(parent_meta)} (с gecko_id: {len(parent_to_gecko)})")
    except Exception as exc:
        print(f"    [warn] /lite/protocols2 недоступен ({exc}), продолжаю через /protocols + fallback.")

    # 2. Все дочерние протоколы из /protocols
    raw = fetch_json(f"{LLAMA_BASE}/protocols")

    # Проход 1: добираем parent_to_gecko, если gecko_id указан только у дочерней записи
    for p in raw:
        gid = p.get("gecko_id")
        parent = p.get("parentProtocol") or ""
        if gid and parent and parent not in parent_to_gecko:
            parent_to_gecko[parent] = gid

    # Проход 2: строим полные индексы и суммируем TVL по всем дочерним версиям одного токена
    for p in raw:
        slug = p.get("slug") or ""
        pid = str(p.get("id") or "")
        parent = p.get("parentProtocol") or ""
        category = p.get("category") or ""
        tvl = float(p.get("tvl") or 0.0)
        mcap = float(p.get("mcap") or 0.0)

        if parent:
            if slug:
                slug_to_parent[slug] = parent
            if pid:
                id_to_parent[pid] = parent

        gid = p.get("gecko_id") or parent_to_gecko.get(parent)
        if not gid:
            continue

        if slug:
            slug_to_gecko[slug] = gid
        if pid:
            id_to_gecko[pid] = gid
        if parent:
            parent_to_gecko[parent] = gid

        entry = ensure_meta_entry(meta_by_gecko, gid)
        entry["tvl_usd"] += tvl
        entry["mcap_llama"] = max(entry["mcap_llama"], mcap)

        if not entry["symbol"] and p.get("symbol"):
            entry["symbol"] = p["symbol"]

        if parent and parent in parent_meta and parent_meta[parent]["name"]:
            entry["parent_name"] = parent_meta[parent]["name"]
            entry["name"] = parent_meta[parent]["name"]
        elif not entry["name"] and p.get("name"):
            entry["name"] = p["name"]

        if category:
            entry["cat_tvl_weights"][category] += max(tvl, 1.0)

    # Выбираем основную категорию по наибольшему TVL (приоритет неисключенным категориям)
    for entry in meta_by_gecko.values():
        weights = entry["cat_tvl_weights"]
        if not weights:
            continue
        non_excl = {k: v for k, v in weights.items() if k not in EXCLUDE_CATEGORIES}
        pool = non_excl if non_excl else weights
        entry["category"] = max(pool.items(), key=lambda kv: kv[1])[0]

    return {
        "parent_meta": parent_meta,
        "parent_to_gecko": parent_to_gecko,
        "slug_to_gecko": slug_to_gecko,
        "id_to_gecko": id_to_gecko,
        "slug_to_parent": slug_to_parent,
        "id_to_parent": id_to_parent,
        "meta_by_gecko": meta_by_gecko,
    }


def fetch_llama_overview(data_type: str) -> List[Dict[str, Any]]:
    params = {
        "excludeTotalDataChart": "true",
        "excludeTotalDataChartBreakdown": "true",
        "dataType": data_type,
    }
    data = fetch_json(f"{LLAMA_BASE}/overview/fees", params=params)
    return data.get("protocols", [])


def resolve_gecko_id(item: Dict[str, Any], idx: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """Определяет gecko_id для адаптера из overview/fees по всей цепочке связей."""
    slug = item.get("slug") or ""
    pid = str(item.get("defillamaId") or "")
    parent = item.get("parentProtocol") or idx["slug_to_parent"].get(slug) or idx["id_to_parent"].get(pid) or ""

    gid = (
        item.get("gecko_id")
        or idx["slug_to_gecko"].get(slug)
        or idx["id_to_gecko"].get(pid)
        or (idx["parent_to_gecko"].get(parent) if parent else None)
    )
    return gid, parent


def is_excluded_adapter(item: Dict[str, Any]) -> bool:
    if EXCLUDE_CHAIN_FEES and (item.get("protocolType") or "").lower() == "chain":
        return True
    if (item.get("category") or "") in EXCLUDE_CATEGORIES:
        return True
    return False


def backfill_unresolved_parents(rev_items: List[Dict[str, Any]], idx: Dict[str, Any]) -> None:
    """
    Точечный fallback: если у родительского протокола с выручкой >= MIN_REV_30D_USD
    не нашелся gecko_id в /lite/protocols2 и /protocols, запрашиваем /protocol/{slug}.
    """
    unresolved_rev: Dict[str, float] = defaultdict(float)
    for item in rev_items:
        if is_excluded_adapter(item):
            continue
        gid, parent = resolve_gecko_id(item, idx)
        if not gid and parent.startswith("parent#"):
            unresolved_rev[parent] += float(item.get("total30d") or 0.0)

    to_lookup = [p for p, rev in unresolved_rev.items() if rev >= MIN_REV_30D_USD]
    if not to_lookup:
        return

    print(f"    Fallback-проверка {len(to_lookup)} нераспознанных parentProtocols через /protocol/{{slug}}...")
    resolved_count = 0
    for parent in to_lookup:
        parent_slug = parent.split("parent#", 1)[1]
        info = fetch_json(f"{LLAMA_BASE}/protocol/{parent_slug}", allow_404=True)
        time.sleep(0.25)
        if not info:
            continue
        gid = info.get("gecko_id")
        if gid:
            idx["parent_to_gecko"][parent] = gid
            entry = ensure_meta_entry(idx["meta_by_gecko"], gid)
            if info.get("name"):
                entry["parent_name"] = info["name"]
                entry["name"] = info["name"]
            if not entry["symbol"] and info.get("symbol"):
                entry["symbol"] = info["symbol"]
            if not entry["category"] and info.get("category"):
                entry["category"] = info["category"]
            if info.get("mcap"):
                entry["mcap_llama"] = max(entry["mcap_llama"], float(info["mcap"]))
            resolved_count += 1
    print(f"    Через fallback дополнительно распознано: {resolved_count}")


def aggregate_llama_metric(
    items: List[Dict[str, Any]],
    idx: Dict[str, Any],
    collect_unmapped: bool = False,
) -> Tuple[Dict[str, Dict[str, float]], List[Dict[str, Any]]]:
    """Суммирует 24h / 30d / 1y по gecko_id с дедупликацией адаптеров."""
    agg: Dict[str, Dict[str, float]] = defaultdict(lambda: {"24h": 0.0, "30d": 0.0, "1y": 0.0})
    rev_cat_weights: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    seen_adapters = set()
    unmapped_by_key: Dict[str, Dict[str, Any]] = {}

    for item in items:
        if is_excluded_adapter(item):
            continue

        gid, parent = resolve_gecko_id(item, idx)
        t24 = float(item.get("total24h") or 0.0)
        t30 = float(item.get("total30d") or 0.0)
        t1y = float(item.get("total1y") or 0.0)

        if not gid:
            if collect_unmapped and t30 > 0:
                ukey = parent or item.get("slug") or item.get("name") or "unknown"
                u = unmapped_by_key.setdefault(
                    ukey,
                    {
                        "key": ukey,
                        "name": item.get("displayName") or item.get("name") or ukey,
                        "category": item.get("category") or "",
                        "rev_30d": 0.0,
                    },
                )
                u["rev_30d"] += t30
            continue

        adapter_id = str(item.get("defillamaId") or item.get("slug") or item.get("module") or item.get("name") or "")
        dedup_key = (gid, adapter_id)
        if dedup_key in seen_adapters:
            continue
        seen_adapters.add(dedup_key)

        agg[gid]["24h"] += t24
        agg[gid]["30d"] += t30
        agg[gid]["1y"] += t1y

        entry = ensure_meta_entry(idx["meta_by_gecko"], gid)
        if not entry["name"]:
            entry["name"] = item.get("displayName") or item.get("name") or gid
        if item.get("category"):
            rev_cat_weights[gid][item["category"]] += max(t30, 1.0)

    # Если у токена не было категории из /protocols (например, TVL = 0), берем категорию из fees
    for gid, weights in rev_cat_weights.items():
        entry = idx["meta_by_gecko"].get(gid)
        if entry and not entry["category"]:
            non_excl = {k: v for k, v in weights.items() if k not in EXCLUDE_CATEGORIES}
            pool = non_excl if non_excl else weights
            entry["category"] = max(pool.items(), key=lambda kv: kv[1])[0]

    unmapped_list = sorted(
        [u for u in unmapped_by_key.values() if u["rev_30d"] >= MIN_REV_30D_USD],
        key=lambda x: x["rev_30d"],
        reverse=True,
    )
    return agg, unmapped_list


def fetch_coingecko_markets(gecko_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Батчами запрашивает цену, Market Cap и FDV в CoinGecko (100 токенов за 1 запрос)."""
    print(f"3/5 Загрузка Market Cap и FDV из CoinGecko для {len(gecko_ids)} протоколов...")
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
            time.sleep(2.5)

    return results


def load_overrides(path: str) -> Dict[str, Dict[str, Optional[float]]]:
    """Читает ручные правки из overrides.csv: gecko_id,incentives_1y_usd,unlocks_12m_pct."""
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
    flags: Dict[str, Any] = {}

    # 1. Размер FDV (запас на кратный рост)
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


def fmt_price(x: Any) -> str:
    if pd.isna(x) or x is None:
        return "—"
    if x >= 100:
        return f"${x:,.1f}".replace(",", " ")
    if x >= 1:
        return f"${x:.2f}"
    if x >= 0.01:
        return f"${x:.4f}"
    return f"${x:.5f}"


def fmt_usd(x: Any, zero_dash: bool = True) -> str:
    if pd.isna(x) or x is None or (zero_dash and x == 0):
        return "—" if zero_dash else "$0"
    if abs(x) >= 1e9:
        return f"${x / 1e9:.2f}B"
    if abs(x) >= 1e6:
        return f"${x / 1e6:.1f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:.0f}k"
    return f"${x:.0f}"


def fmt_pct(x: Any) -> str:
    if pd.isna(x) or x is None:
        return "—"
    return f"{x * 100:.1f}%"


def fmt_x(x: Any) -> str:
    if pd.isna(x) or x is None:
        return "—"
    if x >= 100:
        return f"{x:.0f}x"
    return f"{x:.1f}x"


def save_markdown_report(df: pd.DataFrame, path: str) -> None:
    """Генерирует читаемую таблицу в README.md для просмотра прямо на GitHub."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    counts = df["verdict"].value_counts().to_dict()
    med_fdv = fmt_usd(df["fdv_usd"].median())
    med_rev = fmt_usd(df["rev_30d"].median())
    med_ps = fmt_x(df["fdv_ps_ann"].median())
    med_float = fmt_pct(df["mcap_fdv_ratio"].median())

    lines = [
        "# DeFi Fundamental Screener",
        "",
        f"**Обновлено:** {now_str} | **Протоколов (Rev 30д >= $100k):** {len(df)} | "
        f"🟢 {counts.get('🟢 КАНДИДАТ', 0)} · 🟡 {counts.get('🟡 НАБЛЮДЕНИЕ', 0)} · 🔴 {counts.get('🔴 ОТСЕВ', 0)}",
        "",
        f"**Медианы выборки:** FDV `{med_fdv}` · Rev 30д `{med_rev}` · P/S 1Y `{med_ps}` · Float `{med_float}`",
        "",
        "**Порядок иконок в «Светофор»:** `[FDV | P/S | TakeRate | HolderRev | Float | NetEarn | Unlocks]`",
        "",
        "| # | Токен | Проект | Категория | Цена | TVL | FDV | Float | Rev 30д | HoldRev 30д | TakeRate | P/S 1Y | P/S 30д | Светофор | Статус |",
        "| :-: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
    ]

    for idx, r in df.reset_index(drop=True).iterrows():
        lights = (
            f"{r['sig_fdv']}{r['sig_ps']}{r['sig_tr']}"
            f"{r['sig_holder']}{r['sig_float']}{r['sig_earnings']}{r['sig_unlocks']}"
        )
        name = str(r["name"]).replace("|", "/")
        if len(name) > 26:
            name = name[:24] + "…"
        cat = str(r["category"]).replace("|", "/")
        lines.append(
            f"| {idx + 1} | **{r['symbol']}** | {name} | {cat} | "
            f"{fmt_price(r['price_usd'])} | {fmt_usd(r['tvl_usd'])} | {fmt_usd(r['fdv_usd'])} | "
            f"{fmt_pct(r['mcap_fdv_ratio'])} | {fmt_usd(r['rev_30d'], False)} | {fmt_usd(r['holder_rev_30d'], False)} | "
            f"{fmt_pct(r['take_rate'])} | {fmt_x(r['fdv_ps_ann'])} | {fmt_x(r['fdv_ps_30d_ann'])} | "
            f"{lights} | {r['verdict']} |"
        )

    lines.extend([
        "",
        "---",
        "Полные числовые данные: [`screener_results.csv`](screener_results.csv) · Ручные стимулы/разлоки: [`overrides.csv`](overrides.csv)",
        "",
    ])

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_screener() -> pd.DataFrame:
    idx = load_protocols_meta()

    print("2/5 Загрузка Fees, Revenue и Holders Revenue из DefiLlama...")
    fees_items = fetch_llama_overview("dailyFees")
    rev_items = fetch_llama_overview("dailyRevenue")
    hrev_items = fetch_llama_overview("dailyHoldersRevenue")

    # Донастройка gecko_id для нераспознанных parentProtocols (только с выручкой >= MIN_REV_30D_USD)
    backfill_unresolved_parents(rev_items, idx)

    fees_map, _ = aggregate_llama_metric(fees_items, idx)
    rev_map, unmapped_rev = aggregate_llama_metric(rev_items, idx, collect_unmapped=True)
    hrev_map, _ = aggregate_llama_metric(hrev_items, idx)

    meta_by_gecko = idx["meta_by_gecko"]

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

    print("4/5 Расчет мультипликаторов и скоринг по светофору...")
    records = []
    missing_cg = []
    for gid in candidate_ids:
        meta = meta_by_gecko.get(gid, {})
        cg = cg_map.get(gid)
        if not cg:
            missing_cg.append(gid)
            cg = {}

        mcap = float(cg.get("market_cap") or meta.get("mcap_llama") or 0.0)
        fdv = float(cg.get("fully_diluted_valuation") or 0.0)
        if fdv <= 0 and cg.get("total_supply") and cg.get("current_price"):
            fdv = float(cg["total_supply"]) * float(cg["current_price"])
        if fdv <= 0 and mcap > 0:
            fdv = mcap

        fees_30d = fees_map.get(gid, {}).get("30d", 0.0)
        rev_30d = rev_map.get(gid, {}).get("30d", 0.0)
        rev_1y = rev_map.get(gid, {}).get("1y", 0.0)
        hrev_30d = hrev_map.get(gid, {}).get("30d", 0.0)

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
            "name": meta.get("parent_name") or meta.get("name") or cg.get("name") or gid,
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

    print(f"5/5 Сохранение {OUTPUT_CSV} и {OUTPUT_MD}...")
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    save_markdown_report(df, OUTPUT_MD)

    if unmapped_rev:
        print(f"\n[Диагностика] Без gecko_id (обычно бестокеновые протоколы) с Rev 30д >= $100k: {len(unmapped_rev)}. Топ-15:")
        for u in unmapped_rev[:15]:
            print(f"  - {u['name']} ({u['key']}, {u['category']}): ${u['rev_30d']:,.0f}")
    if missing_cg:
        print(f"\n[Диагностика] Не найдены в CoinGecko ({len(missing_cg)}): {', '.join(missing_cg[:15])}")

    return df


if __name__ == "__main__":
    df_all = run_screener()
    shortlist = df_all[df_all["verdict"].isin(["🟢 КАНДИДАТ", "🟡 НАБЛЮДЕНИЕ"])].copy()

    view = pd.DataFrame({
        "Токен": shortlist["symbol"],
        "Проект": shortlist["name"].str.slice(0, 22),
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
    print(view.head(30).to_string(index=False))
