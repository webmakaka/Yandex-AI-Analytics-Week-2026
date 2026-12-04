"""A compact map and an expandable dictionary of model inputs."""
from html import escape
from pathlib import Path
import re

import numpy as np
import pandas as pd
from IPython.display import HTML

from .lecture_core import RAW_CAT, numeric_columns

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    'Choice context': {
        "question": 'What is the user choosing now?',
        "examples": 'Item price and category, basket, ETA',
        "color": "#2667A8",
    },
    'User history': {
        "question": 'What did this user choose before?',
        "examples": 'Views, adds and conversion rates over 7 / 30 / 180 days',
        "color": "#31877F",
    },
    'Item history': {
        "question": 'What happened to this item before?',
        "examples": 'Popularity, adds and history in the basket context',
        "color": "#9C7131",
    },
    'Similarities': {
        "question": 'How well does the item fit the context?',
        "examples": 'Cosine, PMI and NPMI: minimum, mean and maximum',
        "color": "#7660A0",
    },
    'Profile summaries': {
        "question": 'What is the usual level here?',
        "examples": 'Typical user spend and store features',
        "color": "#AB5676",
    },
    'Vectors and scores': {
        "question": 'Which signals are already available?',
        "examples": 'Vector coordinates and scores from the earlier selection stage',
        "color": "#526D83",
    },
}
STAGES = {"views": 'Views', "clicks": 'Clicks', "additions": 'Adds', "orders": 'Orders'}
RATES = {
    "view_click": 'Clicks / views', "view_add": 'Adds / views',
    "view_order": 'Orders / views', "click_order": 'Orders / clicks',
    "addition_order": 'Orders / adds',
    "additions_views": 'Adds / views', "clicks_views": 'Clicks / views',
}


def feature_group(name, family):
    if name.startswith("user_history_upsell_") or name in {
        "candidate_is_personal", "is_last_ordered_place", "is_last_ordered_brand",
        "user_retention", "order_retention",
    }:
        return 'User history'
    if (name.startswith(("product_upsell_", "product_cart_upsell_", "hist_"))
            or family == 'Catalog aggregates'):
        return 'Item history'
    if family in {'Similarities', "Co-occurrence"}:
        return 'Similarities'
    if family in {'User profile', 'Store profile'}:
        return 'Profile summaries'
    if family in {'Representations', 'Existing scores'}:
        return 'Vectors and scores'
    if family in {'Context', 'Catalog', 'Prices', 'Delivery', "Cold start"}:
        return 'Choice context'
    raise ValueError(f'No feature family defined for {name}')


def describe(name, fallback):
    history = re.fullmatch(r"(user_history_upsell|product_upsell|product_cart_upsell)_(.+)_(\d+)d", name)
    if history:
        entity, statistic, days = history.groups()
        who = {"user_history_upsell": 'user', "product_upsell": 'item',
               "product_cart_upsell": 'item in the basket context'}[entity]
        if statistic in STAGES:
            return f'{STAGES[statistic]} for the {who} over the past {days} days'
        ratio = statistic.removesuffix("_conversion")
        if ratio in RATES:
            return f'{RATES[ratio]} for the {who}, {days}-day window'
    similarity = re.fullmatch(r"(cart|history|card)_cosine(_text)?_similarity_(min|avg|max)", name)
    if similarity:
        context, text, aggregation = similarity.groups()
        agg = {"min": 'Minimum', "avg": 'Mean', "max": 'Maximum'}[aggregation]
        where = {"cart": 'with the basket', "history": 'with user history', "card": 'from the item card'}[context]
        return f'{agg} cosine similarity {where}' + ('; text representation' if text else "")
    pmi = re.fullmatch(r"(.+pmi.*)_(min|avg|max)", name)
    if pmi:
        base, aggregation = pmi.groups()
        what = {
            "product_npmi_to_cart": 'item-to-basket NPMI',
            "product_npmi_to_user_history": 'item-to-user-history NPMI',
            "products_npmi": 'item NPMI score',
            "products_card_npmi": 'NPMI from item cards',
            "cart_category_pmi": 'basket category PMI',
            "cart_category_npmi": 'basket category NPMI',
        }.get(base, base)
        return f"{ {'min':'Minimum','avg':'Mean','max':'Maximum'}[aggregation]} {what}"
    profile = re.fullmatch(r"catalog_user_(bill|delivery_fee|margin)_avg_(\d+)d", name)
    if profile:
        field, days = profile.groups()
        meaning = {"bill": 'Average basket value', "delivery_fee": 'Average delivery fee', "margin": 'Average margin'}[field]
        return f'{meaning} for the user, {days}-day window'
    vector = re.fullmatch(r"(item|cart)_embedding_(\d+)", name)
    if vector:
        kind, index = vector.groups()
        return f"Coordinate {int(index)} of the synthetic {'item' if kind == 'item' else 'basket'} vector"
    explicit = {
        "hist_impressions_7d": 'Item views over 7 days; an alias of the base counter',
        "hist_adds_7d": 'Item adds over 7 days; an alias of the base counter',
        "FromPlaceProfile_OrdersCount": 'Number of orders in the store profile',
        "FromPlaceProfile_PlaceIsNew": 'New store flag',
        "FromPlaceProfile_PlaceTotalCTR": 'Past click-through rate in the store profile',
        "FromPlaceProfile_PlaceTotalCTO": 'Past order conversion rate in the store profile',
        "FromPlaceProfile_PlaceAverageUserCount": 'Average number of users in the store profile',
        "candidate_is_personal": 'Candidate came from a personalized selection stage',
        "is_last_ordered_place": 'Matches the store from the last order',
        "is_last_ordered_brand": 'Matches the brand from the last order',
        "product_frac_in_orders": 'Item share in past orders',
        "product_frac_in_quantity": 'Item share in past purchase counts',
        "product_frac_in_gmv": 'Item share in past sales value',
    }
    return explicit.get(name, fallback)


def fmt(value):
    value = float(value)
    if not np.isfinite(value):
        return "—"
    if value == round(value):
        return f"{value:,.0f}".replace(",", "\u202f")
    return f"{value:.3g}"


class FeatureAtlas:
    def __init__(self, train):
        dictionary = pd.read_csv(ROOT / "data/data_dictionary.csv").set_index("column")
        features = numeric_columns(train) + RAW_CAT
        if len(features) != len(set(features)) or not set(features).issubset(dictionary.index):
            raise ValueError('The dictionary does not match the input features.')
        records = []
        for name in features:
            meta = dictionary.loc[name]
            if meta.role != "feature":
                raise ValueError('A metadata field was included as a feature.')
            series = train[name]
            missing = series.isna() | (series.eq(-1) if name == "rating" else False)
            observed = series.loc[~missing]
            quantiles = None
            if observed.empty:
                values = 'No observed values'
            elif name in RAW_CAT or observed.nunique() <= 4:
                freq = observed.value_counts(normalize=True)
                values = "; ".join(
                    f"{value}: {share:.0%}" for value, share in freq.head(3).items()
                )
                if len(freq) > 3:
                    values += f'; {len(freq)-3} more'
            else:
                quantiles = observed.quantile([.05, .5, .95]).tolist()
                values = " · ".join(f"{q}: {fmt(v)}" for q, v in zip(["p05", "p50", "p95"], quantiles))
            records.append({
                "column": name, "group": feature_group(name, meta.family),
                "description": describe(name, meta.description),
                "values": values, "missing": float(missing.mean()), "quantiles": quantiles,
            })
        self.frame = pd.DataFrame(records)
        self.rows = len(train)
        self.numeric_count = sum(name not in RAW_CAT for name in features)
        self.category_count = len(features) - self.numeric_count
        self.counts = self.frame.groupby("group").size().reindex(GROUPS, fill_value=0)
        assert self.counts.sum() == len(features)

    def overview(self):
        cards = []
        for name, settings in GROUPS.items():
            cards.append(f"""
              <div class="fa-card" style="border-top-color:{settings['color']}">
                <div class="fa-card-head"><b>{escape(name)}</b><strong style="color:{settings['color']}">{self.counts[name]}</strong></div>
                <div class="fa-question">{escape(settings['question'])}</div>
                <div class="fa-examples">{escape(settings['examples'])}</div>
              </div>""")
        return HTML(f"""
        <style>
        .fa-map {{font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#20364b;max-width:1120px;box-sizing:border-box}}
        .fa-map * {{box-sizing:border-box}}
        .fa-title {{font-size:25px;font-weight:700;margin:4px 0}}
        .fa-subtitle {{color:#64758a;font-size:14px;margin-bottom:16px}}
        .fa-grid {{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}
        .fa-card {{border:1px solid #dae2eb;border-top:4px solid;border-radius:10px;padding:16px;background:#f8fafc;min-height:165px}}
        .fa-card-head {{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}}
        .fa-card-head b {{font-size:16px;line-height:1.3}}
        .fa-card-head strong {{font-size:30px;line-height:1;flex:none}}
        .fa-question {{margin-top:12px;font-weight:550}}
        .fa-examples {{margin-top:8px;color:#65778a;font-size:13px}}
        @media(max-width:760px) {{.fa-grid {{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
        </style>
        <div class="fa-map">
          <div class="fa-title">{len(self.frame)} features → 6 families</div>
          <div class="fa-subtitle">{self.numeric_count} numeric · {self.category_count} categorical · each card shows its column count</div>
          <div class="fa-grid">{''.join(cards)}</div>
        </div>""")

    def catalog(self):
        panels = []
        for group, settings in GROUPS.items():
            rows = []
            for record in self.frame[self.frame.group.eq(group)].to_dict("records"):
                missing = f"{record['missing']:.1%}"
                if record["column"] == "rating":
                    missing += ' (NaN and −1)'
                if record["quantiles"] is None:
                    values = escape(record["values"])
                else:
                    values = "<br>".join(f"<span class='fa-q'>{q}</span> {fmt(value)}"
                        for q, value in zip(["p05", "p50", "p95"], record["quantiles"]))
                rows.append(f"<tr><td><code>{escape(record['column'])}</code></td>"
                            f"<td>{escape(record['description'])}</td><td>{values}</td><td>{missing}</td></tr>")
            panels.append(f"""
            <details class="fa-family">
              <summary><span style="color:{settings['color']}">{escape(group)}</span><span class="fa-count">Columns: {len(rows)}</span></summary>
              <div class="fa-scroll"><table>
                <thead><tr><th>Name</th><th>Meaning</th><th>Values on train</th><th>Missing</th></tr></thead>
                <tbody>{''.join(rows)}</tbody>
              </table></div>
            </details>""")
        return HTML(f"""
        <style>
        .fa-catalog {{font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:1120px;color:#20364b}}
        .fa-family {{border:1px solid #dbe3ed;border-radius:8px;margin:8px 0;background:white}}
        .fa-family summary {{cursor:pointer;padding:12px 16px;font-weight:650;font-size:16px}}
        .fa-family[open] summary {{border-bottom:1px solid #e6edf5}}
        .fa-count {{font-size:13px;color:#758294;font-weight:400;margin-left:14px}}
        .fa-scroll {{max-height:430px;overflow:auto}}
        .fa-catalog table {{width:100%;border-collapse:collapse;table-layout:fixed;margin:0}}
        .fa-catalog th,.fa-catalog td {{padding:10px 12px;text-align:left;vertical-align:top;border-bottom:1px solid #e9eef4;overflow-wrap:anywhere;white-space:normal}}
        .fa-catalog th {{position:sticky;top:0;background:#f2f6fb;z-index:1}}
        .fa-catalog th:nth-child(1) {{width:32%}}
        .fa-catalog th:nth-child(2) {{width:34%}}
        .fa-catalog th:nth-child(3) {{width:22%}}
        .fa-catalog th:nth-child(4) {{width:12%}}
        .fa-catalog code {{font:12px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;background:none;color:#34526f;white-space:normal}}
        .fa-catalog tr:nth-child(even) td {{background:#fbfcfe}}
        .fa-q {{color:#7b8897;font-size:12px;display:inline-block;min-width:28px}}
        .fa-legend {{font-size:13px;color:#6e7e91;margin-bottom:10px}}
        </style>
        <div class="fa-catalog">
          <div class="fa-legend">Based on {self.rows:,} training rows. p05 / p50 / p95 are the 5th, 50th and 95th percentiles. Category shares use known values. Zero counts as an observation.</div>
          {''.join(panels)}
        </div>""")
