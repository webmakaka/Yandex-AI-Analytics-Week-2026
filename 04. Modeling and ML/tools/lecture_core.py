"""Synthetic data generator and reusable modeling utilities.
All values and relationships are synthetic, authored for this lesson.
"""
# %% imports
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    "figure.figsize": (10, 4), "figure.dpi": 120,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .15, "font.size": 11,
    "axes.prop_cycle": plt.cycler(color=["#2667A8", "#EF8A43", "#27958C", "#B34C67"]),
})
def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / (name + ".png"), bbox_inches="tight")
    plt.show()

# %% generator
def generate_synthetic_pool(n_groups=4200, candidates=None, seed=SEED):
    """Synthetic panel + catalog + background event history, inspired by pool families.
    No source rows or source-fitted parameters are used.
    """
    rng = np.random.default_rng(seed)
    nu, ni, np_place, dim = 2200, 720, 80, 8
    span, warmup = 63, 180
    user_vec = rng.normal(size=(nu, dim))
    item_vec = rng.normal(size=(ni, dim))
    user_vec /= np.linalg.norm(user_vec, axis=1, keepdims=True)
    item_vec /= np.linalg.norm(item_vec, axis=1, keepdims=True)
    cat_names = np.array(["drink", "dessert", "soup", "salad", "main", "pizza"])
    cat_vec = rng.normal(size=(6, dim))
    cat_vec /= np.linalg.norm(cat_vec, axis=1, keepdims=True)
    item_cat = rng.integers(0, 6, ni)
    # Catalog representation has shared category structure and individual variation.
    item_vec = .6 * item_vec + .4 * cat_vec[item_cat]
    item_vec /= np.linalg.norm(item_vec, axis=1, keepdims=True)
    item_place = rng.integers(0, np_place, ni)
    place_quality = rng.normal(0, .6, np_place)
    item_quality = rng.normal(0, .7, ni) + place_quality[item_place] * .4
    item_price = np.clip(rng.lognormal(np.log(np.array([140, 290, 310, 360, 570, 720])[item_cat]), .25), 45, 1600)
    user_budget = rng.lognormal(np.log(1100), .5, nu)
    user_activity = rng.lognormal(0, 1.3, nu)
    item_popularity = rng.lognormal(0, 1.4, ni)
    user_segment = rng.choice(3, nu, p=[.38, .40, .22])
    item_launch = rng.integers(-360, -10, ni)
    is_new_item = rng.random(ni) < .20
    item_launch[is_new_item] = rng.integers(0, 60, is_new_item.sum())
    user_launch = rng.integers(-500, -5, nu)
    new_user = rng.random(nu) < .15
    user_launch[new_user] = rng.integers(0, 60, new_user.sum())
    # Background events: same view/click/add/order events feed user and item histories.
    # Daily snapshots use [day-window, day), never the current day's outcomes.
    history = {entity: np.zeros((warmup + span + 1, size, 4), dtype=np.int32)
               for entity, size in [("user", nu), ("item", ni)]}
    for t in range(warmup + span):
        day = t - warmup
        u_prob = user_activity * (user_launch <= day)
        i_prob = item_popularity * (item_launch <= day)
        seasonal = 1 + .3 * np.sin(2 * np.pi * day / 7)
        number = int(4000 * seasonal)
        us = rng.choice(nu, number, p=u_prob / u_prob.sum())
        its = rng.choice(ni, number, p=i_prob / i_prob.sum())
        affinity = (user_vec[us] * item_vec[its]).sum(axis=1)
        price_load = item_price[its] / user_budget[us]
        click_p = 1 / (1 + np.exp(-(-1.25 + 2 * affinity + .55 * item_quality[its] - price_load)))
        clicked = rng.random(number) < click_p
        added = clicked & (rng.random(number) < 1 / (1 + np.exp(-(.2 + affinity - 1.2 * price_load))))
        ordered = added & (rng.random(number) < .78)
        for entity, ids in [("user", us), ("item", its)]:
            for stage, weights in enumerate([np.ones(number), clicked, added, ordered]):
                history[entity][t + 1, :, stage] = np.bincount(
                    ids, weights=weights, minlength=history[entity].shape[1]
                ).astype(np.int32)
    for entity in history:
        np.cumsum(history[entity], axis=0, out=history[entity])

    day_g = np.sort(rng.integers(0, span, n_groups))
    hour_probs = np.array([2, 2, 3, 8, 9, 6, 3, 3, 4, 8, 10, 9, 6, 4, 3]) / 80
    groups = []
    # Logged candidate selection depends on popularity + a noisy relevance system.
    for g, day in enumerate(day_g):
        alive_users = np.flatnonzero(user_launch <= day)
        u = rng.choice(alive_users, p=user_activity[alive_users] / user_activity[alive_users].sum())
        available_items = np.flatnonzero(item_launch <= day)
        cand_pool = rng.choice(available_items, size=40, replace=False)
        cart_c = rng.choice(6, p=np.exp(user_vec[u] @ cat_vec.T) / np.exp(user_vec[u] @ cat_vec.T).sum())
        cart_v = .45 * user_vec[u] + .55 * cat_vec[cart_c] + rng.normal(0, .13, dim)
        cart_v /= np.linalg.norm(cart_v)
        raw_score = 1.4 * (item_vec[cand_pool] @ cart_v) + .15 * np.log1p(item_popularity[cand_pool]) + rng.normal(0, .35, len(cand_pool))
        # Logging policy drift changes which candidates are available for evaluation.
        if day >= 49:
            raw_score += .30 * (item_launch[cand_pool] >= 0)
        size = int(candidates) if candidates is not None else rng.integers(6, 13)
        selected = np.argsort(-raw_score)[:size]
        ids = cand_pool[selected]
        hour = int(rng.choice(np.arange(9, 24), p=hour_probs))
        surface = rng.choice(["cart", "checkout"], p=[.72, .28])
        zone = rng.choice(["zone_A", "zone_B", "zone_C"], p=[.5, .32, .18])
        total = max(120, user_budget[u] * rng.lognormal(-.15, .30))
        groups.append((g, day, u, ids, cart_c, cart_v, hour, surface, zone, total, raw_score[selected]))
    counts = np.array([len(x[3]) for x in groups])
    n = int(counts.sum())
    gid = np.repeat(np.arange(n_groups), counts)
    day = np.repeat(day_g, counts)
    users = np.concatenate([np.repeat(x[2], len(x[3])) for x in groups])
    items = np.concatenate([x[3] for x in groups])
    cart_c = np.concatenate([np.repeat(x[4], len(x[3])) for x in groups])
    cart_vectors = np.concatenate([np.tile(x[5], (len(x[3]), 1)) for x in groups])
    hour = np.concatenate([np.repeat(x[6], len(x[3])) for x in groups])
    surface = np.concatenate([np.repeat(x[7], len(x[3])) for x in groups])
    zone = np.concatenate([np.repeat(x[8], len(x[3])) for x in groups])
    cart_total = np.concatenate([np.repeat(x[9], len(x[3])) for x in groups]).round(0)
    raw_score = np.concatenate([x[10] for x in groups])
    positions = np.concatenate([np.arange(1, size + 1) for size in counts])
    time_index = warmup + day
    histories = {}
    for entity, ids in [("user", users), ("item", items)]:
        for window in [7, 30, 180]:
            histories[entity, window] = (
                history[entity][time_index, ids] - history[entity][time_index - window, ids]
            ).astype(float)
    # Guest sessions and old-client telemetry outages: missingness is not random.
    guest_g = rng.random(n_groups) < .13
    guest = guest_g[gid]
    old_app_g = rng.random(n_groups) < .22
    old_app = old_app_g[gid]
    outage = old_app & (day >= 36) & (day <= 40)
    for window in [7, 30, 180]:
        histories["user", window][guest] = 0
    promotion = (rng.random(n) < .14) | ((day >= 49) & (item_cat[items] == 1) & (rng.random(n) < .22))
    discount = np.where(promotion, rng.uniform(.10, .35, n), 0)
    price = np.round(item_price[items] * (1 - discount), 0)
    meal = ((hour >= 12) & (hour <= 14)) | ((hour >= 18) & (hour <= 21))
    load = np.clip(.45 + .35 * meal + .2 * (zone == "zone_C") + rng.normal(0, .18, n), 0, 1.6)
    eta = np.clip(17 + 16 * load + 8 * rng.random(n) + 4 * (day >= 49) + 3 * (surface == "checkout"), 12, 70)
    stock = rng.binomial(1, .972, n)
    rating = np.clip(4.2 + .22 * item_quality[items] + rng.normal(0, .15, n), 2, 5)
    item_age = day - item_launch[items]
    rating[(item_age < 7) | (rng.random(n) < .03)] = -1
    timestamp = pd.Timestamp("2025-02-01") + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hour, unit="h")
    data = {
        "row_id": np.array([f"syn_row_{i:06d}" for i in range(n)]),
        "group_id": np.array([f"syn_session_{i:05d}" for i in gid]),
        "user_id": np.array([f"syn_user_{i:05d}" for i in users]),
        "item_id": np.array([f"syn_item_{i:05d}" for i in items]),
        "timestamp": timestamp, "day": day, "hour": hour,
        "cart_category": cat_names[cart_c], "category": cat_names[item_cat[items]].astype(object),
        "surface": surface, "zone": zone,
        "place_format": np.where(item_place[items] % 3 == 0, "chain", "independent"),
        "cart_total": cart_total, "item_price": price, "eta_minutes": eta.round(1),
        "hist_impressions_7d": histories["item", 7][:, 0],
        "hist_adds_7d": histories["item", 7][:, 2],
        "rating": rating.round(2), "in_stock": stock, "item_age_days": item_age,
        "discount_share": discount, "delivery_load": load,
        "logging_position": positions, "guest": guest.astype(int),
    }
    stages = ["views", "clicks", "additions", "orders"]
    ratios = [("view_click", 1, 0), ("view_add", 2, 0), ("view_order", 3, 0),
              ("click_order", 3, 1), ("addition_order", 3, 2)]
    for entity in ["user", "item"]:
        prefix = "user_history_upsell" if entity == "user" else "product_upsell"
        for window in [7, 30, 180]:
            h = histories[entity, window]
            for j, stage in enumerate(stages):
                data[f"{prefix}_{stage}_{window}d"] = h[:, j]
            for name, numerator, denominator in ratios:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = h[:, numerator] / h[:, denominator]
                ratio[h[:, denominator] == 0] = np.nan
                data[f"{prefix}_{name}_conversion_{window}d"] = ratio
    # Distinct learned representations are noisy and correlated; uncertainty grows with sparse history.
    cart_affinity = (item_vec[items] * cart_vectors).sum(axis=1)
    user_affinity = (item_vec[items] * user_vec[users]).sum(axis=1)
    card_affinity = (item_vec[items] * cat_vec[cart_c]).sum(axis=1)
    support = histories["item", 30][:, 0]
    uncertainty = .08 + .38 / np.sqrt(1 + support / 20)
    for context, affinity in [("cart", cart_affinity), ("history", user_affinity), ("card", card_affinity)]:
        for encoding in ["", "_text"]:
            samples = affinity[:, None] + rng.normal(0, 1, (n, 4)) * uncertainty[:, None]
            if encoding:
                samples = .7 * samples + .3 * card_affinity[:, None] + rng.normal(0, .08, (n, 4))
            samples = np.clip(samples, -1, 1)
            for agg, vals in [("min", samples.min(axis=1)), ("avg", samples.mean(axis=1)), ("max", samples.max(axis=1))]:
                vals = vals.copy()
                vals[outage | ((context == "history") & guest)] = np.nan
                data[f"{context}_cosine{encoding}_similarity_{agg}"] = vals
    # Co-occurrence estimates with finite-support noise, not exact functions of the target.
    for prefix, aff in [
        ("product_npmi_to_cart", cart_affinity), ("product_npmi_to_user_history", user_affinity),
        ("products_npmi", card_affinity), ("products_card_npmi", card_affinity),
        ("cart_category_pmi", card_affinity), ("cart_category_npmi", card_affinity),
    ]:
        support_noise = .2 + 2 / np.sqrt(1 + support / 10)
        samples = aff[:, None] * 2 + rng.normal(0, 1, (n, 4)) * support_noise[:, None]
        if "npmi" in prefix:
            samples = np.tanh(samples)
        for agg, vals in [("min", samples.min(axis=1)), ("avg", samples.mean(axis=1)), ("max", samples.max(axis=1))]:
            vals = vals.copy()
            vals[(support < 5) | (rng.random(n) < .025) | (guest & ("user_history" in prefix))] = np.nan
            data[f"{prefix}_{agg}"] = vals
    for window in [7, 30]:
        h = histories["item", window]
        match_frac = np.clip(.25 + .3 * card_affinity, .02, .65)
        views = rng.binomial(h[:, 0].astype(int), match_frac)
        clicks = rng.binomial(views, np.nan_to_num(h[:, 1] / np.maximum(1, h[:, 0])))
        adds = rng.binomial(clicks, np.nan_to_num(h[:, 2] / np.maximum(1, h[:, 1])))
        for stage, vals in [("views", views), ("clicks", clicks), ("additions", adds)]:
            data[f"product_cart_upsell_{stage}_{window}d"] = vals
        data[f"product_cart_upsell_additions_views_conversion_{window}d"] = np.where(views > 0, adds / np.maximum(views, 1), np.nan)
        data[f"product_cart_upsell_clicks_views_conversion_{window}d"] = np.where(views > 0, clicks / np.maximum(views, 1), np.nan)
    for window in [30, 90, 180]:
        # Biased/noisy historical profile; price preference is not directly observed.
        bill = user_budget[users] * rng.lognormal(0, .18 * np.sqrt(30 / window), n)
        bill[guest] = np.nan
        data[f"catalog_user_bill_avg_{window}d"] = bill
        data[f"catalog_user_delivery_fee_avg_{window}d"] = np.where(guest, np.nan, np.clip(70 + .045 * bill + rng.normal(0, 20, n), 0, 500))
        data[f"catalog_user_margin_avg_{window}d"] = bill * rng.uniform(.08, .18, n)
    data.update({
        "raw_cb_relevance": raw_score,
        "cb_relevance": 1 / (1 + np.exp(-(raw_score + rng.normal(0, .10, n)))),
        "smart_category_relevance": card_affinity + rng.normal(0, .12, n),
        "product_category_cart_similarity": card_affinity,
        "product_category_history_similarity": np.where(guest, np.nan, user_affinity + rng.normal(0, .2, n)),
        "last_order_category_similarity": np.where(guest, np.nan, user_affinity + rng.normal(0, .3, n)),
        "candidate_is_personal": (~guest & (raw_score > 1)).astype(int),
        "is_last_ordered_place": (~guest & (item_place[items] == (users % np_place))).astype(int),
        "is_last_ordered_brand": (~guest & (item_place[items] % 10 == users % 10)).astype(int),
        "FromPlaceProfile_OrdersCount": np.exp(8 + place_quality[item_place[items]]),
        "FromPlaceProfile_PlaceIsNew": (item_age < 14).astype(int),
        "FromPlaceProfile_PlaceTotalCTR": 1 / (1 + np.exp(1.5 - place_quality[item_place[items]])),
        "FromPlaceProfile_PlaceTotalCTO": 1 / (1 + np.exp(2 - place_quality[item_place[items]])),
        "FromPlaceProfile_PlaceAverageUserCount": np.exp(6 + .5 * place_quality[item_place[items]]),
        "median_product_price": item_price[items],
        "product_photo_share": rng.beta(8, 2, n),
        "popularity_rank": np.argsort(np.argsort(-item_popularity))[items].astype(float),
        "user_retention": np.where(guest, np.nan, 1 - np.exp(-histories["user", 180][:, 3] / 30)),
        "order_retention": np.where(guest, np.nan, histories["user", 7][:, 3] / (histories["user", 30][:, 3] + 1)),
    })
    for suffix, weight in [("orders", 1), ("quantity", 1.4), ("gmv", 1.2)]:
        denom = np.maximum(histories["item", 180][:, 3].mean(), 1)
        data[f"product_frac_in_{suffix}"] = histories["item", 180][:, 3] / (denom * ni) * weight
    for j in range(dim):
        data[f"item_embedding_{j:02d}"] = item_vec[items, j]
        data[f"cart_embedding_{j:02d}"] = cart_vectors[:, j]
    # Mixture of behavioral regimes + competition. No engineered column is copied into y.
    segment = user_segment[users]
    effective_price = price / (user_budget[users] + 100)
    latent_match = 2.3 * user_affinity + 1.6 * cart_affinity
    sensitivity = np.select([segment == 0, segment == 1], [4.3, 1.8], default=.7)
    price_effect = -sensitivity * np.log1p(3 * effective_price)
    urgency = np.select([segment == 0, segment == 1], [.7, 1.1], default=1.8)
    eta_effect = -urgency * (np.maximum(eta - (24 + 6 * (surface == "cart")), 0) / 20) ** 1.5
    context_shift = (day >= 49) * (.35 * (item_cat[items] == 1) - .35 * (item_cat[items] == 4))
    utility = (
        -.35 + latent_match + .5 * item_quality[items] + price_effect + eta_effect
        + .65 * discount + .25 * meal - .08 * (positions - 1)
        + .4 * (segment == 2) * card_affinity * meal
        + context_shift + rng.normal(0, .65, n)
    )
    # Shared session shock, variable outside option and substitution among candidates.
    session_shock = rng.normal(0, .6, n_groups)
    utility += session_shock[gid]
    target = np.zeros(n, dtype=int)
    offsets = np.r_[0, counts.cumsum()]
    for g in range(n_groups):
        a, b = offsets[g:g + 2]
        weights = np.exp(np.clip(utility[a:b], -12, 8)) * stock[a:b]
        outside = np.exp(.65 + .30 * (groups[g][7] == "checkout"))
        probs = np.r_[weights, outside]
        choice = rng.choice(len(probs), p=probs / probs.sum())
        if choice < b - a:
            target[a + choice] = 1
    data["target"] = target
    data["post_action_cart_value"] = cart_total + target * price
    data["feature_snapshot_at"] = pd.to_datetime(timestamp).normalize()
    data["label_ready_at"] = pd.DatetimeIndex(timestamp).shift(30, freq="min")
    data["dataset"] = np.select(
        [day <= 34, (day >= 36) & (day <= 47), day >= 49],
        ["train", "valid", "test"], default="gap",
    )
    frame = pd.DataFrame(data)
    frame.loc[rng.random(n) < .012, "category"] = None
    return frame

# %% features
RAW_CAT = ["cart_category", "category", "surface", "zone", "place_format"]
META_COLUMNS = {"day", "target", "logging_position", "post_action_cart_value"}
def numeric_columns(df):
    return [c for c in df.select_dtypes("number").columns if c not in META_COLUMNS]

SCHEMA_FEATURES = ["log_price", "eta_squared", "hour_sin", "hour_cos"]
PROFILE_FEATURES = ["rating_missing", "no_history", "smoothed_add_rate"]
DOMAIN_FEATURES = ["price_to_cart", "meal_time", "eta_over_30", "meal_eta_penalty", "complement"]
EXPERT_FEATURES = [
    "relative_price_in_group", "eta_vs_group", "reliable_cart_affinity",
    "recent_item_interest", "user_price_ratio", "affinity_agreement",
    "recent_user_add_rate", "relative_baseline_score",
]
FEATURE_SETS = {
    "raw": [],
    "schema": SCHEMA_FEATURES,
    "profile": SCHEMA_FEATURES + PROFILE_FEATURES,
    "domain": SCHEMA_FEATURES + PROFILE_FEATURES + DOMAIN_FEATURES,
    "expert": SCHEMA_FEATURES + PROFILE_FEATURES + DOMAIN_FEATURES + EXPERT_FEATURES,
}
def make_features(df, setup="raw"):
    """Pure transformation of one inference snapshot; no targets or future joins."""
    x = df[numeric_columns(df) + RAW_CAT].copy()
    x["rating"] = x["rating"].replace(-1, np.nan)
    for c in RAW_CAT:
        x[c] = x[c].fillna("__missing__").astype(str)
    # CatBoost handles other numeric NaN natively; rating has a documented sentinel.
    x["rating"] = x["rating"].fillna(-1)
    extra = pd.DataFrame(index=df.index)
    extra["log_price"] = np.log1p(df["item_price"])
    extra["eta_squared"] = (df["eta_minutes"] / 30) ** 2
    extra["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    extra["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    extra["rating_missing"] = (df["rating"].isna() | df["rating"].eq(-1)).astype(int)
    extra["no_history"] = df["hist_impressions_7d"].eq(0).astype(int)
    extra["smoothed_add_rate"] = (df["hist_adds_7d"] + 2) / (df["hist_impressions_7d"] + 20)
    extra["price_to_cart"] = df["item_price"] / df["cart_total"].clip(lower=1)
    extra["meal_time"] = (df["hour"].between(12, 14) | df["hour"].between(18, 21)).astype(int)
    extra["eta_over_30"] = (df["eta_minutes"] - 30).clip(lower=0)
    extra["meal_eta_penalty"] = extra["meal_time"] * extra["eta_over_30"]
    extra["complement"] = (
        (df["cart_category"].eq("pizza") & df["category"].isin(["drink", "dessert"])) |
        (df["cart_category"].eq("main") & df["category"].isin(["drink", "salad"])) |
        (df["cart_category"].eq("salad") & df["category"].isin(["soup", "drink"]))
    ).astype(int)
    support = df["product_cart_upsell_views_30d"]
    extra["reliable_cart_affinity"] = df["product_npmi_to_cart_avg"].fillna(0) * support / (support + 40)
    extra["recent_item_interest"] = np.log1p(df["product_upsell_views_7d"]) - np.log1p(df["product_upsell_views_30d"] / 4)
    extra["user_price_ratio"] = df["item_price"] / df["catalog_user_bill_avg_30d"].fillna(df["cart_total"]).clip(lower=1)
    extra["affinity_agreement"] = df["cart_cosine_similarity_avg"].fillna(0) * df["history_cosine_similarity_avg"].fillna(0)
    extra["recent_user_add_rate"] = (df["user_history_upsell_additions_7d"] + 1) / (df["user_history_upsell_views_7d"] + 20)
    extra["relative_baseline_score"] = df["raw_cb_relevance"] - df.groupby("group_id")["raw_cb_relevance"].transform("mean")
    extra["relative_price_in_group"] = df["item_price"] / df.groupby("group_id")["item_price"].transform("median").clip(lower=1)
    extra["eta_vs_group"] = df["eta_minutes"] - df.groupby("group_id")["eta_minutes"].transform("min")
    return pd.concat([x, extra[FEATURE_SETS[setup]]], axis=1)

def new_catboost(iterations=200, depth=4, seed=SEED):
    return CatBoostClassifier(
        iterations=iterations, depth=depth, learning_rate=.06,
        loss_function="Logloss", random_seed=seed, thread_count=2,
        verbose=False, allow_writing_files=False, l2_leaf_reg=5,
    )

def fit_catboost(train, setup, iterations=200, depth=4):
    model = new_catboost(iterations, depth)
    model.fit(make_features(train, setup), train.target, cat_features=RAW_CAT)
    return model

def fit_linear(train, setup="raw"):
    x = make_features(train, setup)
    numeric = [c for c in x if c not in RAW_CAT]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), RAW_CAT),
    ])
    model = make_pipeline(pre, LogisticRegression(max_iter=700, C=.7, random_state=SEED))
    model.fit(x, train.target)
    return model

# %% metrics
def ranking_per_group(df, scores, k=3):
    """Binary NDCG, stable ID tie-break; no-positive groups excluded and reported."""
    z = df[["group_id", "row_id", "target"]].copy()
    z["score"] = np.asarray(scores)
    z = z.sort_values(["group_id", "score", "row_id"], ascending=[True, False, True])
    z["rank"] = z.groupby("group_id").cumcount() + 1
    z["gain"] = np.where(z["rank"] <= k, z["target"] / np.log2(z["rank"] + 1), 0.)
    dcg = z.groupby("group_id")["gain"].sum()
    positives = z.groupby("group_id")["target"].sum()
    idcg = positives.map(lambda v: np.sum(1 / np.log2(np.arange(2, min(int(v), k) + 2))))
    return (dcg / idcg.replace(0, np.nan)).dropna()

def evaluate(df, proba):
    p = np.clip(np.asarray(proba), 1e-6, 1 - 1e-6)
    ndcg = ranking_per_group(df, p)
    return {
        "ROC AUC": roc_auc_score(df.target, p),
        "PR AUC (AP)": average_precision_score(df.target, p),
        "LogLoss": log_loss(df.target, p),
        "NDCG@3": ndcg.mean(),
        "groups_with_add": len(ndcg),
        "groups_total": df.group_id.nunique(),
    }

def paired_ndcg_ci(df, a, b, seed=SEED, repeats=1000):
    """Paired cluster bootstrap: repeated sessions of a user stay together."""
    diff = ranking_per_group(df, b) - ranking_per_group(df, a)
    users = df.groupby("group_id")["user_id"].first().reindex(diff.index)
    clustered = pd.DataFrame({"delta": diff, "user": users}).groupby("user").delta.agg(["sum", "count"])
    values = clustered.to_numpy()
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(repeats):
        sample = values[rng.integers(0, len(values), len(values))]
        boot.append(sample[:, 0].sum() / sample[:, 1].sum())
    return {"delta": diff.mean(), "ci_low": np.quantile(boot, .025),
            "ci_high": np.quantile(boot, .975), "sessions": len(diff),
            "user_clusters": len(clustered)}

def profile_for_llm(train):
    numeric = train[numeric_columns(train)]
    return {
        "rows": len(train), "groups": train.group_id.nunique(),
        "numeric_quantiles": numeric.quantile([0, .05, .5, .95, 1]).round(3).to_dict(),
        "missing_share": train[numeric_columns(train) + RAW_CAT].isna().mean().round(4).to_dict(),
        "rating_minus_one_share": float(train.rating.eq(-1).mean()),
        "zero_history_share": float(train.hist_impressions_7d.eq(0).mean()),
        "category_counts": [{"value": None if pd.isna(value) else str(value), "count": int(count)}
                            for value, count in train.category.value_counts(dropna=False).items()],
    }

# %% text_demo
def make_text_benchmark():
    # Authored Russian menu texts and labels, not real menus or LLM outputs.
    dishes = [
        ("a01", 'Creamy mushroom soup with cream', "soup", "warm", True, False),
        ("a02", 'Tomato and bean soup without meat', "soup", "warm", False, False),
        ("a03", 'Salad with tomatoes, cucumber and herbs', "salad", "cold", False, False),
        ("a04", 'Salad with cheese and tomatoes', "salad", "cold", True, False),
        ("a05", 'Lemon lemonade without sugar', "drink", "cold", False, False),
        ("a06", 'Sweet berry drink with sugar', "drink", "cold", False, True),
        ("a07", 'Chocolate cake with cream frosting', "dessert", "cold", True, True),
        ("a08", 'Apple pie with sugar', "dessert", "warm", False, True),
        ("a09", 'Hot lemon tea without sugar', "drink", "warm", False, False),
        ("a10", 'Pasta with cheese and cream sauce', "main", "warm", True, False),
        ("a11", 'Vegetable soup with potatoes, without cream', "soup", "warm", False, False),
        ("a12", 'Cucumber and cabbage salad without cheese', "salad", "cold", False, False),
    ]
    catalog = pd.DataFrame(dishes, columns=["item_id", "description", "kind", "temperature", "dairy", "sugar"])
    queries = [
        ("q01", 'soup without cream', "soup", None, False, None),
        ("q02", 'salad without cheese', "salad", None, False, None),
        ("q03", 'drink without sugar', "drink", None, None, False),
        ("q04", 'hot drink', "drink", "warm", None, None),
        ("q05", 'sweet dessert', "dessert", None, None, True),
    ]
    query_df = pd.DataFrame(queries, columns=["query_id", "text", "kind", "temperature", "dairy", "sugar"])
    records = []
    for q in query_df.to_dict("records"):
        for d in catalog.to_dict("records"):
            ok = d["kind"] == q["kind"]
            for key in ["temperature", "dairy", "sugar"]:
                if pd.notna(q[key]):
                    ok = ok and d[key] == q[key]
            records.append({"query_id": q["query_id"], "item_id": d["item_id"],
                            "query": q["text"], "description": d["description"],
                            "gold_relevant": int(ok)})
    return catalog, query_df, pd.DataFrame(records)
