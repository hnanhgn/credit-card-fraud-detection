"""Feature groups from the original holdout experiments."""

import numpy as np
from sklearn.preprocessing import OneHotEncoder


def make_features(df, groups):
    """Add the requested LightGBM feature groups."""
    x = df.copy()
    groups = set(groups)
    risk_flags = [
        "is_foreign_transaction",
        "is_new_merchant",
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch",
        "is_ai_generated_scam_attempt",
    ]
    risk_flag_count = x[risk_flags].astype("int8").sum(axis=1)
    if "signals" in groups:
        x["risk_flag_count"] = risk_flag_count
        x["location_identity_risk_count"] = (
            x["is_foreign_transaction"].astype("int8")
            + x["used_vpn"].astype("int8")
            + x["ip_country_mismatch"].astype("int8")
            + x["billing_shipping_mismatch"].astype("int8")
        )
        x["rare_alert_count"] = (
            x["ip_country_mismatch"].astype("int8")
            + x["billing_shipping_mismatch"].astype("int8")
            + x["is_ai_generated_scam_attempt"].astype("int8")
        )
        x["has_any_risk_flag"] = (risk_flag_count >= 1).astype("int8")
        x["has_multiple_risk_flags"] = (risk_flag_count >= 2).astype("int8")
        x["billing_x_ai_scam"] = (
            x["billing_shipping_mismatch"].astype(bool)
            & x["is_ai_generated_scam_attempt"].astype(bool)
        ).astype("int8")
        x["vpn_x_ip_mismatch"] = (
            x["used_vpn"].astype(bool) & x["ip_country_mismatch"].astype(bool)
        ).astype("int8")
        x["foreign_x_ip_mismatch"] = (
            x["is_foreign_transaction"].astype(bool) & x["ip_country_mismatch"].astype(bool)
        ).astype("int8")
        x["new_merchant_x_foreign"] = (
            x["is_new_merchant"].astype(bool) & x["is_foreign_transaction"].astype(bool)
        ).astype("int8")
    if "cvv" in groups:
        x["cvv_retry_ge_1"] = (x["cvv_retry_count"] >= 1).astype("int8")
        x["cvv_retry_ge_2"] = (x["cvv_retry_count"] >= 2).astype("int8")
        x["cvv_x_ip_mismatch"] = x["cvv_retry_count"] * x["ip_country_mismatch"].astype("int8")
        x["cvv_x_vpn"] = x["cvv_retry_count"] * x["used_vpn"].astype("int8")
        x["cvv_x_foreign"] = x["cvv_retry_count"] * x["is_foreign_transaction"].astype("int8")
        x["cvv_x_no_auth"] = x["cvv_retry_count"] * (
            x["auth_method"] == "No Authentication"
        ).astype("int8")
    if "velocity" in groups:
        time_denominator = x["hours_since_last_txn"] + 1.0
        x["txn_per_hour_since_last"] = x["txn_count_last_24h"] / time_denominator
        x["velocity_per_hour_since_last"] = x["velocity_score"] / time_denominator
        x["velocity_x_txn_count"] = x["velocity_score"] * x["txn_count_last_24h"]
        x["velocity_x_risk_count"] = x["velocity_score"] * risk_flag_count
        x["last_txn_within_1h"] = (x["hours_since_last_txn"] < 1).astype("int8")
        x["high_txn_count"] = (x["txn_count_last_24h"] >= 5).astype("int8")
    if "amount_risk" in groups:
        x["log_amount_usd"] = np.log1p(x["amount_usd"].clip(lower=0))
        x["log_account_balance_usd"] = np.log1p(x["account_balance_usd"].clip(lower=0))
        x["amount_to_balance"] = x["amount_usd"] / (x["account_balance_usd"] + 1.0)
        x["log_amount_x_merchant_risk"] = x["log_amount_usd"] * x["merchant_risk_score"]
        x["amount_x_billing_mismatch"] = x["log_amount_usd"] * x[
            "billing_shipping_mismatch"
        ].astype("int8")
        x["amount_x_foreign"] = x["log_amount_usd"] * x["is_foreign_transaction"].astype("int8")
    if "merchant_risk" in groups:
        x["merchant_risk_x_new"] = x["merchant_risk_score"] * x["is_new_merchant"].astype("int8")
        x["merchant_risk_x_foreign"] = x["merchant_risk_score"] * x[
            "is_foreign_transaction"
        ].astype("int8")
        x["merchant_risk_x_no_auth"] = x["merchant_risk_score"] * (
            x["auth_method"] == "No Authentication"
        ).astype("int8")
        x["merchant_risk_x_risk_count"] = x["merchant_risk_score"] * risk_flag_count
    if "categorical_interactions" in groups:

        def combine_categories(col1, col2):
            return (
                x[col1].astype("string").fillna("missing")
                + "__"
                + x[col2].astype("string").fillna("missing")
            )

        x["merchant__auth"] = combine_categories("merchant_category", "auth_method")
        x["auth__channel"] = combine_categories("auth_method", "channel")
        x["channel__device"] = combine_categories("channel", "device_type")
        x["merchant__channel"] = combine_categories("merchant_category", "channel")
    if "time" in groups:
        x["hour_sin"] = np.sin(2 * np.pi * x["time_of_day_hour"] / 24)
        x["hour_cos"] = np.cos(2 * np.pi * x["time_of_day_hour"] / 24)
        x["day_sin"] = np.sin(2 * np.pi * x["day_of_week"] / 7)
        x["day_cos"] = np.cos(2 * np.pi * x["day_of_week"] / 7)
        x["is_night"] = ((x["time_of_day_hour"] <= 5) | (x["time_of_day_hour"] >= 23)).astype(
            "int8"
        )
    return x


def auth_cvv(frame):
    values = frame["auth_method"] + "_" + frame["cvv_retry_count"].astype(str)
    return values.to_frame("auth_cvv")


def fit_fe_matrices(fit, other, fit_base, other_base, groups):
    if not groups:
        return (fit_base, other_base)
    auth_encoder = None
    if "auth" in groups:
        auth_encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        ).fit(auth_cvv(fit))
    merchant_medians = None
    if "amount" in groups:
        merchant_medians = fit.groupby("merchant_category")["amount_usd"].median()
        global_median = fit["amount_usd"].median()
    risk_cols = ["used_vpn", "ip_country_mismatch", "billing_shipping_mismatch"]

    def transform(frame, base):
        blocks = [base]
        if auth_encoder is not None:
            blocks.append(auth_encoder.transform(auth_cvv(frame)))
        if merchant_medians is not None:
            amount = frame["amount_usd"]
            typical_amount = frame["merchant_category"].map(merchant_medians)
            typical_amount = typical_amount.fillna(global_median)
            balance = frame["account_balance_usd"]
            blocks.append((amount / typical_amount).to_numpy(dtype=np.float32))
            blocks.append((amount / balance.where(balance > 0)).to_numpy(dtype=np.float32))
        if "risk" in groups:
            risk_count = frame[risk_cols].sum(axis=1)
            blocks.append(risk_count.to_numpy(dtype=np.float32))
        return np.column_stack(blocks)

    return (transform(fit, fit_base), transform(other, other_base))
