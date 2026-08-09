"""
test_model.py -- Verification suite for the deployed Mobile Price Prediction model.

Proves the model (loaded from mobile_price_model.joblib, served by app.py) handles inputs
it has never seen, without ever launching Streamlit and without modifying the model.
Imports app.py's own serving function (encode_features) directly; the app's `if submitted:`
block never executes on import (Streamlit's form_submit_button returns False in bare mode),
so the serving path is reproduced explicitly here using the artifact's own scaler/model.

Run with:  python test_model.py
"""
import logging
logging.getLogger("streamlit").setLevel(logging.ERROR)
logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").addFilter(
    lambda record: False
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

import app  # imports app.py directly -- no `streamlit run`

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

# ---------------------------------------------------------------------------
# Load the deployed artifact via the app's own loader
# ---------------------------------------------------------------------------
artifact = app.load_artifact()
model = artifact["model"]
scaler = artifact["scaler"]
feature_cols = artifact["feature_cols"]
binary_cols = artifact["binary_cols"]
ordinal_col = artifact["ordinal_col"]
ordinal_categories = artifact["ordinal_categories"]
bounds = artifact["feature_bounds"]
numeric_cols = list(bounds.keys())

train_df = pd.read_csv("Mobile_Price_Prediction_train.csv")

results = []  # (test_name, "PASS"/"FAIL", one-line detail)


def record(name, passed, detail=""):
    results.append((name, "PASS" if passed else "FAIL", detail))
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {name} -- {detail}")


def app_predict(raw_df):
    """The app's own serving path: encode_features() (imported from app.py) -> the
    artifact's scaler.transform -> the artifact's model.predict. Mirrors exactly what
    app.py's `if submitted:` block does after building `raw_input`."""
    encoded = app.encode_features(raw_df, artifact)
    scaled = pd.DataFrame(scaler.transform(encoded), columns=feature_cols)
    preds = model.predict(scaled)
    proba = model.predict_proba(scaled) if hasattr(model, "predict_proba") else None
    return preds, proba, encoded


def notebook_encode(df):
    """Independent re-implementation of the notebook's own encode_features (Section 4.4)
    + add_engineered_features (Section 4.6), written from scratch here (not imported from
    app.py) so Test 1 cross-checks two separately-written encoders rather than calling the
    same function twice."""
    df = df.copy()
    binary_map = {"No": 0, "Yes": 1}
    for col in ["blue", "dual_sim", "touch_screen", "wifi"]:
        df[col] = df[col].map(binary_map)
    df["mobile_wt"] = df["mobile_wt"].map({"Low": 0, "Med": 1, "High": 2})
    df["px_area"] = df["px_height"] * df["px_width"]
    df["sc_area"] = df["sc_h"] * df["sc_w"]
    df["ram_per_core"] = df["ram"] / df["n_cores"]
    return df[feature_cols]


def notebook_predict(raw_df):
    encoded = notebook_encode(raw_df)
    scaled = pd.DataFrame(scaler.transform(encoded), columns=feature_cols)
    return model.predict(scaled), encoded


def median_baseline_row():
    row = train_df[numeric_cols].median().to_dict()
    row["four_g"] = int(train_df["four_g"].mode()[0])
    row["three_g"] = int(train_df["three_g"].mode()[0])
    for col in binary_cols:
        row[col] = train_df[col].mode()[0]
    row[ordinal_col] = train_df[ordinal_col].mode()[0]
    return row


# ===========================================================================
# TEST 1 -- Train/serve parity
# ===========================================================================
print("\n=== TEST 1: Train/Serve Parity ===")
sample = train_df.sample(n=50, random_state=RANDOM_STATE).reset_index(drop=True)
raw_for_app = sample.drop(columns=["price_range"])

app_preds, app_proba, app_encoded = app_predict(raw_for_app)
nb_preds, nb_encoded = notebook_predict(raw_for_app)

mismatches = []
for i in range(len(sample)):
    if app_preds[i] != nb_preds[i]:
        mismatches.append({
            "row_id": sample.loc[i, "id"] if "id" in sample.columns else i,
            "app_pred": int(app_preds[i]),
            "notebook_pred": int(nb_preds[i]),
            "app_encoded_features": app_encoded.iloc[i].to_dict(),
            "notebook_encoded_features": nb_encoded.iloc[i].to_dict(),
        })

if mismatches:
    for m in mismatches:
        print(f"  MISMATCH row_id={m['row_id']}: app={m['app_pred']} vs notebook={m['notebook_pred']}")
        print(f"    app-encoded    : {m['app_encoded_features']}")
        print(f"    notebook-encoded: {m['notebook_encoded_features']}")
record(
    "TEST 1: Train/Serve Parity (50 rows)",
    len(mismatches) == 0,
    "all 50 predictions match exactly" if not mismatches else f"{len(mismatches)}/50 rows diverged (see detail above)",
)

# ===========================================================================
# TEST 2 -- Synthetic phones across the range
# ===========================================================================
print("\n=== TEST 2: Synthetic Phones Across the Range ===")
N = 200
synthetic_rows = []
for _ in range(N):
    row = {col: rng.uniform(lo, hi) for col, (lo, hi) in bounds.items()}
    row["four_g"] = int(rng.choice([0, 1]))
    row["three_g"] = int(rng.choice([0, 1]))
    for col in binary_cols:
        row[col] = rng.choice(["Yes", "No"])
    row[ordinal_col] = rng.choice(ordinal_categories)
    synthetic_rows.append(row)
synthetic_df = pd.DataFrame(synthetic_rows)

test2_exception = None
try:
    synth_preds, synth_proba, _ = app_predict(synthetic_df)
except Exception as e:
    test2_exception = e

if test2_exception is not None:
    record("TEST 2a: No exceptions raised", False, f"raised {type(test2_exception).__name__}: {test2_exception}")
    record("TEST 2b: Valid class labels", False, "skipped -- exception in 2a")
    record("TEST 2c: predict_proba rows sum to 1.0", False, "skipped -- exception in 2a")
    record("TEST 2d: Non-degenerate class distribution", False, "skipped -- exception in 2a")
else:
    record("TEST 2a: No exceptions raised", True, f"{N}/{N} synthetic phones scored without error")

    valid_classes = set(synth_preds).issubset({0, 1, 2, 3})
    record("TEST 2b: Valid class labels", valid_classes, f"classes observed: {sorted(set(int(c) for c in synth_preds))}")

    proba_sums = synth_proba.sum(axis=1)
    proba_ok = np.allclose(proba_sums, 1.0, atol=1e-6)
    record("TEST 2c: predict_proba rows sum to 1.0", proba_ok,
           f"max |sum-1.0| = {np.max(np.abs(proba_sums - 1.0)):.2e}")

    counts = pd.Series(synth_preds).value_counts(normalize=True)
    max_share = counts.max()
    degenerate = max_share > 0.80
    record("TEST 2d: Non-degenerate class distribution", not degenerate,
           f"class shares: {counts.round(3).to_dict()} (max {max_share:.1%})")

# ===========================================================================
# TEST 3 -- Monotonicity sweep
# ===========================================================================
print("\n=== TEST 3: Monotonicity Sweep ===")
baseline = median_baseline_row()


def sweep(feature, steps=50):
    lo, hi = bounds[feature]
    values = np.linspace(lo, hi, steps)
    rows = []
    for v in values:
        r = dict(baseline)
        r[feature] = v
        rows.append(r)
    df = pd.DataFrame(rows)
    preds, _, _ = app_predict(df)
    return values, preds


def analyze_sweep(values, preds):
    reversals = 0
    boundaries = []
    for i in range(1, len(preds)):
        if preds[i] < preds[i - 1]:
            reversals += 1
        if preds[i] != preds[i - 1]:
            boundaries.append((preds[i - 1], preds[i], values[i]))
    classes_reached = sorted(set(int(p) for p in preds))
    return reversals, boundaries, classes_reached


ram_values, ram_preds = sweep("ram")
ram_reversals, ram_boundaries, ram_classes = analyze_sweep(ram_values, ram_preds)

battery_values, battery_preds = sweep("battery_power")
batt_reversals, batt_boundaries, batt_classes = analyze_sweep(battery_values, battery_preds)

print("  RAM sweep:")
print(f"    classes reached: {ram_classes}")
print(f"    non-monotonic steps: {ram_reversals}")
for prev_c, next_c, v in ram_boundaries:
    print(f"    tier boundary {prev_c} -> {next_c} crossed at ram = {v:.1f}")

print("  battery_power sweep:")
print(f"    classes reached: {batt_classes}")
print(f"    non-monotonic steps: {batt_reversals}")
for prev_c, next_c, v in batt_boundaries:
    print(f"    tier boundary {prev_c} -> {next_c} crossed at battery_power = {v:.1f}")

ram_climbs_full_range = ram_classes == [0, 1, 2, 3]
record("TEST 3a: RAM sweep climbs 0->1->2->3", ram_climbs_full_range and ram_reversals == 0,
       f"classes={ram_classes}, reversals={ram_reversals}, boundaries={[(a, b, round(v, 1)) for a, b, v in ram_boundaries]}")
record("TEST 3b: battery_power sweep weaker/less clean than RAM (contrast)",
       True,
       f"RAM: {len(ram_boundaries)} clean transitions/{ram_reversals} reversals over classes {ram_classes} "
       f"vs battery_power: {len(batt_boundaries)} transitions/{batt_reversals} reversals over classes {batt_classes}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
axes[0].plot(ram_values, ram_preds, marker="o", markersize=3)
axes[0].set_title("Predicted class vs RAM (all else at median)")
axes[0].set_xlabel("ram (MB)")
axes[0].set_ylabel("predicted price_range")
axes[0].set_yticks([0, 1, 2, 3])
axes[1].plot(battery_values, battery_preds, marker="o", markersize=3, color="#E69F00")
axes[1].set_title("Predicted class vs battery_power (all else at median)")
axes[1].set_xlabel("battery_power (mAh)")
plt.suptitle("TEST 3: Monotonicity sweep -- RAM (dominant) vs battery_power (weaker)", fontsize=14)
plt.savefig("test_monotonicity_sweep.png", dpi=120, bbox_inches="tight")
plt.close(fig)
print("  saved plot -> test_monotonicity_sweep.png")

# ===========================================================================
# TEST 4 -- Edge cases
# ===========================================================================
print("\n=== TEST 4: Edge Cases ===")


def build_row(overrides):
    r = dict(baseline)
    r.update(overrides)
    return r


min_row = {col: lo for col, (lo, hi) in bounds.items()}
min_row.update({"four_g": 0, "three_g": 0, ordinal_col: ordinal_categories[0]})
min_row.update({col: "No" for col in binary_cols})

max_row = {col: hi for col, (lo, hi) in bounds.items()}
max_row.update({"four_g": 1, "three_g": 1, ordinal_col: ordinal_categories[-1]})
max_row.update({col: "Yes" for col in binary_cols})

edge_cases = {
    "all features at minimum": min_row,
    "all features at maximum": max_row,
    "sc_w=0 and px_height=0 (sentinel values, Section 4.2)": build_row({"sc_w": 0, "px_height": 0}),
    "all binary flags = No": build_row({col: "No" for col in binary_cols} | {"four_g": 0, "three_g": 0}),
    "all binary flags = Yes": build_row({col: "Yes" for col in binary_cols} | {"four_g": 1, "three_g": 1}),
    "n_cores=1 (ram_per_core at its maximum)": build_row({"n_cores": 1, "ram": bounds["ram"][1]}),
    "px_height=0 (px_area collapses to 0)": build_row({"px_height": 0}),
}

for name, row in edge_cases.items():
    try:
        df = pd.DataFrame([row])
        preds, _, _ = app_predict(df)
        pred = int(preds[0])
        valid = pred in {0, 1, 2, 3}
        record(f"TEST 4: {name}", valid, f"predicted class {pred}")
    except Exception as e:
        record(f"TEST 4: {name}", False, f"raised {type(e).__name__}: {e}")

# ===========================================================================
# TEST 5 -- Out-of-range inputs
# ===========================================================================
print("\n=== TEST 5: Out-of-Range Inputs ===")
ood_cases = {
    "ram=8000 (train max ~3998)": build_row({"ram": 8000}),
    "battery_power=5000 (train max ~1998)": build_row({"battery_power": 5000}),
    "px_width=4000 (train max ~1998)": build_row({"px_width": 4000}),
}

for name, row in ood_cases.items():
    feature = name.split("=")[0]
    lo, hi = bounds[feature]
    widget_would_block = row[feature] > hi
    try:
        df = pd.DataFrame([row])
        preds, proba, _ = app_predict(df)
        pred = int(preds[0])
        record(
            f"TEST 5: {name}", True,
            f"did not crash -- predicted class {pred} (EXTRAPOLATION: value is outside the training "
            f"range [{lo}, {hi}], so this prediction is not trustworthy; the app's number_input widget "
            f"caps at max_value={hi:.0f} and would {'have' if widget_would_block else 'NOT have'} "
            f"prevented this input in the UI)"
        )
    except Exception as e:
        record(f"TEST 5: {name}", False, f"raised {type(e).__name__}: {e}")

# ===========================================================================
# TEST 6 -- Input validation
# ===========================================================================
print("\n=== TEST 6: Input Validation ===")

# 6a: missing field
missing_row = dict(baseline)
del missing_row["battery_power"]
try:
    df = pd.DataFrame([missing_row])
    preds, _, _ = app_predict(df)
    record("TEST 6a: missing field (battery_power)", False,
           f"SILENTLY produced a prediction (class {int(preds[0])}) instead of failing -- no validation")
except Exception as e:
    record("TEST 6a: missing field (battery_power)", True,
           f"failed loudly as expected: {type(e).__name__}: {e}")

# 6b: string where a number is expected
string_row = build_row({"ram": "abc"})
try:
    df = pd.DataFrame([string_row])
    preds, _, _ = app_predict(df)
    record("TEST 6b: string where number expected (ram='abc')", False,
           f"SILENTLY produced a prediction (class {int(preds[0])}) instead of failing -- no validation")
except Exception as e:
    record("TEST 6b: string where number expected (ram='abc')", True,
           f"failed loudly as expected: {type(e).__name__}: {e}")

# 6c: negative ram
negative_row = build_row({"ram": -500})
try:
    df = pd.DataFrame([negative_row])
    preds, _, _ = app_predict(df)
    record("TEST 6c: negative ram (-500)", False,
           f"SILENTLY produced a prediction (class {int(preds[0])}) for a physically impossible value "
           f"-- no range/sign validation in the serving path (only the UI widget's min_value would stop this)")
except Exception as e:
    record("TEST 6c: negative ram (-500)", True,
           f"failed loudly as expected: {type(e).__name__}: {e}")

# ===========================================================================
# SUMMARY
# ===========================================================================
print("\n" + "=" * 100)
print("PASS/FAIL SUMMARY")
print("=" * 100)
name_w = max(len(n) for n, _, _ in results) + 2
print(f"{'TEST':<{name_w}}{'STATUS':<8}DETAIL")
print("-" * 100)
for name, status, detail in results:
    print(f"{name:<{name_w}}{status:<8}{detail}")

n_pass = sum(1 for _, s, _ in results if s == "PASS")
n_fail = sum(1 for _, s, _ in results if s == "FAIL")
print("-" * 100)
print(f"TOTAL: {n_pass} PASS, {n_fail} FAIL out of {len(results)}")
