import os
import json
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Optional live Gemini SDK import
try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# 1. Resolve paths automatically
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
DB_PATH = os.path.join(PROCESSED_DIR, "blinkit_analytics.db")

print(f"[INFO] Connecting to SQLite database: {DB_PATH}")
conn = sqlite3.connect(DB_PATH)

feedback = pd.read_sql("SELECT * FROM blinkit_customer_feedback", conn)
order_items = pd.read_sql("SELECT * FROM blinkit_order_items", conn)
products = pd.read_sql("SELECT * FROM blinkit_products", conn)
sku_ml = pd.read_sql("SELECT * FROM ml_sku_pricing_optimizer", conn)

# Merge feedback with order revenue & product category
fb = (
    feedback
    .merge(order_items, on="order_id", how="inner")
    .merge(products[["product_id", "category", "price", "margin_percentage"]], on="product_id", how="left")
)
fb["item_revenue"] = (fb["quantity"] * fb["unit_price"]).round(2)

# Baseline structured taxonomy (used if no API key is set or if API call fails)
FALLBACK_TAXONOMY = {
    "Product was damaged during delivery.": ("Transit & Handling Damage", "Logistics & Packaging", 0.85, "Reinforce protective crates and cold-chain separator trays for fragile SKUs."),
    "Delivery was late and I was unhappy.": ("Delivery SLA Breach", "Logistics / Fleet Ops", 0.45, "Re-optimize peak-hour rider batching and tighten 5-min grace buffer alerts."),
    "Very disappointed with the quality.": ("Product Quality / Freshness Defect", "Dark-Store QC & Sourcing", 0.80, "Enforce FIFO shelf-life checks and daily dark-store freshness audits."),
    "Not worth the price I paid.": ("Price-Value Perception Gap", "Pricing & Merchandising", 0.30, "Introduce value combo bundles and review MRP-to-pack-size positioning."),
    "Items were missing from my order.": ("Dark-Store Picking Error (Missing Item)", "Dark-Store Fulfillment", 0.95, "Mandate barcode scan verification at packer stations before bag sealing."),
    "The order was incorrect.": ("Wrong SKU Dispatched", "Dark-Store Fulfillment", 0.95, "Add SKU-level QR double-check during dark-store picking and dispatch."),
    "I had a bad experience.": ("General Service Dissatisfaction", "Customer Experience", 0.40, "Trigger automated post-order follow-up coupon for low-rating first-time buyers."),
    "Taste was not as expected.": ("Product Taste / Staleness Defect", "Dark-Store QC & Sourcing", 0.70, "Audit supplier batch freshness and shorten reorder cycles for perishables."),
    "The packaging was poor.": ("Substandard Packaging Integrity", "Logistics & Packaging", 0.65, "Upgrade tamper-evident tear-resistant pouches for heavy grocery & liquid SKUs."),
    "Customer service was not helpful.": ("Support Resolution Failure", "Customer Support", 0.50, "Empower L1 support with instant automated partial-refund playbooks."),
    "The product met my expectations.": ("Satisfactory - No Action", "None", 0.0, "Maintain current fulfillment and sourcing SLA."),
    "Nothing to complain about, but nothing exceptional.": ("Passive Experience", "None", 0.0, "Test loyalty cross-sell nudges to convert passive buyers into repeat orders."),
    "Average experience, could improve.": ("Passive Experience", "None", 0.0, "Track repeat order rate and offer targeted next-order incentive."),
    "It was okay, nothing special.": ("Passive Experience", "None", 0.0, "Monitor basket size and test personalized category recommendations."),
    "Delivery was fine, but the product could be better.": ("Mild Quality Improvement Needed", "Dark-Store QC & Sourcing", 0.10, "Review supplier QC scorecards for flagged batches."),
    "Good selection of products.": ("Assortment Strength", "Merchandising", 0.0, "Highlight top-rated assortment in app discovery banners."),
    "Great prices and fast delivery!": ("Price & Speed Delight", "Growth & Ops", 0.0, "Leverage satisfied buyers for referral program incentives."),
    "Will definitely order again.": ("High Retention Advocacy", "Retention", 0.0, "Enroll customer into VIP / Pass loyalty retention tier."),
    "Highly recommended!": ("High Retention Advocacy", "Retention", 0.0, "Trigger referral bonus prompt post-delivery."),
    "Overall good experience, thank you!": ("Positive Experience", "Retention", 0.0, "Maintain SLA consistency to sustain repeat purchase cadence."),
    "Customer service was very helpful.": ("Support Excellence", "Customer Support", 0.0, "Use ticket transcript as QA benchmark for support training."),
    "Excellent quality, will buy again!": ("Quality Delight", "Dark-Store QC", 0.0, "Prioritize supplier allocation for high-rating SKUs."),
    "Very fresh and well-packaged.": ("Freshness & Packaging Delight", "Dark-Store QC", 0.0, "Replicate dark-store packing SOP across underperforming hubs."),
    "Very happy with the service!": ("Positive Experience", "Retention", 0.0, "Cross-sell high-margin categories on next app open."),
    "Items were in perfect condition.": ("Fulfillment Excellence", "Logistics & Packaging", 0.0, "Maintain packaging spec and rider handling standards."),
}

# Expected raw category map to audit Blinkit's raw ticketing mislabeling
EXPECTED_RAW_CAT = {
    "Product was damaged during delivery.": "Delivery",
    "Delivery was late and I was unhappy.": "Delivery",
    "Very disappointed with the quality.": "Product Quality",
    "Not worth the price I paid.": "Product Quality",
    "Items were missing from my order.": "Delivery",
    "The order was incorrect.": "Delivery",
    "I had a bad experience.": "Customer Service",
    "Taste was not as expected.": "Product Quality",
    "The packaging was poor.": "Product Quality",
    "Customer service was not helpful.": "Customer Service",
}

# Helper to strip ```json ... ``` fences from LLM output
def clean_json_text(raw_text: str) -> str:
    txt = raw_text.strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        txt = "\n".join(lines).strip()
    return txt

# =====================================================================
# AI CALL 1: DEDUPLICATED BATCH ROOT-CAUSE CLASSIFICATION (99.5% SAVINGS)
# =====================================================================
api_key = os.environ.get("GEMINI_API_KEY", "").strip()
MODEL_ID = "gemini-3.8-flash"
ai_mode = "OFFLINE FALLBACK"
client = None

if api_key and HAS_GENAI:
    try:
        client = genai.Client(api_key=api_key)
        unique_texts = sorted(fb["feedback_text"].unique().tolist())

        prompt_1 = f"""
You are a Quick-Commerce Operations & Finance Analytics AI.
Classify each of the {len(unique_texts)} unique customer feedback texts below into a strict JSON object
mapping the exact feedback text to an object with keys:
- "ai_root_cause": concise 2-5 word operational root cause
- "ai_owner_dept": accountable team (e.g., Dark-Store Fulfillment, Logistics & Packaging, Dark-Store QC & Sourcing, Logistics / Fleet Ops, Pricing & Merchandising, Customer Support, Retention, None)
- "refund_risk_weight": float between 0.0 and 0.95 estimating probability of refund/apology credit (0.0 for positive/neutral, 0.30-0.95 for negative complaints)
- "recommended_fix": concise 1-sentence operational SOP fix

Return ONLY valid JSON with no extra commentary.
Feedback texts:
{json.dumps(unique_texts, indent=2)}
"""
        print(f"[INFO] Calling Live Gemini API ({MODEL_ID}) for Batch Review Root-Cause Classification...")
        resp_1 = client.models.generate_content(model=MODEL_ID, contents=prompt_1)
        parsed_1 = json.loads(clean_json_text(resp_1.text))

        # Validate all keys exist
        taxonomy = {}
        for t in unique_texts:
            if t in parsed_1:
                item = parsed_1[t]
                taxonomy[t] = (
                    str(item.get("ai_root_cause", FALLBACK_TAXONOMY[t][0])),
                    str(item.get("ai_owner_dept", FALLBACK_TAXONOMY[t][1])),
                    float(item.get("refund_risk_weight", FALLBACK_TAXONOMY[t][2])),
                    str(item.get("recommended_fix", FALLBACK_TAXONOMY[t][3])),
                )
            else:
                taxonomy[t] = FALLBACK_TAXONOMY[t]
        ai_mode = f"LIVE GEMINI API ({MODEL_ID})"
        print(f"[SUCCESS] Live Gemini API classified {len(unique_texts)} unique templates (saved 4,975 redundant calls!).")
    except Exception as e:
        print(f"[WARN] Live Gemini API call failed ({e}). Falling back to pre-validated taxonomy.")
        taxonomy = FALLBACK_TAXONOMY
else:
    print("[INFO] GEMINI_API_KEY not set. Running in Offline Fallback mode (set $env:GEMINI_API_KEY for live Gemini calls).")
    taxonomy = FALLBACK_TAXONOMY

# Map AI classifications back to all 5,000 orders
fb["ai_root_cause"] = fb["feedback_text"].map(lambda x: taxonomy[x][0])
fb["ai_owner_dept"] = fb["feedback_text"].map(lambda x: taxonomy[x][1])
fb["refund_risk_weight"] = fb["feedback_text"].map(lambda x: taxonomy[x][2])
fb["ai_recommended_fix"] = fb["feedback_text"].map(lambda x: taxonomy[x][3])
fb["est_refund_exposure_rs"] = (fb["item_revenue"] * fb["refund_risk_weight"]).round(2)
fb["raw_ticket_mislabeled"] = np.where(
    fb["sentiment"] == "Negative",
    fb["feedback_category"] != fb["feedback_text"].map(EXPECTED_RAW_CAT),
    False
)

# =====================================================================
# AI CALL 2: AUTOMATED CATEGORY MANAGER EXECUTIVE BRIEFS (11 CATEGORIES)
# =====================================================================
cat_pnl = sku_ml.groupby("category").agg(
    sku_count=("product_id", "count"),
    realized_revenue_rs=("realized_revenue", "sum"),
    net_profit_rs=("net_profit_rs", "sum"),
    damaged_cost_rs=("damaged_cost_rs", "sum"),
    bleeder_skus=("net_profit_rs", lambda x: int((x < 0).sum())),
    projected_profit_uplift_rs=("profit_uplift_rs", "sum"),
).reset_index()
cat_pnl["net_margin_pct"] = (cat_pnl["net_profit_rs"] / cat_pnl["realized_revenue_rs"] * 100).round(2)

neg_fb = fb[fb["sentiment"] == "Negative"]
cat_neg = neg_fb.groupby("category").agg(
    neg_reviews=("feedback_id", "count"),
    est_refund_exposure_rs=("est_refund_exposure_rs", "sum"),
    top_ai_root_cause=("ai_root_cause", lambda x: x.value_counts().index[0]),
    top_owner_dept=("ai_owner_dept", lambda x: x.value_counts().index[0]),
).reset_index()

cat_briefs = cat_pnl.merge(cat_neg, on="category", how="left").round(2)

def fallback_brief(row):
    return (
        f"{row['category']} currently delivers ₹{row['net_profit_rs']:,.0f} net profit ({row['net_margin_pct']}% net margin) "
        f"while losing ₹{row['damaged_cost_rs']:,.0f} to dark-store spoilage and facing ₹{row['est_refund_exposure_rs']:,.0f} "
        f"in weighted refund exposure led by {row['top_ai_root_cause']}. "
        f"Priority: Execute SKU discount trimming (+₹{row['projected_profit_uplift_rs']:,.0f} recovery) and partner with "
        f"{row['top_owner_dept']} to eliminate {row['bleeder_skus']} margin-negative SKUs and defect complaints."
    )

if client is not None and ai_mode.startswith("LIVE"):
    try:
        summary_records = cat_briefs.to_dict(orient="records")
        prompt_2 = f"""
You are a Chief Operating Officer & Head of Pricing at a Quick-Commerce company (Blinkit).
For each of the 11 product categories in the JSON data below, write a sharp, executive 2-sentence Action Brief
citing the exact rupee (₹) figures for Net Profit, Damaged Stock Cost, Estimated Refund Exposure, Top AI Root Cause,
and Projected Profit Uplift.

Return ONLY valid JSON mapping exact "category" name to the 2-sentence executive brief string.
Data:
{json.dumps(summary_records, indent=2)}
"""
        print(f"[INFO] Calling Live Gemini API ({MODEL_ID}) to author 11 Category Manager Executive Briefs...")
        resp_2 = client.models.generate_content(model=MODEL_ID, contents=prompt_2)
        parsed_2 = json.loads(clean_json_text(resp_2.text))
        cat_briefs["ai_executive_brief"] = cat_briefs.apply(
            lambda r: str(parsed_2.get(r["category"], fallback_brief(r))), axis=1
        )
        print("[SUCCESS] Generated 11 live AI Category Manager Executive Briefs!")
    except Exception as e:
        print(f"[WARN] Live Executive Brief generation failed ({e}). Using structured fallback briefs.")
        cat_briefs["ai_executive_brief"] = cat_briefs.apply(fallback_brief, axis=1)
else:
    cat_briefs["ai_executive_brief"] = cat_briefs.apply(fallback_brief, axis=1)

# =====================================================================
# EXPORT POWER-BI-READY CSVs & SAVE BACK TO SQLITE
# =====================================================================
fb_out = os.path.join(PROCESSED_DIR, "ai_feedback_root_causes.csv")
brief_out = os.path.join(PROCESSED_DIR, "ai_category_executive_briefs.csv")

fb.to_csv(fb_out, index=False)
cat_briefs.to_csv(brief_out, index=False)

fb.to_sql("ai_feedback_root_causes", conn, if_exists="replace", index=False)
cat_briefs.to_sql("ai_category_executive_briefs", conn, if_exists="replace", index=False)
conn.close()

# =====================================================================
# GENERATE SPRINT 3 VISUAL CHART
# =====================================================================
rc_plot = (
    fb[fb["sentiment"] == "Negative"]
    .groupby(["ai_root_cause", "ai_owner_dept"])["est_refund_exposure_rs"]
    .sum()
    .reset_index()
    .sort_values("est_refund_exposure_rs", ascending=True)
)

fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=150)
bars = ax.barh(rc_plot["ai_root_cause"], rc_plot["est_refund_exposure_rs"] / 1000, color="#dc2626", alpha=0.85, height=0.62)
ax.set_xlabel("Estimated Refund / Credit Exposure (₹ in Thousands)", fontsize=10.5, fontweight="bold")
ax.set_title(f"Sprint 3 AI Root-Cause Audit ({ai_mode})\nTotal Weighted Refund Exposure: ₹{rc_plot['est_refund_exposure_rs'].sum()/100000:.2f} Lakhs", fontsize=12, fontweight="bold", pad=12)
ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.set_xlim(0, rc_plot["est_refund_exposure_rs"].max() / 1000 * 1.32)

for bar, (_, row) in zip(bars, rc_plot.iterrows()):
    val_k = row["est_refund_exposure_rs"] / 1000
    ax.text(val_k + 2.2, bar.get_y() + bar.get_height() / 2, f"₹{val_k:.1f}K ({row['ai_owner_dept']})", va="center", fontsize=8.5, fontweight="bold", color="#1e293b")

plt.tight_layout()
chart_path = os.path.join(PROCESSED_DIR, "sprint3_ai_refund_exposure.png")
plt.savefig(chart_path)
plt.close()

mislabeled_pct = fb[fb["sentiment"] == "Negative"]["raw_ticket_mislabeled"].mean() * 100
total_exp = fb[fb["sentiment"] == "Negative"]["est_refund_exposure_rs"].sum()

print("\n=== SPRINT 3 SUMMARY ===")
print(f"Execution Mode:                {ai_mode}")
print(f"Negative Reviews Audited:      {len(neg_fb):,}")
print(f"Raw Ticketing Mislabeling:     {mislabeled_pct:.2f}%")
print(f"Total Est. Refund Exposure:    ₹{total_exp:,.2f}")
print("\nSample AI Executive Brief (Dairy & Breakfast):")
print(cat_briefs[cat_briefs["category"] == "Dairy & Breakfast"]["ai_executive_brief"].values[0])
print(f"\n[SUCCESS] Sprint 3 complete! Saved 2 AI CSVs + chart at: {chart_path}")