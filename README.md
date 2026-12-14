# Quick-Commerce Margin Leakage, Churn & AI Pricing Optimizer

An end-to-end business analytics and unit-economics project diagnosing margin leakage, dark-store spoilage, customer churn, and promotional ROI across a 9-table quick-commerce dataset (Blinkit).

## Business Problem
Quick-commerce platforms often scale top-line revenue while losing money at the SKU level due to heavy discounting on price-inelastic staples, perishable dark-store spoilage, and misclassified customer support complaints.

## End-to-End Architecture
1. **Relational Data Warehouse (`SQL/`):** Normalized 9 raw CSV tables into a SQLite warehouse (`blinkit_analytics.db`) and wrote 5 analytical queries auditing SKU contribution margins, delivery SLA buffers, and margin-adjusted marketing POAS.
2. **Predictive & Pricing Analytics (`Scripts/`):** Estimated SKU-level price sensitivity, segmented 2,172 customers via K-Means RFM clustering, and scored churn probability using Random Forest without data leakage.
3. **GenAI Feedback Intelligence (`Scripts/`):** Batch-classified 5,000 customer reviews via the Google Gemini API into actionable root causes, owner departments, and estimated refund exposure, plus generated executive action briefs per category.
4. **Interactive Decision Dashboard (`PowerBi/`):** Modeled a 4-relationship Star Schema with DAX What-If parameters (`Discount Trim %` and `Spoilage Reduction %`) to simulate real-time profit recovery.

## Key Financial & Operational Findings
* **Baseline P&L:** ₹49.72L realized revenue | ₹9.75L net contribution profit (19.6% net margin) | ₹3.87L damaged/spoiled inventory loss.
* **Margin Trap:** High-volume categories (*Dairy & Breakfast*, *Pharmacy*, *Grocery & Staples*) generate the largest revenue share but suffer the steepest profit erosion from spoilage and deep discounting.
* **Support Ticket Mislabeling:** 76.1% of negative customer reviews were misclassified in raw ticket logs, hiding ₹10.53L in preventable refund exposure across wrong SKU dispatches, transit damage, and cold-chain issues.
* **Profit Recovery Simulation:** Trimming discounts by **3%** (respecting SKU price sensitivity and MRP caps) while cutting dark-store spoilage by **25%** lifts net profit by **+₹2.35L (+24.1%)** to ₹12.10L (scaling up to ₹13.80L under a 6% discount trim and 35% spoilage reduction).

## Repository Structure
* `Data/processed/` — SQL audit tables, Python ML outputs, Gemini AI root-cause tables, and SQLite database
* `SQL/` — Relational schema and 5 margin-leakage SQL queries
* `Scripts/` — End-to-end Python pipelines for SQL ETL, ML churn/elasticity, and Gemini LLM classification
* `PowerBi/` — Interactive 3-page `.pbix` dashboard (`Executive P&L`, `Pricing Simulator`, `AI Churn & Briefs`)
* `Asset/` — Dashboard screenshots and exported 3-page PDF report
