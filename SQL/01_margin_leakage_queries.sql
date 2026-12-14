-- ============================================================================
-- PROJECT: Blinkit Quick-Commerce Margin Leakage & AI Pricing Optimizer
-- SPRINT 1: Relational SQL Architecture & Unit Economics Queries
-- ============================================================================

-- QUERY 1: Category-Level Margin Leakage Waterfall (CTEs + LEFT JOIN)
WITH sku_sales AS (
    SELECT 
        product_id,
        SUM(quantity) AS units_sold,
        SUM(quantity * unit_price) AS realized_revenue
    FROM blinkit_order_items
    GROUP BY product_id
),
sku_wastage AS (
    SELECT 
        product_id,
        SUM(stock_received) AS total_stock_received,
        SUM(damaged_stock) AS total_damaged_units
    FROM blinkit_inventoryNew
    GROUP BY product_id
)
SELECT 
    p.category,
    COUNT(DISTINCT p.product_id) AS total_skus,
    SUM(s.units_sold) AS units_sold,
    ROUND(SUM(s.units_sold * p.mrp), 2) AS gross_mrp_gmv,
    ROUND(SUM(s.units_sold * (p.mrp - p.price)), 2) AS discount_leakage,
    ROUND(SUM(s.realized_revenue), 2) AS realized_revenue,
    ROUND(SUM(s.realized_revenue * (p.margin_percentage / 100.0)), 2) AS gross_margin_rs,
    SUM(w.total_damaged_units) AS damaged_units,
    ROUND(SUM(w.total_damaged_units * (p.price * (1.0 - p.margin_percentage / 100.0))), 2) AS damaged_stock_cost,
    ROUND(
        SUM(s.realized_revenue * (p.margin_percentage / 100.0)) 
        - SUM(w.total_damaged_units * (p.price * (1.0 - p.margin_percentage / 100.0))), 2
    ) AS net_contribution_after_wastage,
    ROUND(
        (SUM(s.realized_revenue * (p.margin_percentage / 100.0)) 
        - SUM(w.total_damaged_units * (p.price * (1.0 - p.margin_percentage / 100.0)))) * 100.0 
        / SUM(s.realized_revenue), 2
    ) AS net_margin_pct
FROM blinkit_products p
LEFT JOIN sku_sales s ON p.product_id = s.product_id
LEFT JOIN sku_wastage w ON p.product_id = w.product_id
GROUP BY p.category
ORDER BY net_contribution_after_wastage DESC;


-- QUERY 2: Isolating Margin-Negative "Bleeder" SKUs (Window Function: RANK() OVER)
WITH sku_economics AS (
    SELECT 
        p.product_id,
        p.product_name,
        p.category,
        p.price,
        p.margin_percentage,
        COALESCE(s.units_sold, 0) AS units_sold,
        ROUND(COALESCE(s.realized_revenue, 0), 2) AS realized_revenue,
        ROUND(COALESCE(s.realized_revenue, 0) * (p.margin_percentage / 100.0), 2) AS gross_margin_rs,
        COALESCE(w.damaged_units, 0) AS damaged_units,
        ROUND(COALESCE(w.damaged_units, 0) * (p.price * (1.0 - p.margin_percentage / 100.0)), 2) AS damaged_cost_rs
    FROM blinkit_products p
    LEFT JOIN (
        SELECT product_id, SUM(quantity) AS units_sold, SUM(quantity * unit_price) AS realized_revenue
        FROM blinkit_order_items GROUP BY product_id
    ) s ON p.product_id = s.product_id
    LEFT JOIN (
        SELECT product_id, SUM(damaged_stock) AS damaged_units
        FROM blinkit_inventoryNew GROUP BY product_id
    ) w ON p.product_id = w.product_id
)
SELECT 
    product_id,
    product_name,
    category,
    units_sold,
    damaged_units,
    realized_revenue,
    gross_margin_rs,
    damaged_cost_rs,
    ROUND(gross_margin_rs - damaged_cost_rs, 2) AS net_profit_rs,
    RANK() OVER (PARTITION BY category ORDER BY (gross_margin_rs - damaged_cost_rs) ASC) AS category_bleeder_rank
FROM sku_economics
WHERE (gross_margin_rs - damaged_cost_rs) < 0
ORDER BY net_profit_rs ASC;


-- QUERY 3: Customer Repeat-Order Latency & Churn Audit (Window Function: LAG() OVER)
WITH ordered_txns AS (
    SELECT 
        o.customer_id,
        c.customer_segment,
        o.order_id,
        o.order_date,
        oi.quantity * oi.unit_price AS item_revenue,
        LAG(o.order_date) OVER (PARTITION BY o.customer_id ORDER BY o.order_date) AS prev_order_date,
        JULIANDAY(o.order_date) - JULIANDAY(LAG(o.order_date) OVER (PARTITION BY o.customer_id ORDER BY o.order_date)) AS days_since_prev_order
    FROM blinkit_orders o
    JOIN blinkit_customers c ON o.customer_id = c.customer_id
    JOIN blinkit_order_items oi ON o.order_id = oi.order_id
),
customer_summary AS (
    SELECT 
        customer_id,
        customer_segment,
        COUNT(order_id) AS observed_orders,
        ROUND(SUM(item_revenue), 2) AS total_item_spend,
        ROUND(AVG(days_since_prev_order), 1) AS avg_inter_order_days,
        ROUND(JULIANDAY('2024-11-05') - JULIANDAY(MAX(order_date)), 0) AS recency_days
    FROM ordered_txns
    GROUP BY customer_id, customer_segment
)
SELECT 
    customer_segment,
    COUNT(customer_id) AS active_customers,
    ROUND(AVG(observed_orders), 2) AS avg_orders,
    ROUND(AVG(total_item_spend), 2) AS avg_spend_rs,
    ROUND(AVG(avg_inter_order_days), 1) AS avg_days_between_orders,
    ROUND(AVG(recency_days), 1) AS avg_recency_days,
    SUM(CASE WHEN recency_days > 90 THEN 1 ELSE 0 END) AS churned_90d_count,
    ROUND(SUM(CASE WHEN recency_days > 90 THEN 1 ELSE 0 END) * 100.0 / COUNT(customer_id), 2) AS churn_rate_pct
FROM customer_summary
GROUP BY customer_segment
ORDER BY avg_spend_rs DESC;


-- QUERY 4: Delivery SLA Audit & Hidden 5-Minute Grace Buffer Analysis
SELECT 
    d.delivery_status,
    COALESCE(d.reasons_if_delayed, 'No Delay Logged') AS delay_reason,
    CASE 
        WHEN d.delivery_time_minutes <= 0 THEN '1. Early / Exact On-Time (<= 0m)'
        WHEN d.delivery_time_minutes BETWEEN 1 AND 5 THEN '2. Hidden Grace Buffer (1-5m Late)'
        WHEN d.delivery_time_minutes BETWEEN 6 AND 15 THEN '3. Moderate SLA Breach (6-15m Late)'
        ELSE '4. Severe SLA Breach (> 15m Late)'
    END AS true_sla_bucket,
    COUNT(d.order_id) AS total_orders,
    ROUND(AVG(d.delivery_time_minutes), 2) AS avg_variance_mins,
    ROUND(AVG(d.distance_km), 2) AS avg_distance_km,
    ROUND(AVG(f.rating), 2) AS avg_customer_rating,
    SUM(CASE WHEN f.sentiment = 'Negative' THEN 1 ELSE 0 END) AS negative_feedback_count,
    ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue_at_stake_rs
FROM blinkit_delivery_performance d
JOIN blinkit_customer_feedback f ON d.order_id = f.order_id
JOIN blinkit_order_items oi ON d.order_id = oi.order_id
GROUP BY d.delivery_status, delay_reason, true_sla_bucket
ORDER BY true_sla_bucket;


-- QUERY 5: Marketing Attribution - Reported ROAS vs True ROAS vs Margin-Adjusted POAS
WITH platform_margin AS (
    SELECT SUM(oi.quantity * oi.unit_price * (p.margin_percentage / 100.0)) 
           / SUM(oi.quantity * oi.unit_price) AS blended_margin_rate
    FROM blinkit_order_items oi
    JOIN blinkit_products p ON oi.product_id = p.product_id
)
SELECT 
    m.channel,
    COUNT(m.campaign_id) AS total_campaigns,
    ROUND(SUM(m.clicks) * 100.0 / SUM(m.impressions), 2) AS ctr_pct,
    ROUND(SUM(m.conversions) * 100.0 / SUM(m.clicks), 2) AS cvr_pct,
    ROUND(SUM(m.spend), 2) AS total_ad_spend_rs,
    ROUND(SUM(m.revenue_generated), 2) AS ad_revenue_rs,
    ROUND(AVG(m.roas), 2) AS reported_avg_roas,
    ROUND(SUM(m.revenue_generated) / SUM(m.spend), 2) AS true_realized_roas,
    ROUND((SUM(m.revenue_generated) * pm.blended_margin_rate) / SUM(m.spend), 2) AS margin_adjusted_poas
FROM blinkit_marketing_performance m
CROSS JOIN platform_margin pm
GROUP BY m.channel
ORDER BY true_realized_roas DESC;
