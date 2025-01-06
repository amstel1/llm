CREATE TABLE washing_machine.sellers AS
SELECT row_number() over() as id, subquery.* FROM (

    SELECT

        pm.product_id,
        pm.main_details_product_name AS main_product_name,
        pm.aux_items_product_name AS aux_product_name,
        pm.aux_items_product_url AS aux_product_url,
        ai.product_price AS price,
        CASE
            WHEN SUBSTRING(ai.product_url FROM 1 FOR 24) ILIKE '%21vek%' THEN '21vek.by'
            WHEN SUBSTRING(ai.product_url FROM 1 FOR 24) ILIKE '%onliner%' THEN 'onliner.by'
            WHEN SUBSTRING(ai.product_url FROM 1 FOR 24) ILIKE '%shop.by%' THEN 'shop.by'
            ELSE NULL  -- Consider adding a default value or handling other cases
        END AS seller_name
    FROM
        washing_machine.product_map pm
    JOIN
        washing_machine.aux_items ai ON pm.aux_items_product_name = ai.product_name
                                     AND pm.aux_items_product_url = ai.product_url

    UNION


    SELECT
        pm.product_id,
        pm.main_details_product_name AS main_product_name,
        wm.name AS aux_product_name,
        wm.product_url AS aux_product_url,
        wm.min_price AS price,
        CASE
            WHEN SUBSTRING(wm.product_url FROM 1 FOR 24) ILIKE '%21vek%' THEN '21vek.by'
            WHEN SUBSTRING(wm.product_url FROM 1 FOR 24) ILIKE '%onliner%' THEN 'onliner.by'
            WHEN SUBSTRING(wm.product_url FROM 1 FOR 24) ILIKE '%shop.by%' THEN 'shop.by'
            ELSE NULL  -- Consider adding a default value or handling other cases
        END AS seller_name
    FROM
        washing_machine.product_map pm
    JOIN
        washing_machine.main_details wm ON pm.main_details_product_name = wm.name
                                        AND pm.main_details_product_url = wm.product_url
) AS subquery;