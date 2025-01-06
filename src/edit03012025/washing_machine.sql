    CREATE TABLE washing_machine.washing_machine AS
    SELECT DISTINCT
        md.*,
        pm.product_id,
        COALESCE(mi.product_image_url, ai.product_image_url) AS product_image_url
    FROM
        washing_machine.main_details md
    LEFT JOIN
        washing_machine.product_map pm ON md.name = pm.main_details_product_name
    LEFT JOIN
        washing_machine.main_items mi ON pm.main_items_product_url = mi.product_url
                                       AND pm.main_items_product_url IS NOT NULL
    LEFT JOIN
        washing_machine.aux_items ai ON pm.aux_items_product_url = ai.product_url
                                      AND pm.aux_items_product_url IS NOT NULL;