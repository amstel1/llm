-- select left(product_url,21), scraped_datetime, count(1) from washing_machine.product_item_list_to_fill group by 1,2 order by 1,2;

/*
create table washing_machine.main_details as
select
	*
from washing_machine.item_details_washing_machine
where scraped_datetime >= '2025-01-01' and product_url ilike ('https://shop.by/stir%');

create table washing_machine.main_items as
select
	*
from washing_machine.product_item_list
where scraped_datetime >= '2025-01-01' and product_url ilike ('https://shop.by/stir%');

UPDATE washing_machine.main_items
SET product_url = REPLACE(product_url, '#desc', '');

create table washing_machine.aux_items as
select
	*
from washing_machine.product_item_list_to_fill
where scraped_datetime >= '2025-01-01';

*/