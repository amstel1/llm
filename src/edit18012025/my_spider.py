# my_spider.py
import scrapy
import extruct

class MySpider(scrapy.Spider):
    name = "my_scraper"

    def __init__(self, urls=None, *args, **kwargs):
        super(MySpider, self).__init__(*args, **kwargs)
        self.start_urls = urls or []

    def start_requests(self):
        for url in self.start_urls:
            product_id = url.split('/')[-1]
            yield scrapy.Request(url, callback=self.parse, meta={'product_id': product_id})

    def parse(self, response):
        product_id = response.meta.get('product_id')
        extracted_data = extruct.extract(response.text, url=response.url, syntaxes=['json-ld']) # returns dict
        if extracted_data:  # Ensure the item is not empty
            extracted_data['url'] = response.url
            extracted_data['product_id'] = product_id
            yield extracted_data