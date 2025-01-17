# launcher.py
import scrapy
from scrapy.crawler import CrawlerProcess
from scrapy.settings import Settings
from my_spider import MySpider
import pandas as pd
import pickle

if __name__ == '__main__':
    df = pd.read_excel('yandex-product-id.xlsx')
    ids = df['id'].drop_duplicates().values.tolist()[::-1]
    target_urls = [
        f"https://reviews.yandex.ru/product/{id}" for id in ids
    ]

    settings = Settings()
    settings.set('LOG_LEVEL', 'WARNING')
    settings.set('ITEM_PIPELINES', {
        'pipelines.PicklePipeline': 300,
    })

    process = CrawlerProcess(settings)
    process.crawl(MySpider, urls=target_urls)
    process.start()

    # Load and print the pickled data after the spider finishes (optional)
    with open('scraped_data.pkl', 'rb') as f:
        loaded_data = pickle.load(f)
    print(f"Number of scraped items in pickle file: {len(loaded_data)}")