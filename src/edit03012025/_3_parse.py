import asyncio
from typing import Dict, List, Tuple, Any, Literal
from loguru import logger
from undetected_playwright.sync_api import sync_playwright
from playwright_stealth import stealth_sync
from bs4 import BeautifulSoup
import extruct
import pymongo
import pandas as pd
from sqlalchemy import create_engine, text
import sqlalchemy
from datetime import datetime

# Assuming these configurations are needed and defined outside this scope
executable_path = '/home/amstel/.cache/ms-playwright/chromium-1112/chrome-linux/chrome'
IS_HEADLESS = False
BROWSER_SELECT = 'chromium'

MongoOperationType = Literal['write', 'read']
MongoRole = Literal['reader', 'writer']

CONFIG = {
    'host': 'localhost',
    'port': 27017,
}

CREDENTIALS = {
    'reader': {'username': 'reader', 'password': 'reader'},
    'writer': {'username': 'writer', 'password': 'writer'},
}

# PostgreSQL Configuration
PG_USER = 'scraperuser'
PG_PASSWORD = 'scraperpassword'
PG_HOST = 'localhost'
PG_PORT = '6432'
PG_DATABASE = 'scraperdb'
PG_SCHEMA = 'washing_machine'
PG_TABLE = 'new_search_queue'

class CaptchaDetected(Exception):
    """Custom exception raised when a captcha is detected."""
    pass

class MongoConnector:
    def __init__(self, operation: MongoOperationType, db_name: str, collection_name: str):
        logger.info(f"Creating MongoConnector for {operation} operation on {db_name}.{collection_name}")
        self.operation = operation
        self.db_name = db_name
        self.collection_name = collection_name
        self.client = None
        self.db = None
        self.collection = None
        self._authenticate()

    def _authenticate(self):
        logger.info(f"Authenticating MongoConnector for {self.operation} operation.")
        role = 'reader' if self.operation == 'read' else 'writer'
        username = CREDENTIALS.get(role).get('username')
        password = CREDENTIALS.get(role).get('password')
        self.client = pymongo.MongoClient(
            f"mongodb://{username}:{password}@{CONFIG.get('host')}:{CONFIG.get('port')}/"
        )
        self.db = self.client[self.db_name]
        self.collection = self.db[self.collection_name]
        logger.info(f"Successfully authenticated to MongoDB as {role}.")

    def write_one(self, document: Dict):
        logger.info(f"Writing one document to MongoDB collection {self.db_name}.{self.collection_name}")
        try:
            result = self.collection.insert_one(document)
            logger.info(f"Successfully wrote document with ID: {result.inserted_id}")
            return result.inserted_id
        except Exception as e:
            logger.error(f"Error writing to MongoDB: {e}")
            return None

class MongoDataStorage:
    def __init__(self, db_name: str, product_collection: str, reviews_collection: str):
        logger.info(f"Creating MongoDataStorage with db_name: {db_name}, product_collection: {product_collection}, reviews_collection: {reviews_collection}")
        self.db_name = db_name
        self.product_collection = product_collection
        self.reviews_collection = reviews_collection

    def save_product_data(self, product_details: Dict | None, reviews: List[Dict] | None):
        logger.info("Starting save_product_data process.")
        if product_details:
            logger.info("Product details found, attempting to save.")
            product_connector = MongoConnector(operation='write', db_name=self.db_name, collection_name=self.product_collection)
            product_id = product_connector.write_one(product_details)
            if product_id:
                logger.info(f"Product details saved with ID: {product_id}.")
                if reviews:
                    logger.info(f"Found {len(reviews)} reviews, attempting to save.")
                    reviews_connector = MongoConnector(operation='write', db_name=self.db_name, collection_name=self.reviews_collection)
                    for review in reviews:
                        review['product_id'] = product_id  # Link review to product
                        reviews_connector.write_one(review)
                    logger.info(f"{len(reviews)} reviews saved for product ID: {product_id}.")
                else:
                    logger.info(f"No reviews to save for product ID: {product_id}.")
            else:
                logger.warning("Failed to save product details.")
        else:
            logger.warning("No product details to save.")

        if reviews and not product_details:
            logger.warning("Reviews found but no product details. Saving reviews without linking to a product.")
            reviews_connector = MongoConnector(operation='write', db_name=self.db_name, collection_name=self.reviews_collection)
            for review in reviews:
                reviews_connector.write_one(review)
            logger.info(f"{len(reviews)} reviews saved independently.")
        elif reviews and product_details and not product_id:
            logger.warning("Reviews found, but failed to save product details. Saving reviews without linking.")
            reviews_connector = MongoConnector(operation='write', db_name=self.db_name, collection_name=self.reviews_collection)
            for review in reviews:
                reviews_connector.write_one(review)
            logger.info(f"{len(reviews)} reviews saved independently due to product save failure.")
        elif not reviews and product_details and not product_id:
            logger.info("No reviews to save and failed to save product details.")
        elif not reviews and not product_details:
            logger.info("No product details or reviews to save.")
        logger.info("Finished save_product_data process.")

class PostgresConnector:
    def __init__(self):
        logger.info("Creating PostgresConnector.")
        self.engine = self._create_engine()

    def _create_engine(self):
        logger.info("Creating SQLAlchemy engine for PostgreSQL.")
        connection_str = f'postgresql://{PG_USER}:{PG_PASSWORD}@{PG_HOST}:{PG_PORT}/{PG_DATABASE}'
        engine = create_engine(connection_str)
        logger.info("Successfully created SQLAlchemy engine.")
        return engine

    def get_unsearched_products(self) -> pd.DataFrame:
        logger.info("Fetching unsearched products from PostgreSQL.")
        query = text(f"SELECT id, clean_search_query FROM {PG_SCHEMA}.{PG_TABLE} WHERE searched = -1")
        with self.engine.connect() as connection:
            result = connection.execute(query)
            df = pd.DataFrame(result.fetchall(), columns=result.keys())
        logger.info(f"Found {len(df)} unsearched products.")
        return df

    def update_search_status(self, product_id: int, searched: int, scraped: int, yandex_link: str = None, yandex_name: str = None):
        """
        Updates the search status of a specific product in the PostgreSQL database.
        Only the row corresponding to the provided product_id will be updated.
        Other rows in the table will remain unaffected.
        """
        logger.info(f"Updating search status for product_id: {product_id} to searched={searched}, scraped={scraped}")
        query = text(
            f"UPDATE {PG_SCHEMA}.{PG_TABLE} "
            f"SET searched = :searched, scraped = :scraped, product_details_yandex_link = :yandex_link, product_yandex_name = :yandex_name "
            f"WHERE id = :product_id"  # This WHERE clause ensures only the specified product is updated
        )
        with self.engine.connect() as connection:
            connection.execute(
                query,
                {"product_id": product_id, "searched": searched, "scraped": scraped, "yandex_link": yandex_link, "yandex_name": yandex_name}
            )
            connection.commit()
        logger.info(f"Successfully updated search status for product_id: {product_id}.")

class WebScraper:
    def __init__(self, executable_path: str, headless: bool, browser_select: str, db_name: str):
        logger.info(f"Creating WebScraper with browser: {browser_select}, headless: {headless}, db_name: {db_name}")
        self.executable_path = executable_path
        self.is_headless = headless
        self.browser_select = browser_select
        self.data_storage = MongoDataStorage(
            db_name=db_name,
            product_collection='new_product_details',
            reviews_collection='new_product_reviews'
        )
        self.postgres_connector = PostgresConnector()

    def search_google(self, user_query: str) -> Tuple[str | None, str | None, bool]:
        """Performs a Google search and returns the best matching link."""
        logger.info(f"Searching Google for query: {user_query}")
        url = 'https://google.com/search'
        params = {
            'q': f'site:reviews.yandex.ru {user_query} отзывы покупателей',
        }
        query_string = '&'.join([f'{k}={v.replace(" ", "+")}' for k, v in params.items()])
        search_url = f'{url}?{query_string}'

        try:
            with sync_playwright() as p:
                logger.info(f"Launching Playwright browser: {self.browser_select}")
                if self.browser_select == 'chromium':
                    browser = p.chromium.launch(executable_path=self.executable_path, headless=self.is_headless)
                else:  # Assuming Firefox as the other option
                    browser = p.firefox.launch(executable_path=self.executable_path, headless=self.is_headless)

                context = browser.new_context()
                page = context.new_page()
                stealth_sync(page)
                logger.info(f"Navigating to Google search URL: {search_url}")
                response = page.goto(search_url, wait_until='load')

                is_captcha = any('captcha' in frame.url for frame in page.frames)
                if is_captcha:
                    logger.warning("Captcha detected during Google search.")
                    return None, None, True

                content = page.content()
                soup = BeautifulSoup(content, "html.parser")
                best_link, best_text = self._google_find_link(soup, user_query)

                context.close()
                browser.close()
                logger.info("Google search completed.")
                return best_link, best_text, False

        except Exception as e:
            logger.error(f"Error during Google search: {e}")
            return None, None, True

    def _google_find_link(self, soup: BeautifulSoup, user_query: str) -> Tuple[str | None, str | None]:
        """Finds the best matching link from Google search results."""
        logger.info("Finding the best matching link from Google search results.")
        articles = soup.find_all(class_='MjjYud')
        best_link = None
        best_text = None
        best_score = -1

        for article in articles:
            try:
                a_tag = article.find('a')
                if not a_tag or not a_tag.has_attr('href'):
                    continue
                article_href = a_tag.get('href').replace('search?q=', '').replace('url?q=', '').strip('/')
                article_text = article.find('h3').text

                if ('reviews.yandex.' in article_href) and \
                   ('/product' in article_href) and \
                   ('--' in article_href) and \
                   ('text?search' not in article_href) and \
                   ('search?text' not in article_href):
                    from rapidfuzz import fuzz, utils
                    score = fuzz.token_set_ratio(
                        user_query,
                        article_text.replace('отзывы покупателей', '').replace('—', '').strip().lower(),
                        processor=utils.default_process
                    )
                    if score > best_score:
                        best_score = score
                        best_link = article_href
                        best_text = article_text
            except Exception:
                pass  # Ignore errors during link parsing

        logger.info(f"Best link found: {best_link}, with text: {best_text}")
        return best_link, best_text

    def scrape_page_playwright(self, url_path: str) -> Tuple[Dict | None, List[Dict] | None, bool]:
        """Scrapes a web page using Playwright and extracts product details and reviews."""
        logger.info(f"Scraping page with Playwright: {url_path}")
        try:
            with sync_playwright() as p:
                logger.info(f"Launching Playwright browser: {self.browser_select}")
                if self.browser_select == 'chromium':
                    browser = p.chromium.launch(executable_path=self.executable_path, headless=self.is_headless)
                else:
                    browser = p.firefox.launch(executable_path=self.executable_path, headless=self.is_headless)

                context = browser.new_context()
                page = context.new_page()
                stealth_sync(page)
                logger.info(f"Navigating to URL: {url_path}")
                response = page.goto(url_path, wait_until='load')

                if response.status != 200:
                    logger.warning(f"Failed to load {url_path}, status code: {response.status}")
                    return None, None, True

                content = page.content()
                soup = BeautifulSoup(content, "html.parser")
                mdata = extruct.extract(soup.prettify(), syntaxes=['microdata']).get('microdata')

                product_details = self._parse_product(mdata)
                reviews = self._parse_reviews(mdata)

                context.close()
                browser.close()
                logger.info(f"Successfully scraped page: {url_path}")
                return product_details, reviews, False

        except Exception as e:
            logger.error(f"Error during scraping of {url_path}: {e}")
            return None, None, True

    def _parse_product(self, mdata: List[Dict]) -> Dict | None:
        """Parses product details from microdata."""
        logger.info("Parsing product details from microdata (1)")
        logger.info(f"Parsing product details from microdata (2), {mdata}")
        for el in mdata:
            logger.info(f"Parsing product details from microdata (3), {el}")
            if el.get('type') == 'https://schema.org/Product':
                properties = el.get('properties', {})
                aggregate_rating = properties.get('aggregateRating', {}).get('properties', {})
                product_data = {
                    'product_category': properties.get('category'),
                    'product_brand': properties.get('brand'),
                    'product_name': properties.get('name'),
                    'product_url': properties.get('url'),
                    'product_image_url': properties.get('image'),
                    'product_rating_value': aggregate_rating.get('ratingValue'),
                    'product_best_rating': aggregate_rating.get('bestRating'),
                    'product_worst_rating': aggregate_rating.get('worstRating'),
                    'product_rating_count': aggregate_rating.get('ratingCount'),
                    'product_review_count': aggregate_rating.get('reviewCount'),
                }
                logger.critical(f"Successfully parsed product details: {product_data.get('product_name')}")
                return product_data
        logger.info("No product details found in microdata.")
        return None

    def _parse_reviews(self, mdata: List[Dict]) -> List[Dict] | None:
        """Parses reviews from microdata."""
        logger.info("Parsing reviews from microdata (1).")
        logger.info(f"Parsing reviews from microdata (2), {mdata}")
        for el in mdata:
            if el.get('type') == 'https://schema.org/Product':
                reviews_data = []
                properties = el.get('properties', {})
                reviews = properties.get('review')
                if isinstance(reviews, list):
                    for review in reviews:
                        logger.info(f"Parsing reviews from microdata (3), {review}")
                        if isinstance(review, dict) and 'properties' in review:
                            review_properties = review['properties']
                            review_rating = review_properties.get('reviewRating', {}).get('properties', {})
                            review_item = {
                                'review_date_published': review_properties.get('datePublished'),
                                'review_description': review_properties.get('description'),
                                'review_rating_value': review_rating.get('ratingValue'),
                                'review_best_rating': review_rating.get('bestRating'),
                            }
                            reviews_data.append(review_item)
                    logger.info(f"Successfully parsed {len(reviews_data)} reviews.")
                    return reviews_data
        logger.info("No reviews found in microdata.")
        return None

    def run_scraping(self, search_query: str, product_id: int):
        """Orchestrates the web scraping process."""
        logger.info(f"Starting scraping process for query: {search_query}, product_id: {product_id}")
        yandex_link, yandex_name, is_captcha = self.search_google(search_query)

        if is_captcha:
            logger.warning(f"Stopping due to captcha on Google for product_id: {product_id}.")
            self.postgres_connector.update_search_status(product_id, searched=-1, scraped=-1)  # Mark as failed due to captcha
            raise CaptchaDetected(f"Captcha detected for product_id: {product_id}. Halting execution.")

        if yandex_link:
            logger.info(f"Found Yandex link: {yandex_link} for product_id: {product_id}")
            product_details, reviews, scrape_error = self.scrape_page_playwright(yandex_link)

            if scrape_error:
                logger.error(f"Failed to scrape data from {yandex_link} for product_id: {product_id}")
                self.postgres_connector.update_search_status(product_id, searched=1, scraped=-1) # Mark as searched but failed scraping
                return

            self.data_storage.save_product_data(product_details, reviews)
            self.postgres_connector.update_search_status(product_id, searched=1, scraped=1, yandex_link=yandex_link, yandex_name=yandex_name) # Mark as success
            logger.info(f"Scraping and saving completed for product_id: {product_id}.")
        else:
            logger.warning(f"No relevant Yandex link found for query: {search_query}, product_id: {product_id}")
            self.postgres_connector.update_search_status(product_id, searched=1, scraped=-1) # Mark as searched but no link

def main():
    logger.info("Starting main scraping process.")
    scraper = WebScraper(
        executable_path=executable_path,
        headless=IS_HEADLESS,
        browser_select=BROWSER_SELECT,
        db_name='scraped_data'  # Specify your MongoDB database name
    )
    postgres = PostgresConnector()
    unsearched_products = postgres.get_unsearched_products()

    logger.info(f"Processing {len(unsearched_products)} unsearched products.")
    try:
        for index, row in unsearched_products.iterrows():
            product_id = row['id']
            clean_search_query = row['clean_search_query']
            logger.info(f"Starting scraping for product_id: {product_id} with query: {clean_search_query}")
            scraper.run_scraping(search_query=clean_search_query, product_id=product_id)
            logger.info(f"Finished scraping for product_id: {product_id}")
    except CaptchaDetected as e:
        logger.critical(f"Script execution stopped due to captcha: {e}")
    logger.info("Main scraping process finished.")

if __name__ == '__main__':
    main()