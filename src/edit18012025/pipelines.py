# pipelines.py
import pickle
import os

class PicklePipeline:
    def __init__(self):
        self.items = []
        self.existing_ids = set()
        self.file_path = 'scraped_data.pkl'
        self._load_existing_data()

    def _load_existing_data(self):
        """Loads existing data from the pickle file, if it exists."""
        if os.path.exists(self.file_path):
            with open(self.file_path, 'rb') as f:
                try:
                    self.items = pickle.load(f)
                    self.existing_ids = {item.get('product_id') for item in self.items if item.get('product_id')}
                except EOFError:
                    # Handle the case where the file is empty or corrupted
                    self.items = []
                    self.existing_ids = set()

    def process_item(self, item, spider):
        """Processes each item and adds it only if it's new."""
        product_id = item.get('product_id')
        if product_id and product_id not in self.existing_ids:
            self.items.append(item)
            self.existing_ids.add(product_id)
            return item
        return None  # Indicate that the item was not processed (already exists)

    def close_spider(self, spider):
        """Saves the updated list of items to the pickle file."""
        with open(self.file_path, 'wb') as f:
            pickle.dump(self.items, f)

class InMemoryPipeline:  # Keep your in-memory pipeline if needed
    def __init__(self):
        self.items = []

    def process_item(self, item, spider):
        self.items.append(item)
        return item