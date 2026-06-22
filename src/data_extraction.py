import requests
import pandas as pd
import time
import sys

sys.path.append("..")

from src.logger import Logger
from bs4 import BeautifulSoup
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


class Cars_Scraper:

    def __init__(self, log_name="cars_scraper"):
        self.BASE_URL = "https://avtoelon.uz/uz/avto"
        self.headers = {
            "User-Agent": "Mozilla/5.0"
        }
        self.brands = ["chevrolet", "daewoo", "kia", "byd", "hyundai", "chery", "mercedes-benz"]
        self.logger = Logger(log_name)

        self.logger.info("Initializing Cars_Scraper")
        self.output_dir_path = ROOT_DIR / "data"
        self.output_dir_path.mkdir(parents=True, exist_ok=True)
        self.brand_dir_path = self.output_dir_path / "brands"
        self.brand_dir_path.mkdir(parents=True, exist_ok=True)
        self.merged_dir_path = self.output_dir_path / "merged"
        self.merged_dir_path.mkdir(parents=True, exist_ok=True)
        self.logger.info(f"Output directory ready: {self.output_dir_path}")
        self.logger.info(f"Brand CSV directory ready: {self.brand_dir_path}")
        self.logger.info(f"Merged CSV directory ready: {self.merged_dir_path}")

    def cars(self, brand, page=1):
        url = f"{self.BASE_URL}/{brand}/?page={page}"
        self.logger.info(f"Fetching cars list for brand={brand}, page={page}: {url}")

        try:
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            self.logger.error(f"Request error for {brand} page {page}: {exc}")
            return []

        soup = BeautifulSoup(response.content, "html.parser")
        result_block = soup.find("div", class_="result-block")
        if not result_block:
            self.logger.warning(f"No result block found for {brand} page {page}")
            return []

        cars = result_block.find_all("div", class_="list-item")
        self.logger.info(f"Found {len(cars)} listings for {brand} page {page}")

        cars_data = []

        for car in cars:
            title_tag = car.select_one("a.js__advert-link")
            if not title_tag:
                self.logger.warning("Skipping car entry with missing title link")
                continue

            title = title_tag.get_text(strip=True)
            parts = title.split(",")
            name_part = parts[0].strip()
            words = name_part.split()
            if len(words) < 2:
                self.logger.warning(f"Skipping malformed title: {title}")
                continue

            brand_name = words[0]
            model_name = " ".join(words[1:])
            trim = parts[1].strip() if len(parts) > 1 else None

            price_tag = car.find("span", class_="price")
            if not price_tag:
                self.logger.warning(f"Skipping {title} because price was not found")
                continue
            price = "".join(filter(str.isdigit, price_tag.get_text(strip=True)))

            year_tag = car.find("span", class_="year")
            if not year_tag:
                self.logger.warning(f"Skipping {title} because year was not found")
                continue
            year = "".join(filter(str.isdigit, year_tag.get_text(strip=True)))

            desc_tag = car.find("div", class_="desc")
            if not desc_tag:
                self.logger.warning(f"Skipping {title} because description block was not found")
                continue

            desc_year_tag = desc_tag.find("span", class_="year")
            if desc_year_tag:
                desc_year_tag.extract()
            description = desc_tag.get_text(" ", strip=True)

            place_tag = car.find("a", class_="a-info-text__region")
            if not place_tag:
                self.logger.warning(f"Skipping {title} because place was not found")
                continue
            place = place_tag.get_text(strip=True)

            cars_data.append({
                "brand": brand_name,
                "model": model_name,
                "trim": trim,
                "price": price,
                "year": year,
                "description": description,
                "place": place,
            })

        self.logger.info(f"Parsed {len(cars_data)} car records for {brand} page {page}")
        return cars_data

    def scrape_all(self):
        self.logger.info("Starting scrape for all brands")
        for brand in self.brands:
            self.logger.info(f"Scraping brand: {brand}")
            all_data = []

            for i in range(1, 16):
                cars_data = self.cars(brand, page=i)
                self.logger.info(f"Scraped {len(cars_data)} car records for {brand} page {i}")
                if not cars_data:
                    self.logger.warning(f"No data returned for {brand} on page {i}")
                all_data.extend(cars_data)
                time.sleep(1)

            csv_path = self.brand_dir_path / f"{brand}.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            if all_data:
                df = pd.DataFrame(all_data)
                df.to_csv(csv_path, index=False)
                self.logger.info(f"Saved {len(all_data)} records to {csv_path}")
            else:
                self.logger.warning(f"No records collected for brand {brand}; skipping CSV save")

    def merge_csv_files(self):
        self.logger.info("Starting merge of brand CSV files")
        dfs = []

        for brand in self.brands:
            file_path = self.brand_dir_path / f"{brand}.csv"
            if file_path.exists():
                self.logger.info(f"Loading {file_path}")
                dfs.append(pd.read_csv(file_path))
            else:
                self.logger.warning(f"CSV file not found: {file_path}")

        if not dfs:
            self.logger.error("No CSV files found to merge")
            return pd.DataFrame()

        merged_df = pd.concat(dfs, ignore_index=True)
        output_file = self.merged_dir_path / "all_brands.csv"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        merged_df.to_csv(output_file, index=False)

        self.logger.info(f"Merged {len(dfs)} files into {output_file} with {len(merged_df)} rows")
        return merged_df