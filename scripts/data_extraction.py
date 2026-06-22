import sys
sys.path.append("..")

from src.data_extraction import Cars_Scraper

scraper = Cars_Scraper()

scraper.scrape_all()

scraper.merge_csv_files()