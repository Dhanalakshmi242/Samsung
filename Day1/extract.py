#Extracting multiple quotes from a text file
# This script reads a text file containing multiple quotes and extracts them for display.

import requests
from bs4 import BeautifulSoup

url='http://quotes.toscrape.com/'

try:
    response = requests.get(url)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, 'html.parser')
    quotes = soup.find_all('div', class_='quote')
    print("---Extracted Quotes---")
    for quote in quotes:
        #Extract the text of the wuote
        text = quote.find('span', class_='text').text
        #Extract the Author of the quote
        author = quote.find('small', class_='author').text
        print(f'"{text}" - {author}')
except requests.exceptions.RequestException as e:
    print(f"Error fetching the URL: {e}")
except Exception as e:
    print(f"An error occurred: {e}")
    
