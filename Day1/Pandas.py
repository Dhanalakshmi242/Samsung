import pandas as pd
import requests
from bs4 import BeautifulSoup

url = 'http://quotes.toscrape.com/'

try:
    response = requests.get(url)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, 'html.parser')
    quotes = soup.find_all('div', class_='quote')
    quote_data = []
    for quote in quotes:
        text = quote.find('span', class_='text').text
        author = quote.find('small', class_='author').text
        quote_data.append({'text': text, 'author': author})
    df = pd.DataFrame(quote_data)
    print(df)
except requests.exceptions.RequestException as e:
    print(f"Error fetching the URL: {e}")
except Exception as e:
    print(f"An error occurred: {e}")