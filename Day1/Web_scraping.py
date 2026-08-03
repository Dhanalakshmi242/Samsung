# //Web Scraping using Python
# Web scraping involves fetching web page content and extracting specific data from it.
#  Two common libraries for this Python are requests for making HTTP requests to get the page content, 
#  and BeautifulSoup (from bs4) for parsing the HTML/XML and navigating the document tree to find the desired data.

import requests
from bs4 import BeautifulSoup
url = 'https://en.wikipedia.org/wiki/Artificial_intelligence'

try:
    response = requests.get(url)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, 'html.parser')

    page_title = soup.title.string
    print(f"Page Title: {page_title}")
except requests.exceptions.RequestException as e:
    print(f"Error fething the URL: {e}")

except Exception as e:
    print(f"An error occured: {e}")

