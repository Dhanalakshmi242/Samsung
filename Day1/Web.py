import requests
import bs4

url = 'https://youtube.com/watch?v=dQw4w9WgXcQ'
headers = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
        'AppleWebKit/537.36 (KHTML, like Gecko) '
        'Chrome/58.0.3029.110 Safari/537.3'
    )
}

res = requests.get(url, headers=headers)
soup = bs4.BeautifulSoup(res.content, 'html.parser')
paragraphs = soup.find_all('p')
text = '\n'.join(p.get_text() for p in paragraphs)
print(text[:1000])

