from PyPDF2 import PdfReader
import requests
from bs4 import BeautifulSoup
import io

def ingest_text(content: str) -> dict:
    return {"content": content, "source": "manual"}

def ingest_pdf(file_bytes: bytes) -> dict:
    reader = PdfReader(io.BytesIO(file_bytes))
    text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
    return {"content": text, "source": "pdf"}

def scrape_url(url: str) -> dict:
    response = requests.get(url)
    soup = BeautifulSoup(response.text, 'html.parser')
    text = soup.get_text(separator=' ', strip=True)
    return {"content": text, "source": "url", "url": url}