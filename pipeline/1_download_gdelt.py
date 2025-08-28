import os
import requests
from zipfile import ZipFile

def download_and_extract(date_str="20230401", out_dir="data/raw"):
    url = f"http://data.gdeltproject.org/events/{date_str}.export.CSV.zip"
    os.makedirs(out_dir, exist_ok=True)
    zip_path = os.path.join(out_dir, f"{date_str}.zip")

    print(f"Downloading {url}...")
    with requests.get(url, stream=True) as r:
        with open(zip_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)

    with ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(out_dir)

if __name__ == "__main__":
    download_and_extract("20230401")
