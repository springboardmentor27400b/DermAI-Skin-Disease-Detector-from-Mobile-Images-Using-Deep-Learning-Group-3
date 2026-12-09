import urllib.request
import json

headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
url = "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/DBW86T"
req = urllib.request.Request(url, headers=headers)
try:
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode())
        files = data["data"]["latestVersion"]["files"]
        print(f"Total files in Harvard Dataverse: {len(files)}")
        for f in files:
            df = f["dataFile"]
            size_gb = df["filesize"] / (1024**3)
            print(f"ID: {df['id']} | Name: {df['filename']} | Size: {size_gb:.2f} GB ({df['filesize']} bytes)")
except Exception as e:
    print(f"Error querying Harvard Dataverse: {e}")

