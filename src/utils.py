import os
import zipfile

def ensure_unzipped(zip_path, extract_to):
    if not os.path.exists(extract_to) or len(os.listdir(extract_to)) == 0:
        print(f"📦 Extracting {zip_path}...")
        os.makedirs(extract_to, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            for member in zip_ref.namelist():
                filename = os.path.basename(member)
                if not filename:
                    continue  # skip directories
                source = zip_ref.open(member)
                target_path = os.path.join(extract_to, filename)
                with open(target_path, "wb") as target:
                    target.write(source.read())
        print(f"✅ Extracted to {extract_to}")
    else:
        print(f"✅ Data already extracted at {extract_to}")
