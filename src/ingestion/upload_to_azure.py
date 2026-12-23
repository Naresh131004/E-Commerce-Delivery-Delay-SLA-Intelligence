import os
from pathlib import Path
from dotenv import load_dotenv
from azure.storage.blob import BlobServiceClient

load_dotenv()
conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
container_name = os.getenv("AZURE_CONTAINER_NAME", "olist-bronze")

if not conn_str or "paste_your" in conn_str:
    raise ValueError("Please paste your real Azure connection string into .env first!")

blob_service = BlobServiceClient.from_connection_string(
    conn_str,
    connection_timeout=60,
    read_timeout=300,
)
container_client = blob_service.get_container_client(container_name)

raw_dir = Path("data/raw")
csv_files = sorted(raw_dir.glob("*.csv"))
print(f"Found {len(csv_files)} CSV files in {raw_dir}. Syncing to Azure '{container_name}'...\n")

for csv_file in csv_files:
    blob_name = f"raw/{csv_file.name}"
    blob_client = container_client.get_blob_client(blob_name)
    size_mb = csv_file.stat().st_size / (1024 * 1024)

    # Skip if already uploaded with the exact same size
    if blob_client.exists():
        remote_size = blob_client.get_blob_properties().size
        if remote_size == csv_file.stat().st_size:
            print(f"Skipped (already uploaded): {blob_name} ({size_mb:.2f} MB)")
            continue

    print(f"Uploading: {blob_name} ({size_mb:.2f} MB)...", flush=True)
    with open(csv_file, "rb") as data:
        blob_client.upload_blob(
            data,
            overwrite=True,
            timeout=300,
            max_concurrency=2,
        )
    print(f"  -> Done: {blob_name}")

print("\nAll Olist Bronze files are now synced to Azure Blob Storage.")
