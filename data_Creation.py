import os
import requests
from ddgs import DDGS
from time import sleep
from tqdm import tqdm  # ✅ Progress bar

# 🔹 Complaint Categories
categories = [
    "pothole on road",
    "open manhole",
    "damaged sidewalk",
    "broken streetlight",
    "construction debris on road",
    "garbage littering",
    "overflowing drain",
    "illegal dumping of waste",
    "water leakage on road",
    "fallen tree on road"
]

base_dir = "civil_complaints_dataset"
os.makedirs(base_dir, exist_ok=True)

def download_images(query, folder, max_results=400):
    os.makedirs(folder, exist_ok=True)

    # ✅ Count already downloaded files
    existing_files = set(os.listdir(folder))
    print(f"\n🔽 Starting download for: {query} (Already {len(existing_files)} images)")

    # ✅ Fetch image links
    with DDGS() as ddgs:
        results = list(ddgs.images(query, max_results=max_results))

    count = len(existing_files)
    total_attempts = len(results)

    for i, r in tqdm(enumerate(results), total=total_attempts, desc=query):
        filename = f"{query.replace(' ', '_')}_{i}.jpg"
        filepath = os.path.join(folder, filename)

        # ✅ Skip if file already exists
        if filename in existing_files:
            continue

        # ✅ Retry mechanism (3 attempts)
        success = False
        for attempt in range(3):
            try:
                response = requests.get(r["image"], timeout=10)
                if "image" not in response.headers.get("Content-Type", ""):
                    raise Exception("Not an image")

                with open(filepath, "wb") as f:
                    f.write(response.content)

                count += 1
                success = True
                break  # ✅ Exit retry loop if successful
            except:
                sleep(0.5)  # Wait before retry

        if not success:
            print(f"⚠️ Failed: {r['image']}")

    print(f"🎯 Completed {count}/{total_attempts} images for {query}")

# 🔹 Loop through all categories
print("🚀 Script Started...")

for category in categories:
    folder = os.path.join(base_dir, category.replace(" ", "_"))
    download_images(category, folder, max_results=400)

print("\n🎉 All Downloads Completed Successfully!")
