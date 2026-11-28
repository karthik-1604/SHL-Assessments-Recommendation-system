import json
from pathlib import Path

# Paths are relative to your working directory (C:\Users\Karthik\Desktop\SHL)
input_path = Path("data/raw/shl_assessments_377_complete.json")
output_path = Path("data/raw/shl_assessments_377.json")

# Ensure file exists
if not input_path.exists():
    raise FileNotFoundError(f"❌ Could not find input file: {input_path.resolve()}")

# Load JSON
with open(input_path, "r", encoding="utf-8") as f:
    data = json.load(f)

updated_count = 0
for item in data:
    if "url" in item and isinstance(item["url"], str):
        url = item["url"]
        # If /solutions/ missing, insert it after domain
        if "/solutions/" not in url:
            item["url"] = url.replace(
                "https://www.shl.com/", "https://www.shl.com/solutions/", 1
            )
            updated_count += 1

# Save updated file
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"✅ Done! Added '/solutions/' to {updated_count} URLs.")
print(f"💾 Saved updated JSON to: {output_path.resolve()}")
