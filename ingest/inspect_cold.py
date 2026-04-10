# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "datasets",
# ]
# ///

from datasets import load_dataset

print("Loading COLD dataset in streaming mode...")
ds = load_dataset("harvard-lil/cold-cases", split="train", streaming=True)

print("\nFetching one sample row...\n")
sample = next(iter(ds))

print("=== Top-level keys ===")
for key in sample.keys():
    val = sample[key]
    type_name = type(val).__name__
    preview = str(val)[:150].replace("\n", " ")
    print(f"  {key} ({type_name}): {preview}")

print("\n=== Likely fields of interest ===")
court_keys = [k for k in sample.keys() if "court" in k.lower()]
date_keys = [k for k in sample.keys() if "date" in k.lower() or "filed" in k.lower()]
print(f"Court-related: {court_keys}")
print(f"Date-related: {date_keys}")

print("\n=== Nested structures (first level) ===")
for key, val in sample.items():
    if isinstance(val, dict):
        print(f"  {key} is a dict with keys: {list(val.keys())}")
    elif isinstance(val, list) and val and isinstance(val[0], dict):
        print(f"  {key} is a list of dicts; first item keys: {list(val[0].keys())}")
