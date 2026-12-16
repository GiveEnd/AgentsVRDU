from datasets import load_dataset
import json

ds = load_dataset(
    "yubo2333/MMLongBench-Doc",
    split="train"
)

print("TOTAL QA RECORDS:", len(ds))

print("\nDATASET FEATURES:")
print(ds.features)

print("\nFIRST QA RECORD:")
print(json.dumps(
    ds[0],
    ensure_ascii=False,
    indent=2,
    default=str
))

print("\nSECOND QA RECORD:")
print(json.dumps(
    ds[1],
    ensure_ascii=False,
    indent=2,
    default=str
))