from datasets import load_dataset

dataset = load_dataset("yubo2333/MMLongBench-Doc")

samples = dataset["train"]

print("Total Q&A:", len(samples))
print(samples[0])