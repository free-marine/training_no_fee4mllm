import os
import json
import random
from typing import List, Dict, Any
from datasets import load_dataset


def load_data(name: str) -> List[Dict[str, Any]]:

    if name == "AIME24":    
        dataset = load_dataset("HuggingFaceH4/aime_2024", split="train")
        data = [{"problem": each["problem"], "groundtruth": each["answer"]} for each in dataset.to_list()]
        return data

    elif name == "AIME25":
        dataset = load_dataset("yentinglin/aime_2025", split="train")
        data = [{"problem": each["problem"], "groundtruth": each["answer"]} for each in dataset.to_list()]
        return data
    
    elif name == "DAPO-Math-17k":
        if os.path.exists("data/math/dataset/DAPO-Math-17k.json"):
            return json.load(open("data/math/dataset/DAPO-Math-17k.json"))
        else:
            dataset = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
            data = dataset.to_list()
            transformed = {}
            for record in data:
                problem = record["prompt"][0]["content"].replace(
                    "Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n",
                    "",
                ).replace('\n\nRemember to put your answer on its own line after "Answer:".', "")
                groundtruth = record["reward_model"]["ground_truth"]
                transformed[problem] = groundtruth
            random.seed(42)
            transformed = [{"problem": k, "groundtruth": v} for k, v in transformed.items()]
            random.shuffle(transformed)
            os.makedirs("data/math/dataset", exist_ok=True)
            json.dump(transformed, open("data/math/dataset/DAPO-Math-17k.json", "w"), indent=2)
            return transformed
    elif name == "MathVista_MINI":
        if os.path.exists("data/math/dataset/MathVista_MINI.json"):
            return json.load(open("data/math/dataset/MathVista_MINI.json"))
        else:
            import pandas as pd
            df = pd.read_csv("/root/LMUData/MathVista_MINI.tsv", sep="\t")
            data = []
            for _, row in df.iterrows():
                problem = row["question"]
                groundtruth = row["answer"]
                image = row["image"]
                data.append({"problem": problem, "groundtruth": groundtruth, "image": image})
            os.makedirs("data/math/dataset", exist_ok=True)
            json.dump(data, open("data/math/dataset/MathVista_MINI.json", "w"), indent=2)
            return data
    elif name == "MMK12":
        if os.path.exists("/root/autodl-tmp/mmk12/data/train-00000-of-00003.json"):
            data = []
            for index in range(1,3):
                with open(f"/root/autodl-tmp/mmk12/data/train-0000{index}-of-00003.json", "r", encoding="utf-8") as f:
                    for line in f:
                        data.append(json.loads(line))
            data = [{"problem": each["question"], "groundtruth": each["answer"], "image": each["image"]} for each in data]
            return data


    raise ValueError(f"Unsupported dataset: {name}")