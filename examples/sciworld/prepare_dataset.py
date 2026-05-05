import os
import json
import random
import argparse

from rllm.data.dataset import DatasetRegistry


base_path = os.path.dirname(os.path.realpath(__file__))
root_path = os.path.join(base_path, "..", "..")
config_path = os.path.join(root_path, "agentgym", "agentenv-sciworld", "configs")
split_path = {
    "train": os.path.join(config_path, "train_split.json"),
    "test": os.path.join(config_path, "test_split.json")
}
level_to_num_tasks = {
    "1-1": 30, "1-2": 30, "1-3": 30, "1-4": 30,
    "2-1": 540, "2-2": 436, "2-3": 300,
    "3-1": 20, "3-2": 20, "3-3": 900, "3-4": 600,
    "4-1": 300, "4-2": 300, "4-3": 300, "4-4": 300,
    "5-1": 126, "5-2": 126,
    "6-1": 32, "6-2": 36, "6-3": 36,
    "7-1": 125, "7-2": 125, "7-3": 125,
    "8-1": 14, "8-2": 10,
    "9-1": 168, "9-2": 1386, "9-3": 162,
    "10-1": 120, "10-2": 480,
}
excluded_levels = [
    "5-1", "5-2",
    "9-1", "9-2", "9-3",
    "10-1", "10-2"
]
available_levels = [
    "2-2", "2-3",
    "3-3", "3-4",
    "4-1", "4-2", "4-3", "4-4",
    "6-1", "6-2", "6-3",
    "7-1", "7-2", "7-3"
]


task_index_to_level = {}
cumulative_num_tasks = 0
for level, num_tasks in level_to_num_tasks.items():
    if level in excluded_levels:
        continue
    for task_index in range(cumulative_num_tasks, cumulative_num_tasks + num_tasks):
        task_index_to_level[task_index] = level
    cumulative_num_tasks += num_tasks


def load_split(path: str):
    with open(path, "r", encoding="utf-8") as file:
        split = json.load(file)
    return split


def subtask_name(level: str):
    if level in ["2-2", "2-3"]:
        return "measure"
    elif level in ["3-3", "3-4"]:
        return "test-cond"
    elif level in ["4-1", "4-2", "4-3", "4-4"]:
        return "find"
    elif level in ["6-1", "6-2", "6-3"]:
        return "chem-mix"
    elif level in ["7-1", "7-2", "7-3"]:
        return "lifespan"
    else:
        raise ValueError(f"Subtask {level} is unknown.")


def create_sciworld_text_dataset(
    seed: int = 42,
    train_size: int = -1,
    test_size: int = -1,
    num_steps: int = 20,
):
    generator = random.Random(seed)

    train_ids = load_split(split_path["train"])
    test_ids = load_split(split_path["test"])
    train_cands, test_cands = [], []
    for id in train_ids:
        index = int(id["item_id"].lstrip("sciworld_"))
        level = task_index_to_level[index]
        if level in available_levels:
            train_cands.append({"index": index, "level": level})
    for id in test_ids:
        index = int(id["item_id"].lstrip("sciworld_"))
        level = task_index_to_level[index]
        if level in available_levels:
            test_cands.append({"index": index, "level": level})
    if train_size <= 0:
        train_size = len(train_cands)
    if test_size <= 0:
        test_size = len(test_cands)
    train_cands = generator.sample(train_cands, k=train_size)
    test_cands = generator.sample(test_cands, k=test_size)

    train_data = []
    for sample in train_cands:
        random_seed = generator.randint(1, 1000000)
        task_index = sample["index"]
        data_source = subtask_name(sample["level"])
        train_data.append({
            "random_seed": random_seed,
            "data_source": data_source,
            "num_steps": num_steps,
            "task_index": task_index,
        })

    test_data = []
    for sample in test_cands:
        random_seed = generator.randint(1, 1000000)
        task_index = sample["index"]
        data_source = subtask_name(sample["level"])
        test_data.append({
            "random_seed": random_seed,
            "data_source": data_source,
            "num_steps": num_steps,
            "task_index": task_index,
        })

    train_dataset = DatasetRegistry.register_dataset("sciworld_text", train_data, "train")
    test_dataset = DatasetRegistry.register_dataset("sciworld_text", test_data, "test")
    return train_dataset, test_dataset


def main(args):
    train_dataset, test_dataset = create_sciworld_text_dataset(
        seed=args.seed,
        train_size=args.train_size,
        test_size=args.test_size,
        num_steps=args.num_steps,
    )
    print(f"train dataset: {len(train_dataset.get_data())} samples")
    print(f"test dataset: {len(test_dataset.get_data())} samples")
    print(f"train sample: {train_dataset.get_data()[0]}")
    print(f"test sample: {test_dataset.get_data()[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset generation."
    )
    parser.add_argument(
        "--train_size",
        type=int,
        default=-1,
        help="Number of train tasks. Use <=0 to include all train candidates."
    )
    parser.add_argument(
        "--test_size",
        type=int,
        default=-1,
        help="Number of test tasks. Use <=0 to include all test candidates."
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=20,
        help="Number of steps for each task."
    )
    args = parser.parse_args()
    main(args)
