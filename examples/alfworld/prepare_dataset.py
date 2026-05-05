import os
import json
import random
import argparse

from rllm.data.dataset import DatasetRegistry


base_path = os.path.dirname(os.path.realpath(__file__))
root_path = os.path.join(base_path, "..", "..")
config_path = os.path.join(root_path, "agentgym", "agentenv-alfworld", "configs")
mapping_path = {
    "train": os.path.join(config_path, "mappings_train.json"),
    "test": os.path.join(config_path, "mappings_test.json")
}


def load_mapping(path: str):
    with open(path, "r", encoding="utf-8") as file:
        mappings = json.load(file)
    return mappings


def subtask_name(name: str):
    if name.startswith("pick_and_place_simple"):
        return "pick"
    elif name.startswith("look_at_obj_in_light"):
        return "look"
    elif name.startswith("pick_clean_then_place_in_recep"):
        return "clean"
    elif name.startswith("pick_heat_then_place_in_recep"):
        return "heat"
    elif name.startswith("pick_cool_then_place_in_recep"):
        return "cool"
    elif name.startswith("pick_two_obj_and_place"):
        return "pick2"
    else:
        raise ValueError(f"Subtask {name} is unknown.")


def create_alfworld_text_dataset(
    seed: int = 42,
    train_size: int = -1,
    test_size: int = -1,
    num_steps: int = 50,
):
    generator = random.Random(seed)

    train_cands = load_mapping(mapping_path["train"])
    test_cands = load_mapping(mapping_path["test"])
    if train_size <= 0:
        train_size = len(train_cands)
    if test_size <= 0:
        test_size = len(test_cands)
    train_samples = generator.sample(train_cands, k=train_size)
    test_samples = generator.sample(test_cands, k=test_size)

    train_data = []
    for sample in train_samples:
        random_seed = generator.randint(1, 1000000)
        task_index = sample["item_id"]
        data_source = subtask_name(sample["task_type"])
        train_data.append({
            "random_seed": random_seed,
            "data_source": data_source,
            "num_steps": num_steps,
            "task_index": task_index,
        })

    test_data = []
    for sample in test_samples:
        random_seed = generator.randint(1, 1000000)
        task_index = sample["item_id"]
        data_source = subtask_name(sample["task_type"])
        test_data.append({
            "random_seed": random_seed,
            "data_source": data_source,
            "num_steps": num_steps,
            "task_index": task_index,
        })

    train_dataset = DatasetRegistry.register_dataset("alfworld_text", train_data, "train")
    test_dataset = DatasetRegistry.register_dataset("alfworld_text", test_data, "test")
    return train_dataset, test_dataset


def main(args):
    train_dataset, test_dataset = create_alfworld_text_dataset(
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
        '--seed',
        type=int,
        default=42,
        help='Random seed for dataset generation.'
    )
    parser.add_argument(
        '--train_size',
        type=int,
        default=-1,
        help='Number of train tasks. Use <=0 to include all train candidates.'
    )
    parser.add_argument(
        '--test_size',
        type=int,
        default=-1,
        help='Number of test tasks. Use <=0 to include all test candidates.'
    )
    parser.add_argument(
        '--num_steps',
        type=int,
        default=50,
        help='Number of steps for each task.'
    )
    args = parser.parse_args()
    main(args)
