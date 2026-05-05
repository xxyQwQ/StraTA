import random
import argparse

from rllm.data.dataset import DatasetRegistry


def create_webshop_text_dataset(
    seed: int = 42,
    train_size: int = -1,
    test_size: int = -1,
    num_steps: int = 15,
):
    generator = random.Random(seed)

    train_cands = list(range(500, 6910))
    test_cands = list(range(0, 500))
    if train_size <= 0:
        train_size = len(train_cands)
    if test_size <= 0:
        test_size = len(test_cands)
    train_indices = generator.sample(train_cands, k=train_size)
    test_indices = generator.sample(test_cands, k=test_size)

    train_data = []
    for task_index in train_indices:
        train_data.append({
            "random_seed": generator.randint(1, 1000000),
            "data_source": "webshop",
            "num_steps": num_steps,
            "task_index": task_index
        })

    test_data = []
    for task_index in test_indices:
        test_data.append({
            "random_seed": generator.randint(1, 1000000),
            "data_source": "webshop",
            "num_steps": num_steps,
            "task_index": task_index
        })

    train_dataset = DatasetRegistry.register_dataset("webshop_text", train_data, "train")
    test_dataset = DatasetRegistry.register_dataset("webshop_text", test_data, "test")
    return train_dataset, test_dataset


def main(args):
    train_dataset, test_dataset = create_webshop_text_dataset(
        seed=args.seed,
        train_size=args.train_size,
        test_size=args.test_size,
        num_steps=args.num_steps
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
        default=500,
        help="Number of test tasks. Use <=0 to include all test candidates."
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=15,
        help="Number of steps for each task."
    )
    args = parser.parse_args()
    main(args)
