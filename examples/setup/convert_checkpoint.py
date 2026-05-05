import argparse

from transformers import AutoTokenizer, AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizer


def main(args):
    print(f"Loading checkpoint from {args.load_path} ...")
    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(args.load_path)
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(args.load_path, dtype="bfloat16")
    print(f"Saving checkpoint to {args.save_path} ...")
    tokenizer.save_pretrained(args.save_path)
    model.save_pretrained(args.save_path, max_shard_size="4GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--load_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    args = parser.parse_args()
    main(args)
