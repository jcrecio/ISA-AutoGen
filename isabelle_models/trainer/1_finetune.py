"""
Required environment variables:
- FINETUNE_CONFIG_FILE
Examples: 1__lora_finetune_reasoner_light_config.json
          1__lora_finetune_reasoner_heavy_config.json

- WANDB_TOKEN: Token to log progress in Wandb
- HF_TOKEN: Hugging face token (write)
-

Usage:
$ python /1_finetune_reasoner_custom.py <base model> <name for the finetuned model>

"""

import json
import sys
import wandb
import os
from huggingface_hub import login
from datasets import load_dataset
from datasets import DatasetDict
from unsloth import is_bfloat16_supported, FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from dotenv import load_dotenv


def read_config(filename):
    with open(filename, "r") as file:
        config = json.load(file)
    return config


load_dotenv()
config = read_config(os.getenv("FINETUNE_CONFIG_FILE"))

wandb_token = os.getenv("WANDB_TOKEN")

hf_token = os.getenv("HF_TOKEN")
login(hf_token)

base_model = sys.argv[1]
new_model_local = sys.argv[2]

wandb.login(key=wandb_token)
run = wandb.init(
    project=new_model_local.split("/")[0],
    job_type="training",
    anonymous="allow",
)


max_seq_length = 2048
dtype = None
load_in_4bit = True


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=base_model,
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
    token=hf_token,
)

train_prompt_style = config["training"]["messages"]
EOS_TOKEN = tokenizer.eos_token


def formatting_prompts_func_selector():
    if config["training"]["training_type"] == "raw_input_output":
        return formatting_raw_input_output
    if config["training"]["training_type"] == "reasoner":
        return formatting_reasoner
    if config["training"]["training_type"] == "math":
        return formatting_math


def formatting_raw_input_output(examples):
    theorems = examples["theorem_statement"]
    reasoning = examples["reasoning"]
    proofs = examples["proof"]
    texts = []

    for theorem, _, proof in zip(theorems, reasoning, proofs):
        prompt = train_prompt_style.copy()
        prompt[0]["content"] = f"{theorem}"
        prompt[1]["content"] = proof.strip()

        text = json.dumps(prompt) + EOS_TOKEN
        texts.append(text)
    return {"text": texts}


def formatting_reasoner(examples):
    theorems = examples["theorem_statement"]
    reasoning = examples["reasoning"]
    proofs = examples["proof"]
    texts = []

    for theorem, think, proof in zip(theorems, reasoning, proofs):
        prompt = train_prompt_style.copy()
        prompt[1]["content"] = f"Theorem: {theorem}"
        prompt[2]["thinking"] = think
        prompt[3]["content"] = proof.strip()

        text = json.dumps(prompt) + EOS_TOKEN
        texts.append(text)
    return {"text": texts}


def formatting_math(examples):
    theorems = examples["theorem_statement"]
    reasoning = examples["reasoning"]
    proofs = examples["proof"]
    texts = []

    for theorem, _, proof in zip(theorems, reasoning, proofs):
        prompt = train_prompt_style.copy()
        prompt[1]["content"] = f"Theorem: {theorem}"
        prompt[2]["content"] = proof.strip()

        text = json.dumps(prompt) + EOS_TOKEN
        texts.append(text)
    return {"text": texts}


DATASET_FILE = config["training"]["dataset_file"]

dataset = load_dataset(
    "jcrecio/AFP_Theories",
    data_files=DATASET_FILE,
    split="train",
    trust_remote_code=True,
)

formatting_prompts_func = formatting_prompts_func_selector()

dataset = dataset.map(
    formatting_prompts_func,
    batched=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=config["peft_config"]["r"],
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "lm_head",
    ],
    lora_alpha=config["peft_config"]["lora_alpha"],
    lora_dropout=config["peft_config"]["lora_dropout"],
    bias=config["peft_config"]["bias"],
    use_gradient_checkpointing=config["peft_config"]["use_gradient_checkpointing"],
    random_state=config["peft_config"]["random_state"],
    use_rslora=config["peft_config"]["use_rslora"],
    loftq_config=config["peft_config"]["loftq_config"],
)

split_dataset = dataset.train_test_split(test_size=config["dataset_config"]["test_size"])
dataset = DatasetDict(
    {
        "train": split_dataset["train"],
        "eval": split_dataset["test"],
    }
)

training_args = TrainingArguments(
    per_device_train_batch_size=config["training_args"]["per_device_train_batch_size"],
    gradient_accumulation_steps=config["training_args"]["gradient_accumulation_steps"],
    gradient_checkpointing=config["training_args"]["gradient_checkpointing"],
    warmup_ratio=config["training_args"]["warmup_ratio"],
    max_steps=config["training_args"]["max_steps"],
    learning_rate=config["training_args"]["learning_rate"],
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    logging_steps=config["training_args"]["logging_steps"],
    optim=config["training_args"]["optim"],
    weight_decay=config["training_args"]["weight_decay"],
    lr_scheduler_type=config["training_args"]["lr_scheduler_type"],
    seed=config["training_args"]["seed"],
    output_dir=config["training_args"]["output_dir"],
    report_to=config["training_args"]["report_to"],
    save_strategy=config["training_args"]["save_strategy"],
    save_steps=config["training_args"]["save_steps"],
    eval_strategy=config["training_args"]["eval_strategy"],
    eval_steps=config["training_args"]["eval_steps"],
    dataloader_num_workers=config["training_args"]["dataloader_num_workers"],
    remove_unused_columns=config["training_args"]["remove_unused_columns"],
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["eval"],
    dataset_text_field=config["trainer_config"]["dataset_text_field"],
    max_seq_length=config["trainer_config"]["max_seq_length"],
    dataset_num_proc=config["trainer_config"]["dataset_num_proc"],
    packing=config["trainer_config"]["packing"],
    args=training_args,
)

trainer_stats = trainer.train()

model.save_pretrained(new_model_local)
tokenizer.save_pretrained(new_model_local)

model.save_pretrained_merged(
    new_model_local,
    tokenizer,
    save_method=config["save_method"],
)
