# How to run: python 1_isabelle_verifier.py UNSLOTH(True, False) BASE_ONLY(True, False) BASE_MODEL LORA_MODEL(N/A for nothing) PROMPT(MATH/REASONING)


import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from timeit import Timer
from typing import Any, List, Optional, TextIO
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI


def read_config(filename):
    with open(filename, "r") as file:
        config = json.load(file)
    return config


load_dotenv()
config = read_config(os.getenv("INFERENCE_CONFIG_FILE"))


ISABELLE_PATH = config["paths"]["isabelle_path"]
ISABELLE_COMMAND = f"{ISABELLE_PATH} build -D"

VERBOSE = config["processing_config"]["verbose"]
REPAIR_PROOF_ATTEMPTS = config["processing_config"]["repair_proof_attempts"]

math_prompt_style = config["prompts"]["math_style"]
reasoning_prompt_style = config["prompts"]["reasoning_style"]

MODEL = "deepseek-chat"


def log(
    *values: Any,
    sep: str = " ",
    end: str = "\n",
    file: Optional[TextIO] = None,
    flush: bool = False,
    with_time: bool = True,
) -> None:

    if not VERBOSE:
        return
    message = sep.join(str(value) for value in values)

    timestamp = f"[{datetime.now()}]" if with_time else ""
    formatted_message = f"{timestamp} {message}"

    output_file = file if file is not None else sys.stdout

    print(formatted_message, end=end, file=output_file, flush=flush)


def convert_to_command(command: str):
    return command.split()


def convert_to_shell_command(command: str):
    return [command]


def run_command_with_output(command, execution_dir=None, timeout=None):
    full_output = []
    full_error = []

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        universal_newlines=True,
        cwd=execution_dir,
        env=os.environ.copy(),
        shell=True,
        preexec_fn=None if timeout is None else os.setsid,
    )

    def kill_process():
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            time.sleep(1)
            if process.poll() is None:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass

    timer = None
    if timeout:
        timer = Timer(timeout, kill_process)
        timer.start()

    try:
        while True:
            output = process.stdout.readline()
            error = process.stderr.readline()

            if not output and not error and process.poll() is not None:
                break

            if output:
                log(output.rstrip())
                full_output.append(output)
                sys.stdout.flush()

            if error:
                log(error.rstrip(), file=sys.stderr)
                full_error.append(error)
                sys.stderr.flush()

        return_code = process.poll()

        if timer and timer.is_alive():
            timer.cancel()

        if return_code is None:
            raise TimeoutError(f"Command execution timed out after {timeout} seconds")

        return return_code, "".join(full_output), "".join(full_error)

    finally:
        if timer:
            timer.cancel()
        if process.poll() is None:
            kill_process()


def read_json_file(json_file_path: str):
    with open(json_file_path, "r") as file:
        return json.load(file)


def write_json_file(json_file_path: str, content: str):
    with open(json_file_path, "w") as file:
        json.dump(content, file)


def read_file(file_path: str) -> Optional[str]:
    try:
        with open(file_path, "r") as file:
            return file.read()
    except Exception as e:
        print(f"Error reading file: {e}")
        return None


def extract_theories_files(content: str) -> List[str]:
    theories_pattern = r"theories\s*(.*?)(?=\s+document_files|\s*$)"
    theories_match = re.search(theories_pattern, content, re.DOTALL)

    if not theories_match:
        return []

    theories_text = theories_match.group(1)
    theories = [theory.strip() for theory in theories_text.split() if theory.strip()]

    theory_files = [f"{theory}.thy" for theory in theories]
    return theory_files


def get_subfolders(folder: str) -> List[str]:
    return [f.path for f in os.scandir(folder) if f.is_dir()]


def get_files_in_folder(folder: str) -> List[str]:
    return [f.path for f in os.scandir(folder) if f.is_file()]


def process_root_file(file_path: str) -> List[str]:
    content = read_file(file_path)
    if content is None:
        return []

    return extract_theories_files(content)


def verify_isabelle_session(project_folder: str):
    command_string = f"{ISABELLE_COMMAND} {project_folder}"
    command = convert_to_shell_command(command_string)

    log("<br>")
    log(f"<b>Verifying Isabelle project... {project_folder.split('/')[-1]}</b>")
    output = run_command_with_output(command)
    if (
        "error" in output[1]
        or "fail" in output[1]
        or "malformed" in output[1]
        or "incorrect"
    ):
        return [False, output[1]]
    return [True, output[1]]


def find_lemma_index_in_translations(lemma, translations):
    for index, pair in enumerate(translations):
        if pair[1] == lemma:
            return index
    return -1


def get_lemmas_proofs_for_file(extraction_file_path: str):
    file_content = read_json_file(extraction_file_path)
    translations = file_content.get("translations")
    if translations is None or len(translations) == 0:
        return []

    problem_names = file_content.get("problem_names")
    problem_names_len = len(problem_names)

    lemmas_with_proofs = []

    index = 0
    lemma = None

    while index < problem_names_len:
        lemma = problem_names[index]
        if lemma[0:5] == "lemmas":
            index += 1
            continue

        current_proof = ""

        next_lemma_translations_index = None
        if index + 1 < problem_names_len:
            next_lemma = problem_names[index + 1]
            next_lemma_translations_index = find_lemma_index_in_translations(
                next_lemma, translations
            )
        if next_lemma_translations_index is None:
            next_lemma_translations_index = len(translations)

        lemma_index = find_lemma_index_in_translations(lemma, translations)
        for i in range(lemma_index + 1, next_lemma_translations_index):
            current_proof = f"{current_proof} {translations[i][1]}".strip()

        lemmas_with_proofs.append((lemma, current_proof))
        index += 1

    return lemmas_with_proofs


def find_text_and_next_line(content, search_text):
    start_pos = content.find(search_text)
    if start_pos == -1:
        return None

    end_pos = start_pos + len(search_text)

    next_line_start = content.find("\n", end_pos) + 1
    if next_line_start == 0:
        return None

    next_line_end = content.find("\n", next_line_start)
    if next_line_end == -1:
        next_line_end = len(content)

    return next_line_start


def find_string_in_file(filename, search_string, case_sensitive=True):
    try:
        with open(filename, "r", encoding="utf-8") as file:
            if not case_sensitive:
                search_string = search_string.lower()

            for line_number, line in enumerate(file, 1):
                current_line = line.rstrip()
                compare_line = current_line if case_sensitive else current_line.lower()

                if search_string in compare_line:
                    return line_number, current_line

        return None, None

    except FileNotFoundError:
        raise FileNotFoundError(f"The file '{filename}' was not found.")
    except Exception as e:
        raise Exception(f"An error occurred while reading the file: {str(e)}")


def create_text_file(filename, content):
    try:
        with open(filename, "w", encoding="utf-8") as file:
            file.write(content)
        return True
    except Exception as e:
        print(f"Error creating file: {e}")
        return False


def extract_theory_name(extractions_file_name, prefix=None):
    try:
        parts = extractions_file_name.split("_ground_truth")
        if len(parts) != 2:
            return None

        pre_ground = parts[0]

        if prefix:
            if prefix not in pre_ground:
                return None
            result = pre_ground.split(prefix)[-1]
            return result.lstrip("_")
        else:
            return pre_ground.split("_")[-1]

    except Exception:
        return None


client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com/v1"
)


def infer(prompt, text=""):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": math_prompt_style[0]},
            {"role": "user", "content": math_prompt_style[1].format(prompt)},
        ],
        stream=False,
    )
    return response.choices[0].message.content


def restore_original_theory_file(
    original_theory_file_path, backup_original_theory_file_path
):
    _ = os.remove(original_theory_file_path)
    _ = shutil.move(backup_original_theory_file_path, original_theory_file_path)


def prepare_new_theory_file(
    original_theory_file_path, backup_original_theory_file_path, new_theory_content
):
    _ = shutil.move(original_theory_file_path, backup_original_theory_file_path)
    create_text_file(original_theory_file_path, new_theory_content)


def verify_all_sessions(afp_extractions_folder, afp_extractions_original):
    sessions = get_subfolders(afp_extractions_folder)

    successes = 0
    failures = 0

    for session in sessions[0:1]:
        session_name = session.split("/")[-1]
        theory_files = get_files_in_folder(session)
        for theory_file in theory_files:
            theory_name = extract_theory_name(
                theory_file.split("/")[-1], session.split("/")[-1]
            )
            original_theory_file_path = (
                f"{afp_extractions_original}/thys/{session_name}/{theory_name}.thy"
            )

            if not os.path.exists(original_theory_file_path):
                log(f"Original theory not found: {original_theory_file_path}")
            else:
                log(
                    "***********************************************************************"
                )
                log(f"Processing theory: {theory_file}\n")

                lemmas_and_proofs = get_lemmas_proofs_for_file(theory_file)
                for _, (lemma, ground_proof) in enumerate(lemmas_and_proofs):
                    log(f"Processing lemma: {lemma}")

                    original_theory_file_path = f"{afp_extractions_original}/thys/{session_name}/{theory_name}.thy"
                    backup_original_theory_file_path = f"{afp_extractions_original}/thys/{session_name}/{theory_name}_backup.thy"
                    original_theory_content = read_file(original_theory_file_path)

                    log(f"Original theory file: {original_theory_file_path}")

                    infereced_proof = infer(lemma)
                    log(
                        "*************************** 1st INFERENCE: ************************************"
                    )
                    log(f"{infereced_proof}")
                    log(
                        "**************************************************************************"
                    )
                    # TODO JCRECIO
                    generated_proof = infereced_proof

                    if config["display"]["ground_proof"]:
                        log("---> Ground proof:\n")
                        print(f"{ground_proof}\n\n")

                    log("---> Generated proof:\n")
                    print(f"{generated_proof}\n\n")

                    new_theory_content = original_theory_content.replace(
                        ground_proof, generated_proof
                    )

                    if new_theory_content is None:
                        print("No theory content found")
                        continue

                    prepare_new_theory_file(
                        original_theory_file_path,
                        backup_original_theory_file_path,
                        new_theory_content,
                    )
                    restore_original_theory_file(
                        original_theory_file_path, backup_original_theory_file_path
                    )

                    result = verify_isabelle_session(
                        f"{afp_extractions_original}/thys/{session_name}"
                    )

                    history = f"{lemma} {generated_proof}"
                    if result[0] is False:
                        history = f"{history} This is the error output: {result[1]}"
                        log("Not a valid Isabelle proof!")
                        log(f"Error details: {result[1]}")

                        for i in range(REPAIR_PROOF_ATTEMPTS):
                            log(f"Attempting to repair proof... Attempt {i + 1}")
                            log(
                                "*************************** HISTORY: ************************************"
                            )
                            log(f"{history}")
                            log(
                                "*************************************************************************"
                            )

                            [prompt_h, inferenced_value_h_array] = (
                                infer_proof_with_history(history)
                            )
                            inferenced_value_h = inferenced_value_h_array[0]
                            log(
                                "*************************** 2nd INFERENCE: ************************************"
                            )
                            log(f"{infereced_proof}")
                            log(
                                "**************************************************************************"
                            )

                            generated_proof = extract_proof_from_text(
                                prompt_h, inferenced_value_h
                            )

                            log(f"---> Generated proof after attempt {i + 1}:\n")
                            print(f"{generated_proof}\n\n")

                            new_theory_content = original_theory_content.replace(
                                ground_proof, generated_proof
                            )

                            if new_theory_content is None:
                                log("No theory content found")
                                continue

                            prepare_new_theory_file(
                                original_theory_file_path,
                                backup_original_theory_file_path,
                                new_theory_content,
                            )
                            restore_original_theory_file(
                                original_theory_file_path,
                                backup_original_theory_file_path,
                            )

                            result = verify_isabelle_session(
                                f"{afp_extractions_original}/thys/{session_name}"
                            )
                            if result[0] is True:
                                break

                        if result[0] is False:
                            failures += 1
                            log(
                                f"After {REPAIR_PROOF_ATTEMPTS} attempts, did not get a valid Isabelle proof!"
                            )
                            log(f"Error details: {result[1]}")
                        else:
                            log("Successful ISABELLE/HOL proof!!")
                            successes += 1
                    log(
                        "***********************************************************************"
                    )


verify_all_sessions(
    config["paths"]["afp_extractions_folder"],
    config["paths"]["afp_extractions_original"],
)
