import sys
directory_path = "/home/houzhiyan/dataset/llava/new_eval_tool"
sys.path.insert(0, directory_path)
import evaluate_art_long_sentences,evaluate_FOMC,evaluate_math,evaluate_numglue,evaluate_object,evaluate_science,evaluate_medical_long_sentences,evaluate_ocr

import os
import glob
from tqdm import tqdm

def evaluate(filepath):
    base_name = os.path.basename(filepath)
    
    if "art" in base_name:
        print("-----------------------------strat to evaluate art-----------------------------",'\n')
        use_json_file_path = "/home/houzhiyan/dataset/llava/infer_answers/art/test_infer_answer.json"
        save_json_file_path = filepath.replace('predictions','evaluations')
        evaluate_art_long_sentences.eval_results(use_json_file_path,filepath,save_json_file_path,is_reasoning=False)

    elif "fomc" in base_name:
        print("-----------------------------strat to evaluate fomc-----------------------------",'\n')
        use_json_file_path = "/home/houzhiyan/dataset/llava/infer_answers/fomc/test_infer_answer.json"
        save_json_file_path = filepath.replace('predictions','evaluations')
        evaluate_FOMC.eval_results(use_json_file_path,filepath,save_json_file_path,is_reasoning=False)

    elif "medical" in base_name:
        print("-----------------------------strat to evaluate medical-----------------------------",'\n')
        use_json_file_path = "/home/houzhiyan/dataset/llava/infer_answers/medical/test_infer_answer.json"
        save_json_file_path = filepath.replace('predictions','evaluations')
        evaluate_medical_long_sentences.eval_results(use_json_file_path,filepath,save_json_file_path,is_reasoning=False)

    elif "ocr" in base_name.lower():
        print("-----------------------------strat to evaluate OCR-----------------------------",'\n')
        use_json_file_path = "/home/houzhiyan/dataset/llava/infer_answers/ocr/test_infer_use_reasoning.json"
        save_json_file_path = filepath.replace('predictions','evaluations')
        evaluate_ocr.eval_results(use_json_file_path,filepath,save_json_file_path,is_reasoning=False)

    elif "math" in base_name:
        print("-----------------------------strat to evaluate math-----------------------------",'\n')
        use_json_file_path = "/home/houzhiyan/dataset/llava/infer_answers/math/test_infer_answer.json"
        save_json_file_path = filepath.replace('predictions','evaluations')
        evaluate_math.eval_results(use_json_file_path,filepath,save_json_file_path,is_reasoning=False)

    elif "numglue" in base_name:
        print("-----------------------------strat to evaluate numglue-----------------------------",'\n')
        use_json_file_path = "/home/houzhiyan/dataset/llava/infer_answers/numglue/NumGLUE_test_answer.json"
        save_json_file_path = filepath.replace('predictions','evaluations')
        evaluate_numglue.eval_results(use_json_file_path,filepath,save_json_file_path,is_reasoning=False)

    elif "science" in base_name:
        print("-----------------------------strat to evaluate science-----------------------------",'\n')
        use_json_file_path = "/home/houzhiyan/dataset/llava/infer_answers/science/test_ann_infer_answer.json"
        save_json_file_path = filepath.replace('predictions','evaluations')
        evaluate_science.eval_results(use_json_file_path,filepath,save_json_file_path,is_reasoning=False)

    # elif "object" in base_name:
    #     print("-----------------------------strat to evaluate object-----------------------------",'\n')
    #     use_json_file_path = '/public/home/houzhiyan/llava/llava_datasets/new_eval_tool/test_object/test_infer_answer.json'
    #     save_json_file_path = filepath.replace('predictions','evaluations')
    #     evaluate_object.eval_results(use_json_file_path,filepath,save_json_file_path)

def main(filepath):

    for filename in tqdm(glob.glob(f"{filepath}/*/predictions/*.jsonl")):
        print(f'evaluate {filename}')
        dir_filepath = os.path.dirname(filename)
        save_filepath = dir_filepath.replace('predictions','evaluations')
        os.makedirs(save_filepath,exist_ok=True)
        evaluate(filename)

if __name__ == "__main__":

    filepath = f"/home/houzhiyan/CLMM/without_reasoning/llava-v1.5-7b/order1/moelora"
    main(filepath)