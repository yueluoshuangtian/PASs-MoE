import json
import os
from tqdm import tqdm
import glob
def read_json_lines(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        json_datas = []
        # 逐行读取文件
        for line in file:
            # 将每行的内容解析为 JSON 对象
            data = json.loads(line)
            # 输出所需的信息
            question_id = data.get('question_id', 'N/A')
            image = data.get('image', 'N/A')
            text = data.get('text', 'N/A')
            answer = data.get('answer','N/A')
            new_dict = {'question_id':question_id,
                        'image':image,
                        'text':text,
                        'answer':answer}
            json_datas.append(new_dict)
    return json_datas
def save_loads_json(list,save_path):
    with open(save_path, "w") as f:
        for item in list:
            json.dump(item, f)
            f.write("\n")
def change_art(filepath):
    datas = read_json_lines(file_path=filepath)
    new_datas = []
    for data in tqdm(datas):
        data['text'] = data['text'].replace('\nPlease respond briefly.','\nAnalyze the art problem simply and give a reasoning process,then answer the question briefly.')
        new_datas.append(data)
    save_filepath = filepath.replace('.json','_reasoning.json')
    save_loads_json(new_datas,save_filepath)
    return new_datas
def change_mdeical(filepath):
    datas = read_json_lines(file_path=filepath)
    new_datas = []
    for data in tqdm(datas):
        data['text'] = data['text'].replace('\nAnswer the question using a single word or phrase.','\nAnalyze the question and give the reasoning process first,then answer the question using a single word or phrase.')
        data['text'] = data['text'].replace('\nPlease respond briefly.','\nAnalyze the question and give the reasoning process first,then please respond briefly.')
        new_datas.append(data)
    save_filepath = filepath.replace('.json','_reasoning.json')
    save_loads_json(new_datas,save_filepath)
    return new_datas

def change_math(filepath):
    datas = read_json_lines(file_path=filepath)
    new_datas = []
    for data in tqdm(datas):
        image_name = data['image']
        if "Pattern" in image_name:
            data['text'] = data['text'].replace('\nAnswer with the option\'s letter from the given choices directly.','\nFind the pattern first then give the answer,then answer with the option\'s letter from the given choices directly.')
        elif "GeometryNumericCal" in image_name:
            data['text'] = data['text'].replace('\nAnswer with the option\'s letter from the given choices directly.','\nAnalyze this geometric problem simply and give the solution process,then answer with the option\'s letter from the given choices directly.')
        elif 'PlotCompare' in image_name:
            data['text'] = data['text'] + "\nAnalyze the chart simply and give the reasoning process,then answer the question."
        elif 'BarPieCompare' in image_name:
            data['text'] = data['text'] + "\nGive the reasoning process for the chart problem,then answer the question."
        elif 'GeometryPositionShape' in image_name:
            data['text'] = data['text'].replace('\nAnswer with the option\'s letter from the given choices directly.','\nGive the reasoning process for the geometry position and shape question,then answer with the option\'s letter from the given choices directly.')
        elif 'Probability' in image_name:
            data['text'] = data['text'].replace('\nAnswer with the option\'s letter from the given choices directly.','\nGive the reasoning process for the probability problem simply,then answer with the option\'s letter from the given choices directly.')
        elif 'QuantityNumber' in image_name:
            data['text'] = data['text'].replace('\nAnswer with the option\'s letter from the given choices directly.','\nGive the reasoning process for the quantity problem simply,then answer with the option\'s letter from the given choices directly.')
        new_datas.append(data)
    save_filepath = filepath.replace('.json','_reasoning.json')
    save_loads_json(new_datas,save_filepath)
    return new_datas

def change_science(filepath):
    datas = read_json_lines(file_path=filepath)
    new_datas = []
    for data in tqdm(datas):
        data['text'] = data['text'].replace('\nAnswer with the option\'s letter from the given choices directly.','\nGive the reasoning process for the above problem,then answer with the option\'s letter from the given choices directly.')
        new_datas.append(data)
    save_filepath = filepath.replace('.json','_reasoning.json')
    save_loads_json(new_datas,save_filepath)
    return new_datas

def change_fomc(filepath):
    datas = read_json_lines(file_path=filepath)
    new_datas = []
    for data in tqdm(datas):
        data['text'] = data['text'].replace('\nWhat is the monetary policy stance for the following text?Answer with the option\'s letter from the given choices directly.','\nGive your reasoning about what is the monetary policy stance for the above sentence then answer with the option\'s letter from the given choices directly.')
        new_datas.append(data)
    save_filepath = filepath.replace('.json','_reasoning.json')
    save_loads_json(new_datas,save_filepath)
    return new_datas

def change_numglue(filepath):
    datas = read_json_lines(file_path=filepath)
    new_datas = []
    for data in tqdm(datas):
        data['text'] = data['text'].replace('\nSolve the above math problem.','\nSolve the following math problem and give your reasoning,then give the answer.')
        new_datas.append(data)
    save_filepath = filepath.replace('.json','_reasoning.json')
    save_loads_json(new_datas,save_filepath)
    return new_datas
def reverse_infer_use(filename):
    datas = read_json_lines(filename)
    prompts = []
    reverse_prompts = []
    reverse_datas = []
    for data in datas:
        text = data['text']
        prompt = text.split("\n")[-1]
        prompts.append(prompt)
        answer_prompt = prompt.split(",then")[-1].lower().replace("first","")
        cot_prompt = prompt.split(",then")[0].lower().replace("first","")
        reverse_prompt = f"First {answer_prompt},then {cot_prompt}.".replace(".,",",")
        reverse_prompts.append(reverse_prompt)
        text = text.replace(prompt,reverse_prompt)
        data['text'] = text
        reverse_datas.append(data)


    reverse_prompts = list(set(reverse_prompts))
    subject = filename.split('/')[-2]
    ori_filepath = "/public/home/houzhiyan/llava/llava_datasets/infer_answers/reverse"
    os.makedirs(ori_filepath,exist_ok=True)
    reverse_filename = os.path.join(ori_filepath,f"{subject}.json")
    save_loads_json(reverse_datas,reverse_filename)
    return reverse_prompts



if __name__ == "__main__":

    ori_filepath = "/public/home/houzhiyan/llava/llava_datasets/infer_answers"
    prompts = []
    for filename in tqdm(glob.glob(f"{ori_filepath}/**/**infer_use_reasoning.json",recursive=True)):
        prompts += reverse_infer_use(filename)

    with open("/public/home/houzhiyan/llava/llava_datasets/infer_answers/prompts.json","w") as f:
        json.dump(prompts,f,indent=4)
    