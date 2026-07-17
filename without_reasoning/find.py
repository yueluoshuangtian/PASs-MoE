import json
import shutil
from tqdm import tqdm
import glob

def load_jsonl_datas(jsonl_filepath):
    # 用于存储解析后的 JSON 对象
    datas = []
    
    # 逐行读取并解析 JSON Lines 文件
    with open(jsonl_filepath, 'r') as f:
        for line in f:
            # 去掉前后空白字符
            line = line.strip()
            if line:  # 确保行不为空
                try:
                    # 解析 JSON 对象并添加到列表中
                    data = json.loads(line)
                    datas.append(data)
                except json.JSONDecodeError as e:
                    print(f"Error decoding JSON on line: {line}")
                    print(e)
    return datas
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

def remove_folder(filepath):
    for file in glob.glob(f'{filepath}/*/predictions'):
        shutil.rmtree(file)
    for file in glob.glob(f'{filepath}/*/evaluations'):
        shutil.rmtree(file)
        
if __name__ == '__main__':
    remove_folder('/home/houzhiyan/CLMM/without_reasoning/llava-v1.5-7b/order1/replay_fixed_same_0.1')
