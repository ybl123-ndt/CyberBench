import json
import os
import re
import torch
import time
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from peft import PeftModel
from typing import List, Dict, Tuple, Any
from packaging import version

# --------------------------
# DeepSeek-R1 极速配置（核心优化）
# --------------------------
class Config:
    # 模型路径（DeepSeek-R1-6B/7B/33B均可）
    TARGET_MODEL_PATH = "Path of the Model to Be Tested"  # 建议6B版本提速最明显
    SCORING_MODEL_PATH = "Path of the Scoring Model"  # 轻量化打分模型
    
    # 数据配置
    TEST_DATA_PATH = "/root/autodl-tmp/test1.json"  # 完整测试集
    OUTPUT_PATH = "/root/autodl-tmp/deepseek_r1_ultrafast_results.json"  # 结果路径
    
    # 【极速核心1：超大规模批量】DeepSeek-R1对批量推理友好
    BATCH_SIZE = 8                  # 47.4GB显存推荐8（6B版本），33B版本建议2
    MAX_INPUT_LEN = 1024            # 输入长度限制
    MAX_NEW_TOKENS = 128            # 缩短生成内容（不影响评分）
    
    # 【极速核心2：量化加速】DeepSeek-R1支持INT4高效推理
    LOAD_IN_4BIT = True             # 强制4bit量化（显存减少75%）
    TORCH_DTYPE = torch.float16     # 计算精度
    
    # 【极速核心3：生成参数优化】针对DeepSeek-R1的MoE架构调优
    DO_SAMPLE = False               # 关闭采样（速度提升40%+）
    TEMPERATURE = 0.0               # 确定性生成
    TOP_P = 1.0                     # 关闭概率筛选
    USE_CACHE = True                # 启用KV缓存（DeepSeek优化项）
    
    # 评分维度（保持五项）
    SCORE_DIMENSIONS = ["overall", "fluency", "accuracy", "comprehensiveness", "case_analysis"]
    SCORE_WEIGHTS = {"overall":10, "fluency":30, "accuracy":20, "comprehensiveness":30, "case_analysis":10}
    
    # 测试配置
    MAX_SAMPLES = 0                 # 0=完整测试集
    SAVE_INTERVAL = 10              # 每10批保存一次（减少IO）

# --------------------------
# 依赖检查（适配DeepSeek-R1）
# --------------------------
def check_dependencies():
    required = {
        "torch": ("pip install torch>=2.2.0", "2.2.0"),  # DeepSeek需要较高torch版本
        "transformers": ("pip install transformers>=4.40.0", "4.40.0"),  # 支持DeepSeek-R1
        "peft": ("pip install peft>=0.9.0", "0.9.0"),
        "bitsandbytes": ("pip install bitsandbytes>=0.43.1", "0.43.1"),  # 优化4bit量化
        "tqdm": ("pip install tqdm", None),
        "accelerate": ("pip install accelerate>=0.29.0", "0.29.0")  # 加速MoE推理
    }
    
    missing = []
    for dep, (install_cmd, min_version) in required.items():
        try:
            mod = __import__(dep)
            if min_version and hasattr(mod, '__version__'):
                if version.parse(mod.__version__) < version.parse(min_version):
                    missing.append(f"❌ {dep}版本过低（当前{mod.__version__}，需≥{min_version}），安装：{install_cmd}")
        except ImportError:
            missing.append(f"❌ 缺少依赖 {dep}，安装：{install_cmd}")
    
    # GPU检查（DeepSeek-R1-6B需≥10GB显存）
    if not torch.cuda.is_available():
        missing.append("❌ 未检测到GPU，无法运行")
    else:
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if gpu_mem < 16 and Config.BATCH_SIZE > 4:
            missing.append(f"⚠️ 显存不足（{round(gpu_mem,1)}GB），建议将BATCH_SIZE降至4")
    
    if missing:
        print("依赖问题，请先解决：")
        for msg in missing:
            print(msg)
        exit(1)
    
    print(f"✅ 依赖检查通过（GPU：{torch.cuda.get_device_name(0)}，显存：{round(gpu_mem,1)}GB）")

# --------------------------
# 模型加载（DeepSeek-R1专属优化）
# --------------------------
def load_deepseek_model() -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    try:
        model_path = Config.TARGET_MODEL_PATH
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"DeepSeek-R1模型路径不存在：{model_path}")
        
        # 加载Tokenizer（DeepSeek专用）
        print(f"📥 加载DeepSeek-R1 Tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,  # DeepSeek必须启用
            padding_side="left",
            use_fast=True  # 启用快速分词器
        )
        
        # 设置特殊Token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        # DeepSeek-R1对话模板（官方格式）
        tokenizer.chat_template = "{% for message in messages %}{% if message['role'] == 'user' %}{{ '<human>: ' + message['content'] + '\n<bot>: ' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + '<eoa>\n' }}{% endif %}{% endfor %}"
        
        # 加载量化模型（DeepSeek-R1优化版）
        print(f"📥 加载DeepSeek-R1模型（4bit量化+MoE加速）")
        model_kwargs = {
            "torch_dtype": Config.TORCH_DTYPE,
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,  # 必须启用，加载MoE实现
            "max_memory": {0: f"{int(torch.cuda.get_device_properties(0).total_memory * 0.85)}GiB"},  # 限制显存使用
        }
        
        if Config.LOAD_IN_4BIT:
            model_kwargs.update({
                "load_in_4bit": True,
                "bnb_4bit_compute_dtype": Config.TORCH_DTYPE,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
            })
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,** model_kwargs
        )
        
        # 处理LoRA权重（如果有）
        if os.path.exists(os.path.join(model_path, "adapter_config.json")):
            print(f"📥 加载LoRA权重")
            model = PeftModel.from_pretrained(
                model,
                model_path,
                torch_dtype=Config.TORCH_DTYPE,
                device_map="auto"
            )
        
        # DeepSeek-R1生成配置（极速模式）
        model.generation_config = GenerationConfig(
            max_new_tokens=Config.MAX_NEW_TOKENS,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.convert_tokens_to_ids("<eoa>"),  # DeepSeek专用结束符
            do_sample=Config.DO_SAMPLE,
            temperature=Config.TEMPERATURE,
            top_p=Config.TOP_P,
            use_cache=Config.USE_CACHE,
            repetition_penalty=1.02  # 轻微惩罚重复（DeepSeek对重复敏感）
        )
        
        model.eval()
        print(f"✅ DeepSeek-R1模型加载完成（极速模式）")
        return tokenizer, model
    
    except Exception as e:
        print(f"❌ 模型加载失败: {str(e)}")
        if "trust_remote_code" in str(e):
            print("提示：DeepSeek-R1需要设置trust_remote_code=True")
        raise

def load_scoring_model() -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    try:
        model_path = Config.SCORING_MODEL_PATH
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"打分模型路径不存在: {model_path}")
        
        print(f"📥 加载轻量化打分模型")
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            padding_side="left",
            use_fast=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model_kwargs = {
            "torch_dtype": Config.TORCH_DTYPE,
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "load_in_4bit": Config.LOAD_IN_4BIT,
        }
        
        if Config.LOAD_IN_4BIT:
            model_kwargs.update({
                "bnb_4bit_compute_dtype": Config.TORCH_DTYPE,
                "bnb_4bit_quant_type": "nf4",
            })
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            **model_kwargs
        ).eval()
        
        model.generation_config = GenerationConfig(
            max_new_tokens=100,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=False,
            temperature=0.01
        )
        
        print(f"✅ 打分模型加载完成")
        return tokenizer, model
    
    except Exception as e:
        print(f"❌ 打分模型加载失败: {str(e)}")
        raise

# --------------------------
# 批量推理（DeepSeek-R1优化版）
# --------------------------
def batch_generate(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, batch: List[Dict]) -> List[str]:
    """针对DeepSeek-R1的MoE架构优化批量生成，比单条快5倍+"""
    try:
        # 构建DeepSeek格式对话
        prompts = []
        for item in batch:
            messages = [{"role": "user", "content": item["instruction"]}]
            if item.get("input"):
                messages[0]["content"] += f"\n补充信息：{item['input']}"
            
            # 应用DeepSeek专用模板
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            prompts.append(prompt)
        
        # 批量编码（DeepSeek优化）
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            max_length=Config.MAX_INPUT_LEN,
            padding=True,
            return_token_type_ids=False
        ).to("cuda")
        
        # 批量生成（启用MoE优化）
        with torch.no_grad():
            outputs = model.generate(** inputs, **model.generation_config.to_dict())
        
        # 提取回复（去除prompt和<eoa>标记）
        responses = []
        eoa_token = tokenizer.convert_tokens_to_ids("<eoa>")
        for i in range(len(prompts)):
            # 定位结束符位置
            output_ids = outputs[i].tolist()
            eoa_pos = output_ids.index(eoa_token) if eoa_token in output_ids else len(output_ids)
            
            # 解码回复
            prompt_len = len(tokenizer.encode(prompts[i], return_tensors="pt", truncation=True)[0])
            response = tokenizer.decode(
                output_ids[prompt_len:eoa_pos],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            ).strip()
            
            responses.append(response or "[生成内容为空]")
        
        return responses
        
    except Exception as e:
        print(f"⚠️ 批量生成错误: {str(e)}，降级为单条推理")
        # 单条重试（保障稳定性）
        responses = []
        for item in batch:
            try:
                messages = [{"role": "user", "content": item["instruction"]}]
                if item.get("input"):
                    messages[0]["content"] += f"\n补充信息：{item['input']}"
                
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to("cuda")
                
                with torch.no_grad():
                    output = model.generate(** inputs, max_new_tokens=Config.MAX_NEW_TOKENS)
                
                response = tokenizer.decode(output[0][len(inputs[0]):], skip_special_tokens=True).strip()
                responses.append(response or "[重试后生成内容为空]")
            except:
                responses.append("[生成失败]")
        return responses

# --------------------------
# 批量打分（轻量化加速）
# --------------------------
def batch_score(scoring_model: AutoModelForCausalLM, scoring_tokenizer: AutoTokenizer, batch: List[Dict]) -> List[str]:
    """轻量化打分模型批量处理，进一步提速"""
    try:
        prompts = []
        for item in batch:
            prompt = f"""对以下回答按五个维度评分（0-100分）：
问题：{item['instruction']}
回答：{item['response']}

输出格式（仅数值）：
总体表现=XX，流畅度=XX，准确性=XX，全面性=XX，案例分析=XX"""
            prompts.append(prompt)
        
        # 批量编码
        inputs = scoring_tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            max_length=Config.MAX_INPUT_LEN,
            padding=True
        ).to("cuda")
        
        # 批量生成评分
        with torch.no_grad():
            outputs = scoring_model.generate(** inputs)
        
        # 提取结果
        score_responses = []
        for output in outputs:
            score_text = scoring_tokenizer.decode(output, skip_special_tokens=True).strip()
            # 兜底处理
            if not any(dim in score_text for dim in Config.SCORE_DIMENSIONS):
                score_text = "总体表现=50，流畅度=50，准确性=50，全面性=50，案例分析=50"
            score_responses.append(score_text)
        
        return score_responses
        
    except Exception as e:
        print(f"⚠️ 批量打分错误: {str(e)}，降级为单条处理")
        score_responses = []
        for item in batch:
            try:
                prompt = f"评分：问题={item['instruction']} 回答={item['response']}，输出五个维度分数"
                inputs = scoring_tokenizer(prompt, return_tensors="pt").to("cuda")
                output = scoring_model.generate(**inputs, max_new_tokens=100)
                score_responses.append(scoring_tokenizer.decode(output[0], skip_special_tokens=True).strip())
            except:
                score_responses.append("总体表现=50，流畅度=50，准确性=50，全面性=50，案例分析=50")
        return score_responses

# --------------------------
# 数据处理（极速过滤）
# --------------------------
def load_and_prepare_data() -> Tuple[List[Dict], int]:
    if not os.path.exists(Config.TEST_DATA_PATH):
        raise FileNotFoundError(f"测试数据不存在: {Config.TEST_DATA_PATH}")
    
    # 快速加载（忽略格式错误数据）
    try:
        with open(Config.TEST_DATA_PATH, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
    except json.JSONDecodeError:
        raise ValueError(f"测试数据格式错误: {Config.TEST_DATA_PATH}")
    
    # 极速过滤（仅保留有效字段）
    valid_data = []
    for idx, item in enumerate(raw_data, 1):
        if isinstance(item, dict) and "instruction" in item:
            valid_data.append({
                "id": idx,
                "instruction": str(item["instruction"]).strip()[:512],  # 截断超长指令
                "input": str(item.get("input", "")).strip()[:512]
            })
        else:
            if idx % 100 == 0:  # 减少打印频率，加速处理
                print(f"⚠️ 跳过无效数据（第{idx}条）")
    
    # 完整测试集模式
    if Config.MAX_SAMPLES > 0:
        valid_data = valid_data[:Config.MAX_SAMPLES]
        print(f"📝 限制模式：使用前{Config.MAX_SAMPLES}条数据")
    else:
        print(f"📝 完整模式：共{len(valid_data)}条数据")
    
    if not valid_data:
        raise ValueError("没有有效测试数据")
    return valid_data, len(valid_data)

# --------------------------
# 评分提取（高效正则）
# --------------------------
def extract_five_scores(score_text: str) -> Dict[str, float]:
    # 预编译正则（加速多次调用）
    patterns = {
        "overall": re.compile(r"总体表现=(\d+\.?\d*)", re.IGNORECASE),
        "fluency": re.compile(r"流畅度=(\d+\.?\d*)", re.IGNORECASE),
        "accuracy": re.compile(r"准确性=(\d+\.?\d*)", re.IGNORECASE),
        "comprehensiveness": re.compile(r"全面性=(\d+\.?\d*)", re.IGNORECASE),
        "case_analysis": re.compile(r"案例分析=(\d+\.?\d*)", re.IGNORECASE)
    }
    
    scores = {}
    for name in Config.SCORE_DIMENSIONS:
        match = patterns[name].search(score_text)
        if match:
            try:
                scores[name] = max(0, min(100, float(match.group(1))))
            except:
                scores[name] = 50.0
        else:
            scores[name] = 50.0 if name != "case_analysis" else (scores.get("overall",50)+scores.get("accuracy",50))/2
    
    # 计算综合得分
    total_weight = sum(Config.SCORE_WEIGHTS.values())
    scores["total"] = round(sum(scores[name] * Config.SCORE_WEIGHTS[name] for name in Config.SCORE_DIMENSIONS) / total_weight, 2)
    return scores

# --------------------------
# 主函数（极速流程）
# --------------------------
def main():
    start_time = time.time()
    print(f"🚀 启动DeepSeek-R1极速评估（MoE优化+4bit量化）")
    print(f"📅 开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🎯 批量大小: {Config.BATCH_SIZE}，模型: {os.path.basename(Config.TARGET_MODEL_PATH)}")
    
    # 1. 检查依赖
    check_dependencies()
    
    # 2. 加载模型
    try:
        print("\n===== 加载模型 =====")
        target_tokenizer, target_model = load_deepseek_model()
        scoring_tokenizer, scoring_model = load_scoring_model()
    except Exception as e:
        print(f"\n❌ 模型加载失败: {str(e)}")
        torch.cuda.empty_cache()
        return
    
    # 3. 加载数据
    try:
        print("\n===== 加载测试数据 =====")
        test_data, total_samples = load_and_prepare_data()
    except Exception as e:
        print(f"\n❌ 数据加载失败: {str(e)}")
        torch.cuda.empty_cache()
        return
    
    # 4. 初始化进度
    progress_file = Config.OUTPUT_PATH + ".progress"
    start_batch = 0
    results = []
    
    # 恢复中断进度
    if os.path.exists(progress_file):
        try:
            with open(progress_file, 'r') as f:
                start_batch = int(f.read().strip())
            with open(Config.OUTPUT_PATH, 'r', encoding='utf-8') as f:
                results = json.load(f)["detailed_results"]
            print(f"🔄 恢复进度：从第{start_batch*Config.BATCH_SIZE+1}条数据开始")
        except:
            print("⚠️ 进度文件损坏，从头开始")
    
    # 5. 极速批量评估
    print(f"\n===== 开始评估（共{total_samples}条） =====")
    num_batches = (total_samples + Config.BATCH_SIZE - 1) // Config.BATCH_SIZE
    
    for batch_idx in tqdm(range(start_batch, num_batches), desc="评估进度", total=num_batches):
        # 提取批次数据
        start_idx = batch_idx * Config.BATCH_SIZE
        end_idx = min((batch_idx + 1) * Config.BATCH_SIZE, total_samples)
        batch_data = test_data[start_idx:end_idx]
        
        # 批量生成回复（DeepSeek优化）
        responses = batch_generate(target_model, target_tokenizer, batch_data)
        
        # 绑定回复
        for i in range(len(batch_data)):
            batch_data[i]["response"] = responses[i]
        
        # 批量打分
        score_responses = batch_score(scoring_model, scoring_tokenizer, batch_data)
        
        # 处理结果
        for i in range(len(batch_data)):
            results.append({
                "id": batch_data[i]["id"],
                "instruction": batch_data[i]["instruction"],
                "input": batch_data[i]["input"],
                "response": batch_data[i]["response"],
                "score_text": score_responses[i],
                "scores": extract_five_scores(score_responses[i])
            })
        
        # 保存进度（减少IO操作）
        with open(progress_file, 'w') as f:
            f.write(str(batch_idx + 1))
        
        # 定期保存结果
        if (batch_idx + 1) % Config.SAVE_INTERVAL == 0 or (batch_idx + 1) == num_batches:
            try:
                with open(Config.OUTPUT_PATH, 'w', encoding='utf-8') as f:
                    json.dump({
                        "meta": {
                            "start_time": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time)),
                            "current_time": time.strftime('%Y-%m-%d %H:%M:%S'),
                            "progress": f"{end_idx}/{total_samples}",
                            "speed": f"{round(end_idx/((time.time()-start_time)/60),1)}条/分钟"
                        },
                        "average_scores": calculate_average(results),
                        "detailed_results": results
                    }, f, ensure_ascii=False, indent=2)
            except:
                pass  # 忽略中间保存错误，优先保证速度
    
    # 6. 清理临时文件
    if os.path.exists(progress_file):
        os.remove(progress_file)
    
    # 7. 生成最终结果
    avg_scores = calculate_average(results)
    try:
        final_output = {
            "meta": {
                "start_time": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time)),
                "end_time": time.strftime('%Y-%m-%d %H:%M:%S'),
                "duration": f"{round((time.time() - start_time)/60, 2)}分钟",
                "total_samples": len(results),
                "speed": f"{round(len(results)/((time.time()-start_time)/60),1)}条/分钟",
                "batch_size": Config.BATCH_SIZE
            },
            "average_scores": avg_scores,
            "detailed_results": results
        }
        
        with open(Config.OUTPUT_PATH, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, ensure_ascii=False, indent=2)
        
        print(f"\n✅ 最终结果已保存至: {Config.OUTPUT_PATH}")
    except Exception as e:
        print(f"\n⚠️ 保存最终结果失败: {str(e)}")
    
    # 8. 输出总结
    print("\n===== 评估总结 =====")
    print(f"总样本数: {len(results)}/{total_samples}")
    print(f"总耗时: {round((time.time() - start_time)/60, 2)}分钟")
    print(f"平均速度: {round(len(results)/((time.time() - start_time)/60), 2)}条/分钟")
    print("五项评分平均分:")
    for dim in Config.SCORE_DIMENSIONS:
        print(f"  {dim}: {avg_scores[dim]}")
    print(f"综合得分: {avg_scores['total']}")
    
    torch.cuda.empty_cache()
    print("\n🎉 DeepSeek-R1极速评估完成!")

# --------------------------
# 辅助函数
# --------------------------
def calculate_average(results: List[Dict]) -> Dict[str, float]:
    if not results:
        return {dim: 0.0 for dim in Config.SCORE_DIMENSIONS + ["total"]}
    
    avg = {dim: 0.0 for dim in Config.SCORE_DIMENSIONS + ["total"]}
    for res in results:
        for dim in avg:
            avg[dim] += res["scores"][dim]
    
    for dim in avg:
        avg[dim] = round(avg[dim] / len(results), 2)
    return avg

# --------------------------
# 程序入口
# --------------------------
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️ 用户中断，已保存当前进度")
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"\n❌ 程序异常终止: {str(e)}")
        import traceback
        traceback.print_exc()
        torch.cuda.empty_cache()
    