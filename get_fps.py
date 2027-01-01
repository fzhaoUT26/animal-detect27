import warnings
warnings.filterwarnings('ignore')
import argparse
import os
import time
import numpy as np
import torch
import torch.utils.data
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils.torch_utils import select_device
from ultralytics.nn.tasks import load_checkpoint

def get_weight_size(path):
    """获取模型文件大小"""
    if not os.path.exists(path):
        return "0.0"
    stats = os.stat(path)
    return f'{stats.st_size / 1024 / 1024:.1f}'

def get_memory_usage():
    """获取内存使用情况"""
    try:
        import psutil
        process = psutil.Process()
        memory_usage = process.memory_info().rss / 1024 / 1024  # MB
        return memory_usage
    except ImportError:
        return 0

def get_gpu_usage(device_id=0):
    """获取GPU使用情况"""
    try:
        import GPUtil
        gpus = GPUtil.getGPUs()
        if gpus and device_id < len(gpus):
            return gpus[device_id].memoryUsed
        return 0
    except:
        return 0

def benchmark_model(model, example_inputs, device, warmup=200, test_time=1000, batch_size=1):
    """基准测试函数"""
    # Warmup
    print('Beginning warmup...')
    for i in tqdm(range(warmup), desc='Warmup'):
        with torch.no_grad():
            model(example_inputs)
    
    # 清空GPU缓存（如果有）
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    
    # 测试延迟
    print('Beginning latency test...')
    time_arr = []
    
    for i in tqdm(range(test_time), desc='Testing latency'):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        
        with torch.no_grad():
            model(example_inputs)
        
        if device.type == 'cuda':
            torch.cuda.synchronize()
        end_time = time.perf_counter()
        time_arr.append(end_time - start_time)
    
    return time_arr

def print_results(weights, batch_size, time_arr, device, half=False):
    """打印结果"""
    time_arr = np.array(time_arr)
    
    # 计算统计信息
    mean_time = np.mean(time_arr)
    std_time = np.std(time_arr)
    min_time = np.min(time_arr)
    max_time = np.max(time_arr)
    p95_time = np.percentile(time_arr, 95)
    p99_time = np.percentile(time_arr, 99)
    
    infer_time_per_image = mean_time / batch_size
    fps = batch_size / mean_time
    
    print("\n" + "="*60)
    print("YOLO 性能测试结果")
    print("="*60)
    
    if weights.endswith('.pt'):
        print(f"模型文件: {os.path.basename(weights)}")
    else:
        print(f"模型配置: {os.path.basename(weights)}")
    
    print(f"模型大小: {get_weight_size(weights)} MB")
    print(f"设备: {device}")
    print(f"批次大小: {batch_size}")
    print(f"半精度: {half}")
    print(f"测试次数: {len(time_arr)}")
    print("-"*60)
    print(f"平均延迟: {mean_time*1000:.2f} ms ± {std_time*1000:.2f} ms")
    print(f"每张图片推理时间: {infer_time_per_image*1000:.2f} ms")
    print(f"FPS: {fps:.2f}")
    print(f"最小延迟: {min_time*1000:.2f} ms")
    print(f"最大延迟: {max_time*1000:.2f} ms")
    print(f"P95延迟: {p95_time*1000:.2f} ms")
    print(f"P99延迟: {p99_time*1000:.2f} ms")
    print("="*60)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLO模型速度测试工具')
    parser.add_argument('--weights', type=str, default='runs/train/exp/weights/best.pt', help='模型权重路径')
    parser.add_argument('--batch', type=int, default=1, help='批次大小')
    parser.add_argument('--imgs', nargs='+', type=int, default=[640, 640], help='输入图片尺寸 [height, width]')
    parser.add_argument('--device', default='', help='设备: 0 或 0,1,2,3 或 cpu')
    parser.add_argument('--warmup', default=200, type=int, help='预热迭代次数')
    parser.add_argument('--testtime', default=1000, type=int, help='测试迭代次数')
    parser.add_argument('--half', action='store_true', default=False, help='启用FP16半精度模式')
    parser.add_argument('--fuse', action='store_true', default=True, help='是否融合模型')
    opt = parser.parse_args()
    
    # 选择设备 - 修复 select_device 参数问题
    try:
        # 新版本调用方式
        device = select_device(opt.device)
    except TypeError:
        # 旧版本调用方式
        device = select_device(opt.device, batch=opt.batch)
    
    print(f"使用设备: {device}")
    
    # 记录初始内存使用
    initial_memory = get_memory_usage()
    initial_gpu_memory = get_gpu_usage(0) if device.type == 'cuda' else 0
    
    # 加载模型
    weights = opt.weights
    try:
        if weights.endswith('.pt'):
            # 使用 load_checkpoint 函数
            model, _ = load_checkpoint(weights, device=device, fuse=opt.fuse)
            print(f'成功加载权重: {weights}')
        else:
            # 对于 YAML 文件，使用 YOLO 类
            model = YOLO(weights).model
            if opt.fuse and hasattr(model, 'fuse'):
                model.fuse()
            print(f'成功加载YOLO模型: {weights}')
    except Exception as e:
        print(f"模型加载失败: {e}")
        # 尝试使用旧的方法
        try:
            from ultralytics.nn.tasks import attempt_load_weights
            model = attempt_load_weights(weights, device=device, fuse=opt.fuse)
            print(f'使用旧版方法成功加载权重: {weights}')
        except:
            print("所有加载方法都失败了")
            exit(1)
    
    # 移动到设备并设置模式
    model = model.to(device)
    model.eval()  # 设置为评估模式
    
    # 准备输入数据
    example_inputs = torch.randn((opt.batch, 3, *opt.imgs)).to(device)
    
    if opt.half:
        model = model.half()
        example_inputs = example_inputs.half()
        print("启用FP16半精度模式")
    
    # 运行基准测试
    time_arr = benchmark_model(
        model, 
        example_inputs, 
        device, 
        warmup=opt.warmup, 
        test_time=opt.testtime, 
        batch_size=opt.batch
    )
    
    # 记录最终内存使用
    final_memory = get_memory_usage()
    final_gpu_memory = get_gpu_usage(0) if device.type == 'cuda' else 0
    
    # 打印结果
    print_results(opt.weights, opt.batch, time_arr, device, opt.half)
    
    # 打印内存使用信息
    print(f"\n内存使用: {final_memory - initial_memory:.1f} MB (增加量)")
    if device.type == 'cuda':
        print(f"GPU内存使用: {final_gpu_memory - initial_gpu_memory:.1f} MB (增加量)")