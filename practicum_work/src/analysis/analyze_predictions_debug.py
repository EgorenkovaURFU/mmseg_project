import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import cv2
import glob
from pathlib import Path

import torch
from mmseg.apis import init_model, inference_model
from mmseg.utils import register_all_modules
from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset

def setup_model(config_path, checkpoint_path):
    """Инициализация модели с отладкой"""
    register_all_modules(init_default_scope=True)
    print(f"📥 Загрузка модели из: {checkpoint_path}")
    model = init_model(config_path, checkpoint_path, device='cuda:0')
    
    # Проверка, что модель в режиме eval
    model.eval()
    print(f"✅ Модель загружена. Режим: {'eval' if not model.training else 'train'}")
    
    return model

def calculate_dice(pred_mask, true_mask, class_id):
    """Расчёт Dice score для конкретного класса"""
    pred_class = (pred_mask == class_id).astype(np.uint8)
    true_class = (true_mask == class_id).astype(np.uint8)
    
    intersection = np.logical_and(pred_class, true_class).sum()
    pred_sum = pred_class.sum()
    true_sum = true_class.sum()
    
    print(f"    Класс {class_id}: pred_sum={pred_sum}, true_sum={true_sum}, intersection={intersection}")
    
    if pred_sum + true_sum == 0:
        return 0.0
    return 2 * intersection / (pred_sum + true_sum + 1e-6)

def analyze_predictions(config_path, checkpoint_path, data_root, output_dir, task_name):
    """Анализ предсказаний с отладкой"""
    
    print(f"\n🔍 Анализ {task_name}")
    print("="*50)
    
    # Загружаем модель
    model = setup_model(config_path, checkpoint_path)
    
    # Пути к данным
    img_dir = os.path.join(data_root, 'img/val')
    mask_dir = os.path.join(data_root, 'labels/val')
    
    # Получаем список файлов
    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
    print(f"📸 Найдено {len(img_files)} изображений для анализа")
    
    if len(img_files) == 0:
        print("❌ Нет изображений для анализа")
        return None
    
    results = []
    class_distribution = {1: 0, 2: 0}  # Счётчик наличия классов
    
    for i, img_file in enumerate(img_files[:10]):  # Ограничим 10 для отладки
        print(f"\n🔄 Обработка {i+1}/10: {img_file}")
        
        # Загружаем изображение и маску
        img_path = os.path.join(img_dir, img_file)
        mask_file = img_file.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(mask_dir, mask_file)
        
        # Инференс
        result = inference_model(model, img_path)
        pred_mask = result.pred_sem_seg.data[0].cpu().numpy()
        
        # Загружаем истинную маску
        true_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if true_mask is None:
            print(f"⚠️ Не удалось загрузить маску: {mask_path}")
            continue
        
        # Анализ предсказания
        unique_pred, counts_pred = np.unique(pred_mask, return_counts=True)
        unique_true, counts_true = np.unique(true_mask, return_counts=True)
        
        print(f"   Уникальные классы в предсказании: {dict(zip(unique_pred, counts_pred))}")
        print(f"   Уникальные классы в истине: {dict(zip(unique_true, counts_true))}")
        
        # Считаем Dice для каждого класса
        dice_scores = []
        for class_id in [1, 2]:
            dice = calculate_dice(pred_mask, true_mask, class_id)
            dice_scores.append(dice)
            if class_id in unique_true:
                class_distribution[class_id] += 1
        
        avg_dice = np.mean(dice_scores)
        results.append((img_file, avg_dice, pred_mask, true_mask, dice_scores[0], dice_scores[1]))
        
        # Сохраняем первое изображение для визуальной проверки
        if i == 0:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Оригинал
            img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            axes[0].imshow(img)
            axes[0].set_title('Input Image')
            axes[0].axis('off')
            
            # Истинная маска
            axes[1].imshow(true_mask, cmap='tab10', vmin=0, vmax=2)
            axes[1].set_title('Ground Truth')
            axes[1].axis('off')
            
            # Предсказание
            axes[2].imshow(pred_mask, cmap='tab10', vmin=0, vmax=2)
            axes[2].set_title('Prediction')
            axes[2].axis('off')
            
            plt.tight_layout()
            debug_path = os.path.join(output_dir, f'debug_{task_name}_first.png')
            plt.savefig(debug_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"📸 Отладочное изображение сохранено: {debug_path}")
    
    print(f"\n📊 Статистика по классам в валидации:")
    print(f"   Класс 1 присутствует в {class_distribution[1]}/10 изображениях")
    print(f"   Класс 2 присутствует в {class_distribution[2]}/10 изображениях")
    
    if len(results) == 0:
        print("❌ Нет результатов для анализа")
        return None
    
    # Сортируем по среднему Dice
    results.sort(key=lambda x: x[1], reverse=True)
    
    all_dices = [r[1] for r in results]
    print(f"\n📊 Статистика для {task_name}:")
    print(f"   Всего обработано: {len(results)} изображений")
    print(f"   Средний Dice: {np.mean(all_dices):.3f}")
    print(f"   Медианный Dice: {np.median(all_dices):.3f}")
    print(f"   Min Dice: {np.min(all_dices):.3f}")
    print(f"   Max Dice: {np.max(all_dices):.3f}")
    print(f"   Std Dice: {np.std(all_dices):.3f}")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Анализ предсказаний моделей')
    parser.add_argument('--config', type=str, required=True, help='Путь к конфигу')
    parser.add_argument('--checkpoint', type=str, required=True, help='Путь к чекпоинту')
    parser.add_argument('--data-root', type=str, 
                       default='C:/Users/tatya/Documents/mmseg_project_work/practicum_work/src/data',
                       help='Путь к данным')
    parser.add_argument('--output-dir', type=str, default='./analysis_results',
                       help='Директория для сохранения результатов')
    parser.add_argument('--task-name', type=str, required=True,
                       help='Название эксперимента')
    
    args = parser.parse_args()
    
    analyze_predictions(
        args.config,
        args.checkpoint,
        args.data_root,
        args.output_dir,
        args.task_name
    )

if __name__ == '__main__':
    main()