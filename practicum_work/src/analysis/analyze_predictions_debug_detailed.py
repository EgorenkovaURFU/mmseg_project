import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

import torch
from mmseg.apis import init_model, inference_model
from mmseg.utils import register_all_modules

def setup_model(config_path, checkpoint_path):
    """Инициализация модели"""
    register_all_modules(init_default_scope=True)
    print(f"📥 Загрузка модели из: {checkpoint_path}")
    model = init_model(config_path, checkpoint_path, device='cuda:0')
    print(f"✅ Модель загружена. Режим: {'eval' if not model.training else 'train'}")
    return model

def analyze_predictions(config_path, checkpoint_path, data_root, output_dir, task_name):
    """Анализ предсказаний с подробной отладкой"""
    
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
    
    # Статистика по предсказаниям
    class_stats = {0: 0, 1: 0, 2: 0}
    dice_scores_all = []
    
    # Сохраняем первое изображение для визуализации
    first_img = True
    
    for i, img_file in enumerate(img_files[:20]):  # Анализируем первые 20 для отладки
        print(f"\n🔄 Обработка {i+1}/20: {img_file}")
        
        img_path = os.path.join(img_dir, img_file)
        mask_file = img_file.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(mask_dir, mask_file)
        
        if not os.path.exists(mask_path):
            print(f"  ⚠️ Маска не найдена: {mask_path}")
            continue
        
        # Инференс
        result = inference_model(model, img_path)
        pred_mask = result.pred_sem_seg.data[0].cpu().numpy()
        
        # Загружаем истинную маску
        true_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # Статистика по предсказанию
        unique_pred, counts_pred = np.unique(pred_mask, return_counts=True)
        unique_true, counts_true = np.unique(true_mask, return_counts=True)
        
        print(f"  📊 Уникальные классы в предсказании: {dict(zip(unique_pred, counts_pred))}")
        print(f"  📊 Уникальные классы в истине: {dict(zip(unique_true, counts_true))}")
        
        # Обновляем статистику
        for cls in unique_pred:
            class_stats[cls] += 1
        
        # Считаем Dice для каждого класса
        dice_scores = []
        for class_id in [1, 2]:
            pred_class = (pred_mask == class_id).astype(np.uint8)
            true_class = (true_mask == class_id).astype(np.uint8)
            
            intersection = np.logical_and(pred_class, true_class).sum()
            pred_sum = pred_class.sum()
            true_sum = true_class.sum()
            
            print(f"    Класс {class_id}: pred_sum={pred_sum}, true_sum={true_sum}, intersection={intersection}")
            
            if pred_sum + true_sum == 0:
                dice = 0.0
            else:
                dice = 2 * intersection / (pred_sum + true_sum + 1e-6)
            
            dice_scores.append(dice)
        
        avg_dice = np.mean(dice_scores)
        dice_scores_all.append(avg_dice)
        print(f"  📊 Средний Dice для классов 1 и 2: {avg_dice:.4f}")
        
        # Сохраняем первое изображение для визуальной проверки
        if first_img:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Оригинал
            img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            axes[0].imshow(img)
            axes[0].set_title('Input Image')
            axes[0].axis('off')
            
            # Истинная маска
            im1 = axes[1].imshow(true_mask, cmap='tab10', vmin=0, vmax=2)
            axes[1].set_title('Ground Truth')
            axes[1].axis('off')
            
            # Предсказание
            im2 = axes[2].imshow(pred_mask, cmap='tab10', vmin=0, vmax=2)
            axes[2].set_title('Prediction')
            axes[2].axis('off')
            
            plt.colorbar(im1, ax=axes[1], ticks=[0, 1, 2])
            plt.colorbar(im2, ax=axes[2], ticks=[0, 1, 2])
            
            plt.tight_layout()
            debug_path = os.path.join(output_dir, f'{task_name}_debug_first.png')
            plt.savefig(debug_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  📸 Отладочное изображение сохранено: {debug_path}")
            first_img = False
    
    print(f"\n📊 Статистика по классам (в скольких изображениях встречаются):")
    print(f"   Класс 0 (фон): {class_stats[0]}/20")
    print(f"   Класс 1: {class_stats[1]}/20")
    print(f"   Класс 2: {class_stats[2]}/20")
    
    if dice_scores_all:
        print(f"\n📊 Средний Dice по 20 изображениям: {np.mean(dice_scores_all):.4f}")
        print(f"   Медианный Dice: {np.median(dice_scores_all):.4f}")
        print(f"   Min Dice: {np.min(dice_scores_all):.4f}")
        print(f"   Max Dice: {np.max(dice_scores_all):.4f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data-root', type=str, 
                       default='C:/Users/tatya/Documents/mmseg_project_work/practicum_work/src/data')
    parser.add_argument('--output-dir', type=str, default='./analysis_results')
    parser.add_argument('--task-name', type=str, required=True)
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    analyze_predictions(
        args.config,
        args.checkpoint,
        args.data_root,
        args.output_dir,
        args.task_name
    )

if __name__ == '__main__':
    main()

    