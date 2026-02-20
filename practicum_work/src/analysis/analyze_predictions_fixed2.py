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
    """Инициализация модели с игнорированием несоответствий"""
    register_all_modules(init_default_scope=True)
    print(f"📥 Загрузка модели из: {checkpoint_path}")
    
    # Загружаем конфиг
    from mmengine.config import Config
    cfg = Config.fromfile(config_path)
    
    # Используем штатную функцию init_model
    model = init_model(config_path, checkpoint_path, device='cuda:0')
    
    print(f"✅ Модель загружена. Режим: {'eval' if not model.training else 'train'}")
    return model

def calculate_dice(pred_mask, true_mask, class_id):
    """Расчёт Dice score для конкретного класса"""
    pred_class = (pred_mask == class_id).astype(np.uint8)
    true_class = (true_mask == class_id).astype(np.uint8)
    
    intersection = np.logical_and(pred_class, true_class).sum()
    pred_sum = pred_class.sum()
    true_sum = true_class.sum()
    
    if pred_sum + true_sum == 0:
        return 0.0
    return 2 * intersection / (pred_sum + true_sum + 1e-6)

def analyze_predictions(config_path, checkpoint_path, data_root, output_dir, task_name):
    """Анализ предсказаний и сохранение лучших/худших примеров"""
    
    print(f"\n🔍 Анализ {task_name}")
    print("="*50)
    
    # Загружаем модель
    model = setup_model(config_path, checkpoint_path)
    
    # Пути к данным
    img_dir = os.path.join(data_root, 'img/val')
    mask_dir = os.path.join(data_root, 'labels/val')
    
    # Проверяем существование папок
    if not os.path.exists(img_dir):
        print(f"❌ Папка не найдена: {img_dir}")
        return None
    
    # Получаем список файлов
    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
    print(f"📸 Найдено {len(img_files)} изображений для анализа")
    
    if len(img_files) == 0:
        print("❌ Нет изображений для анализа")
        return None
    
    results = []
    
    for i, img_file in enumerate(img_files):
        print(f"\r🔄 Обработка {i+1}/{len(img_files)}", end="")
        
        # Загружаем изображение и маску
        img_path = os.path.join(img_dir, img_file)
        mask_file = img_file.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(mask_dir, mask_file)
        
        # Проверяем существование маски
        if not os.path.exists(mask_path):
            print(f"\n⚠️ Маска не найдена: {mask_path}")
            continue
        
        try:
            # Инференс
            result = inference_model(model, img_path)
            pred_mask = result.pred_sem_seg.data[0].cpu().numpy()
            
            # Загружаем истинную маску
            true_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if true_mask is None:
                print(f"\n⚠️ Не удалось загрузить маску: {mask_path}")
                continue
            
            # Проверяем размеры
            if pred_mask.shape != true_mask.shape:
                print(f"\n⚠️ Несовпадение размеров: {img_file}")
                continue
            
            # Считаем Dice для каждого класса
            dice_scores = []
            for class_id in [1, 2]:  # Только классы объектов
                dice = calculate_dice(pred_mask, true_mask, class_id)
                dice_scores.append(dice)
            
            avg_dice = np.mean(dice_scores)
            results.append((img_file, avg_dice, pred_mask, true_mask, dice_scores[0], dice_scores[1]))
            
        except Exception as e:
            print(f"\n❌ Ошибка при обработке {img_file}: {e}")
            continue
    
    print("\n")
    
    if len(results) == 0:
        print("❌ Нет успешно обработанных изображений")
        return None
    
    # Сортируем по среднему Dice
    results.sort(key=lambda x: x[1], reverse=True)
    
    # Создаём папку для результатов
    task_output_dir = os.path.join(output_dir, task_name)
    os.makedirs(task_output_dir, exist_ok=True)
    
    # Сохраняем лучшие 5 примеров
    print("📸 Сохраняем лучшие примеры...")
    for i in range(min(5, len(results))):
        img_file, avg_dice, pred_mask, true_mask, dice1, dice2 = results[i]
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Оригинал
        img_path = os.path.join(img_dir, img_file)
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        axes[0].imshow(img)
        axes[0].set_title(f'Input Image', fontsize=12)
        axes[0].axis('off')
        
        # Истинная маска
        axes[1].imshow(true_mask, cmap='tab10', vmin=0, vmax=2)
        axes[1].set_title(f'Ground Truth', fontsize=12)
        axes[1].axis('off')
        
        # Предсказание
        axes[2].imshow(pred_mask, cmap='tab10', vmin=0, vmax=2)
        axes[2].set_title(f'Prediction (Dice: {avg_dice:.3f})\nClass1: {dice1:.3f}, Class2: {dice2:.3f}', fontsize=10)
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(task_output_dir, f'best_{i+1}_{Path(img_file).stem}.png'), 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    # Сохраняем худшие 5 примеров
    print("📸 Сохраняем худшие примеры...")
    for i in range(min(5, len(results))):
        idx = -(i+1)
        img_file, avg_dice, pred_mask, true_mask, dice1, dice2 = results[idx]
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Оригинал
        img_path = os.path.join(img_dir, img_file)
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        axes[0].imshow(img)
        axes[0].set_title(f'Input Image', fontsize=12)
        axes[0].axis('off')
        
        # Истинная маска
        axes[1].imshow(true_mask, cmap='tab10', vmin=0, vmax=2)
        axes[1].set_title(f'Ground Truth', fontsize=12)
        axes[1].axis('off')
        
        # Предсказание
        axes[2].imshow(pred_mask, cmap='tab10', vmin=0, vmax=2)
        axes[2].set_title(f'Prediction (Dice: {avg_dice:.3f})\nClass1: {dice1:.3f}, Class2: {dice2:.3f}', fontsize=10)
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(task_output_dir, f'worst_{i+1}_{Path(img_file).stem}.png'), 
                   dpi=150, bbox_inches='tight')
        plt.close()
    
    # Статистика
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

    