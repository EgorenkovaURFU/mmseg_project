# Проект по семантической сегментации

**Цель:** Достичь mDice > 0.75 на тестовом датасете  
**Датасет:** 200 тренировочных, 120 валидационных изображений  
**Классы:** 3 (фон, класс1, класс2)

## Этап 1. Исследовательский анализ (EDA)

### Анализ качества данных

В ходе первичного анализа данных было выяснено, что названия масок соответствует имерам фотографий. 

### EDA

Был проведён исследовательский анализ данных с использованием скрипта `practicum_work/src/analysis/EDA.ipynb`.

**Ключевые статистики:**
- Размер всех изображений: 256×256 пикселей
- Количество классов: 3 (0 — фон, 1 — класс1, 2 — класс2)
- Распределение классов (в пикселях):
  - Класс 0 (фон): ~7 млн пикселей (доминирует)
  - Класс 1: ~515 тыс. пикселей
  - Класс 2: ~329 тыс. пикселей
- Дисбаланс классов: класс1 занимает ~6.8% от площади фона, класс2 — ~4.7%

**Визуализация распределения классов:**
![Распределение классов](practicum_work/src/analysis/output.png)

**Примеры изображений и масок:**
![Пример данных](practicum_work/src/analysis/output1.png)
![Пример данных](practicum_work/src/analysis/output2.png)
![Пример данных](practicum_work/src/analysis/output3.png)

## Этап 2. Формирование первичных гипотез

### Стартовая гипотеза 1 (UNet + CrossEntropy)

**Описание гипотезы**
- **Модель:** UNet с энкодером из 5 стадий (базовые каналы 64)
- **Лосс:** CrossEntropyLoss (стандартный для сегментации)
- **Аугментации:** RandomFlip, RandomRotate (10°), PhotoMetricDistortion
- **Гиперпараметры:** lr=0.01, batch_size=8, max_iters=20000
- **Обоснование:** UNet — классическая архитектура для сегментации, хорошо работает с малым количеством данных. Базовый бейзлайн.

**Результаты обучения**
- Конфиг: [hypothesis1_unet.py](configs/my_project/hypothesis1_unet.py)
- ClearML: [ссылка на эксперимент](https://app.clear.ml/projects/6458249cc07f4053b10bbc9f0eed178f/experiments/8c917f53cd2e44c69a1ec4dbed2db528/output/execution)

**Анализ качества**

| Class | IoU | Acc | Dice |
|------------|-------|-------|-------|
| background | 92.52 | 98.68 | 96.12 |
| class1 | 25.74 | 30.41 | 40.94 |
| class2 | 28.05 | 36.52 | 43.81 |

- **mDice:** 60.29%
- **mIoU:** 48.77%

---

### Стартовая гипотеза 2 (DeepLabV3+ + DiceLoss)

**Описание гипотезы**
- **Модель:** DeepLabV3+ с энкодером ResNet-50 (предобученным)
- **Лосс:** CrossEntropyLoss (weight=1.0) + DiceLoss (weight=0.5)
- **Аугментации:** RandomFlip, RandomRotate (30°), PhotoMetricDistortion, RandomBrightnessContrast
- **Гиперпараметры:** lr=0.006, batch_size=4, max_iters=20000
- **Обоснование:** DeepLabV3+ с ASPP модулем лучше захватывает контекст на разных масштабах. DiceLoss должен помочь с дисбалансом классов.

**Результаты обучения**
- Конфиг: [hypothesis2_deeplab.py](configs/my_project/hypothesis2_deeplab.py)
- ClearML: [ссылка на эксперимент](https://app.clear.ml/projects/6458249cc07f4053b10bbc9f0eed178f/experiments/4b6f6bb82f4f44af8dd56d187b9d91bc/output/execution)

**Анализ качества**

| Class | IoU | Acc | Dice |
|------------|-------|-------|-------|
| background | 97.42 | 98.98 | 98.7 |
| class1 | 75.33 | 86.62 | 85.93 |
| class2 | 68.11 | 75.01 | 81.03 |

- **mDice:** 88.55%
- **mIoU:** 80.29%

**Примеры корректных предсказаний:**
![H2 хорошие](analysis_results/hypothesis2_best/best_1_000000176089_3668_jpg.png)

**Примеры ошибок:**
Модель иногда ошибается на границах объектов и при сильных перекрытиях.
![H2 ошибки](analysis_results/hypothesis2_best/worst_1_000000210012_62_jpg.png)

---

### Стартовая гипотеза 3 (UNet + DiceLoss)

**Описание гипотезы**
- **Модель:** UNet (та же архитектура, что в H1)
- **Лосс:** CrossEntropyLoss + DiceLoss (weight=0.5)
- **Аугментации:** те же, что в H1
- **Гиперпараметры:** lr=0.01, batch_size=8, max_iters=20000
- **Обоснование:** Проверяем, даёт ли DiceLoss улучшение на той же архитектуре UNet.

**Результаты обучения**
- Конфиг: [hypothesis3_unet_dice.py](configs/my_project/hypothesis3_unet_dice.py)
- ClearML: [ссылка на эксперимент](https://app.clear.ml/projects/6458249cc07f4053b10bbc9f0eed178f/experiments/09c11bb644bf44dfbf40fee5dbfa37fb/output/execution)

**Анализ качества**

| Class | IoU | Acc | Dice |
|------------|-------|-------|-------|
| background | 92.6 | 98.69 | 96.16 |
| class1 | 22.18 | 24.99 | 36.31 |
| class2 | 28.8 | 41.42 | 44.72 |

- **mDice:** 59.06%
- **mIoU:** 47.86%

**Вывод:** DiceLoss без мощной архитектуры не даёт улучшения.

**Примеры корректных предсказаний:**
![H2 хорошие](analysis_results/hypothesis3/best_1_000000178948_697_jpg.png)

**Примеры ошибок:**
![H2 ошибки](analysis_results/hypothesis3/worst_1_000000269511_2376_jpg.png)


---

### Стартовая гипотеза 4 (UNet + сильные аугментации)

**Описание гипотезы**
- **Модель:** UNet (та же архитектура)
- **Лосс:** CrossEntropyLoss
- **Аугментации:** RandomFlip, RandomRotate (30°), PhotoMetricDistortion, RandomCrop
- **Гиперпараметры:** lr=0.01, batch_size=8, max_iters=20000
- **Обоснование:** Проверяем, дают ли сильные аугментации улучшение без смены архитектуры.

**Результаты обучения**
- Конфиг: [hypothesis4_unet_strong_aug.py](configs/my_project/hypothesis4_unet_strong_aug.py)
- ClearML: [ссылка на эксперимент](https://app.clear.ml/projects/6458249cc07f4053b10bbc9f0eed178f/experiments/7097700dcb1a4de3a043120a846f6020/output/execution)

**Анализ качества**

| Class | IoU | Acc | Dice |
|------------|-------|-------|-------|
| background | 92.43 | 98.81 | 96.06 |
| class1 | 21.88 | 24.69 | 35.9 |
| class2 | 28.1 | 38.62 | 43.87 |

- **mDice:** 58.61%
- **mIoU:** 47.47%

**Вывод:** Аугментации без смены архитектуры не дают значимого улучшения.

**Примеры корректных предсказаний:**
![H2 хорошие](analysis_results/hypothesis4/best_1_000000178948_697_jpg.png)

**Примеры ошибок:**
![H2 ошибки](analysis_results/hypothesis4/worst_1_000000210012_62_jpg.png)


## Этап 3. Эксперименты по улучшению качества

В рамках проекта было проведено 4 эксперимента, которые описаны в Этапе 2 как стартовые гипотезы. Дополнительных экспериментов не проводилось, так как гипотеза 2 уже достигла целевой метрики.

## Этап 4. Заключение и выбор лучшего эксперимента

### Лучший эксперимент

**Гипотеза 2:** DeepLabV3+ с ResNet-50 и комбинацией CrossEntropyLoss + DiceLoss

**Параметры лучшего эксперимента:**
- Архитектура: DeepLabV3+ (ASPP модуль)
- Энкодер: ResNet-50 (предобученный на ImageNet)
- Лосс: CrossEntropyLoss (weight=1.0) + DiceLoss (weight=0.5)
- Batch size: 4
- Learning rate: 0.006 (полиномиальный scheduler)
- Аугментации: RandomFlip, RandomRotate (30°), PhotoMetricDistortion, RandomBrightnessContrast
- Число итераций: 20000

**mDice (test subset) = 88.55%**

### Сравнение всех гипотез

| Метрика | H1 (UNet+CE) | H2 (DeepLab+Dice) | H3 (UNet+Dice) | H4 (UNet+aug) |
|---------|---------------|-------------------|-----------------|----------------|
| **mDice** | 60.29% | **88.55%** | 59.06% | 58.61% |
| **Class1 Dice** | 40.94% | **85.93%** | 36.31% | 35.90% |
| **Class2 Dice** | 43.81% | **81.03%** | 44.72% | 43.87% |


### Возможности для улучшения

1. **Увеличение размера модели:** Использовать ResNet-101 вместо ResNet-50 для более мощного энкодера
2. **Тест-тайм аугментации (TTA):** Усреднение предсказаний для нескольких аугментированных версий изображения
3. **Ансамбль моделей:** Объединение предсказаний DeepLabV3+ и UNet
4. **Более сложные аугментации:** CutMix, Mosaic для улучшения обобщения
5. **Пост-обработка:** Использование CRF для уточнения границ

```markdown
## Этап 5. Документация кода

**Структура проекта:**

- `analysis_results/` - результаты анализа предсказаний
  - `hypothesis2_best/` - лучшая гипотеза
  - `hypothesis3/` - гипотеза 3
  - `hypothesis4/` - гипотеза 4
- `configs/my_project/` - конфигурации экспериментов
  - `hypothesis1_unet.py` - UNet + CrossEntropy
  - `hypothesis2_deeplab.py` - DeepLabV3+ + DiceLoss
  - `hypothesis3_unet_dice.py` - UNet + DiceLoss
  - `hypothesis4_unet_strong_aug.py` - UNet + сильные аугментации
- `practicum_work/src/` - исходный код
  - `data/eda.py` - исследовательский анализ данных
  - `data/check_data.py` - проверка структуры данных
  - `analysis/analyze_results.py` - анализ качества предсказаний
- `train_hypothesis*.py` - скрипты обучения для каждой гипотезы
- `README.md` - отчёт по проекту

**Скрипты обучения:**
- `train_hypothesis1.py` - обучение UNet с CrossEntropyLoss
- `train_hypothesis2.py` - обучение DeepLabV3+ с DiceLoss
- `train_hypothesis3.py` - обучение UNet с DiceLoss
- `train_hypothesis4.py` - обучение UNet с усиленными аугментациями