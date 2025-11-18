# 🎭 Классификация персонажей Симпсонов

Проект по классификации персонажей из мультсериала "Симпсоны" с использованием глубокого обучения на PyTorch.

## 📋 Описание

Домашнее задание представляет собой конкурс [Journey to Springfield](https://www.kaggle.com/competitions/journey-springfield/data) на платформе Kaggle. Задача заключается в классификации изображений персонажей Симпсонов на 42 класса.

Подробное описание конкурса и указания по выполнению задания содержатся в [ноутбуке на Google Colab](https://colab.research.google.com/drive/1ajW65vgfNzliEFzdbOQE4k4N0SvsgNDI?usp=sharing).

## 🎯 Результаты

- **Val Accuracy**: 93.8%
- **F1-Score**: 94.8%
- **Количество классов**: 42 персонажа
- **Архитектура**: Улучшенная CNN с Batch Normalization и Dropout

## 🏗️ Архитектура модели

### ImprovedCnn
- **5 сверточных блоков** с прогрессивным увеличением каналов (32→64→128→256→512)
- **Batch Normalization** после каждого сверточного слоя
- **MaxPooling** для уменьшения размерности
- **AdaptiveAvgPool2d** вместо Flatten для лучшей обобщающей способности
- **Dropout (0.5)** перед финальным классификатором

### Data Augmentation
- `RandomHorizontalFlip(p=0.5)` - горизонтальное отражение
- `RandomRotation(degrees=15)` - поворот на ±15°
- `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)` - изменение цветов
- `RandomAffine(translate=(0.1, 0.1))` - случайный сдвиг

## 📁 Структура проекта

```
.
├── simpsons_baseline.ipynb          # Основной ноутбук с обучением и предсказаниями
├── best_improved_model.pth          # Обученная модель (лучшая версия)
├── label_encoder.pkl                # Кодировщик меток классов
├── sample_submission.csv            # Шаблон для submission на Kaggle
├── improved_cnn_submission.csv      # Финальный submission файл
├── train/                           # Обучающий датасет
│   └── simpsons_dataset/
│       ├── homer_simpson/
│       ├── marge_simpson/
│       └── ... (42 класса)
└── testset/                         # Тестовый датасет
    └── testset/
        └── *.jpg (991 изображение)
```

## 🔧 Требования

### Python пакеты
- `torch` - PyTorch для глубокого обучения
- `torchvision` - Дополнительные инструменты для работы с изображениями
- `numpy` - Численные вычисления
- `pandas` - Работа с данными
- `scikit-learn` - Метрики и предобработка
- `PIL` (Pillow) - Работа с изображениями
- `matplotlib` - Визуализация
- `seaborn` - Улучшенная визуализация
- `tqdm` - Прогресс-бары

### Оборудование
- **GPU** рекомендуется (CUDA) для ускорения обучения
- Минимум 8GB RAM
- ~5GB свободного места на диске

## 🚀 Установка

1. Клонируйте репозиторий или скачайте файлы проекта

2. Установите зависимости:
```bash
pip install torch torchvision numpy pandas scikit-learn pillow matplotlib seaborn tqdm
```

3. Скачайте датасет с [Kaggle](https://www.kaggle.com/competitions/journey-springfield/data) и распакуйте в корневую директорию проекта

4. Убедитесь, что структура папок соответствует описанной выше

## 📖 Использование

### Обучение модели

1. Откройте `simpsons_baseline.ipynb` в Jupyter Notebook или Google Colab

2. Запустите ячейки по порядку:
   - Установка зависимостей
   - Загрузка и предобработка данных
   - Создание улучшенного датасета (`ImprovedSimpsonsDataset`)
   - Создание модели (`ImprovedCnn`)
   - Обучение модели (`train_improved`)

3. Параметры обучения (можно настроить):
```python
history_improved = train_improved(
    train_dataset_improved, 
    val_dataset_improved, 
    improved_model, 
    epochs=30,        # Количество эпох
    batch_size=64,    # Размер батча
    lr=0.001,         # Learning rate
    patience=7,       # Early stopping patience
    save_path='best_improved_model.pth'
)
```

### Предсказания и Submission

1. Загрузите обученную модель (если нужно):
```python
improved_model.load_state_dict(torch.load('best_improved_model.pth'))
```

2. Создайте предсказания на тестовом наборе:
```python
probs_improved = predict(improved_model, test_loader_improved)
preds_improved = label_encoder.inverse_transform(np.argmax(probs_improved, axis=1))
```

3. Создайте submission файл (код автоматически сопоставляет порядок файлов):
```python
# Код в ноутбуке автоматически создает submission с правильным порядком файлов
```

4. Загрузите `improved_cnn_submission.csv` на Kaggle

## 🔍 Ключевые улучшения

### 1. Улучшенная архитектура
- Batch Normalization для стабилизации обучения
- Dropout для предотвращения переобучения
- Прогрессивное увеличение каналов

### 2. Data Augmentation
- Реалистичные трансформации изображений
- Улучшение обобщающей способности модели

### 3. Обучение
- Learning Rate Scheduler (`ReduceLROnPlateau`)
- Early Stopping для предотвращения переобучения
- Сохранение лучшей модели

### 4. Визуализация
- Улучшенная confusion matrix с контрастной цветовой схемой
- Графики обучения (loss и accuracy)
- Classification report

### 5. Исправления
- Правильное сопоставление предсказаний с порядком файлов в submission
- Обработка CUDA тензоров для совместимости с Windows

## 📊 Метрики

После обучения модель показывает следующие результаты:
- **Train Accuracy**: 95.4%
- **Val Accuracy**: 93.8%
- **F1-Score (micro)**: 94.8%

## 🛠️ Технические детали

### Гиперпараметры
- **Optimizer**: Adam (lr=0.001, weight_decay=1e-4)
- **Loss Function**: CrossEntropyLoss
- **Scheduler**: ReduceLROnPlateau (factor=0.5, patience=3)
- **Early Stopping**: patience=7
- **Batch Size**: 64
- **Image Size**: 224×224

### Обработка данных
- Нормализация ImageNet: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`
- Разделение train/val: 75%/25%
- Data augmentation только для обучающего набора

## 📝 Примечания

- Модель обучена на GPU (CUDA) для ускорения
- На Windows рекомендуется использовать `num_workers=0` в DataLoader
- Все предсказания автоматически сопоставляются с правильным порядком файлов из `sample_submission.csv`

## 🔗 Ссылки

- [Конкурс на Kaggle](https://www.kaggle.com/competitions/journey-springfield/data)
- [Ноутбук на Google Colab](https://colab.research.google.com/drive/1ajW65vgfNzliEFzdbOQE4k4N0SvsgNDI?usp=sharing)
- [Документация PyTorch](https://pytorch.org/docs/stable/index.html)

## 📄 Лицензия

Проект создан в образовательных целях для домашнего задания по машинному обучению.

---

**Автор**: Проект выполнен в рамках курса по машинному обучению  
**Дата**: 2025
