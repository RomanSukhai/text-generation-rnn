# Text Generation RNN (Ukrainian)

Цей проєкт реалізує символьну рекурентну нейромережу (LSTM), яка навчається на українському художньому тексті 
(в даному випадку — «Тіні забутих предків» Михайла Коцюбинського) та генерує новий текст у подібному стилі.

Модель працює на рівні **символів** (char-level), що дозволяє тренувати її на невеликих корпусах, 
але створює характерні «вигадані слова» — це очікувана властивість RNN даного типу.

---

##  Можливості

- Препроцесинг та очищення українського тексту  
- Побудова символьного словника  
- Підготовка датасету для передбачення наступного символа  
- Архітектура `CharRNN` на базі **LSTM**  
- Навчання з градієнт-кліпінгом, валідацією, логуванням loss  
- Збереження кращого чекпойнта  
- Генерація нового тексту з різними **temperature**

---

## Технічний стек

- Python 3  
- PyTorch  
- NumPy  
- Matplotlib  
- Jupyter Notebook  

## 📦 Встановлення

```bash
pip install -r requirements.txt
```

## Навчання моделі

Запуск із дефолтними параметрами:
```bash
python train.py
```

Або зі своїми:
```bash
python train.py --epochs 15 --batch_size 64 --hidden_dim 256 --num_layers 2
```

У процесі навчання логуються:

- train loss
- val loss
- час епохи
- автоматично зберігається найкращий чекпойнт за валідейшн-лоссом.

## Генерація тексту
У Jupyter Notebook можна завантажити модель:
```bash
import torch
from src.model import CharRNN
from src.utils import generate_text

ckpt = torch.load("checkpoints/char_rnn_best.pt", map_location="cpu")

vocab = ckpt["vocab"]
char2idx = vocab["char2idx"]
idx2char = vocab["idx2char"]

config = ckpt["config"]
model = CharRNN(
    vocab_size=len(vocab["chars"]),
    embed_dim=config["embed_dim"],
    hidden_dim=config["hidden_dim"],
    num_layers=config["num_layers"],
    dropout=config["dropout"],
)
model.load_state_dict(ckpt["model_state"])
model.eval()
device = torch.device("cpu")
model.to(device)
```
Генерація:
```bash
print(generate_text(
    model, 
    "колись давно", 
    char2idx, 
    idx2char, 
    device, 
    length=300, 
    temperature=0.7
))
```

## Обмеження

- Модель працює на рівні символів, а не слів
- RNN не розуміє змісту, тільки статистику тексту
- Малий корпус → можливі вигадані слова
- LSTM швидко оверфітиться на художньому тексті