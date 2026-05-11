# 宠物叫声识别与“翻译”系统（PANNs版）

现在已经实现猫咪叫声分类，将猫叫分成了六种，目前猫叫数据集每类声音500+

这是一个宠物叫声分类项目：
- 你先用标注数据训练模型
- 再用模型对新音频做识别，输出猫咪可能在表达的意思（Top-3）

支持：
1. 命令行训练与预测（当前仅支持 `cat`）
2. Web 图形界面（上传音频 + 在线录音识别）

---

## 1. 安装依赖

```bash
pip install -r requirements.txt
```

## 2. 准备训练数据

训练数据放到 `data_train` 文件夹中  
测试数据放到 `data_test` 文件夹中  
预测数据放到 `data` 文件夹中

说明：
- 每个子目录就是一个类别标签（例如：发情/咔咔/哈气/呼噜/咆哮）
- 类别越均衡、样本越多，泛化越好
- 如果是非类别标签的声音，模型会返回“非目标宠物声音”

建议：
- 单条音频 0.5s ~ 5s
- 采样率统一（模型会自动重采样）

---

## 3. 训练模型（仅 PANNs）

1) 下载权重到本地：

```text
models/panns/Cnn14_DecisionLevelAtt_mAP0.425.pth
```
下载网址：https://www.kaggle.com/datasets/tachyonicclock/pannscnn14att?resource=download&select=Cnn14_DecisionLevelAtt_mAP0.425.pth

2) 训练（可启用增强 + 早停）：

```bash
python cat_meow_recognizer.py train --data-dir data_train --test-data-dir data_test --panns-weights models\panns\Cnn14_DecisionLevelAtt_mAP0.425.pth --augment --augment-seconds 2.0 --epochs 80 --batch-size 32 --lr 5e-4 --early-stop-patience 12 --early-stop-delta 0.001
```

默认模型输出：

```text
models/cat_meow_panns.pt
```

---

## 4. 命令行预测

### 4.1 单文件预测

```bash
python cat_meow_recognizer.py predict --model-path models\cat_meow_panns.pt --audio-path data\test.wav
```

### 4.2 批量预测音频

```bash
python cat_meow_recognizer.py predict-batch --model-path models\cat_meow_panns.pt --audio-dir data --out-csv outputs\predict_data.csv
```

预测 `data` 文件夹下的所有音频，在 `outputs` 输出 csv 预测结果文件。

---

## 5. 图形界面（Streamlit）

启动：

```bash
streamlit run app.py
```

打开浏览器后你可以：
- 上传 `.wav` 文件识别
- 使用页面中间的圆形按钮录音识别

> 注意：浏览器需允许麦克风权限，否则录音无法使用。
