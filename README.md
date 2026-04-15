深度学习目标检测_使用YOLOv8训练一套用于金属表面缺陷检测的数据集，训练权重来识别_包括Crack（裂纹）、Porosity（气孔）、Spatters（飞溅）和Welding line（焊缝线）![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2f8c7f2499ae42c09bb4fa935782b72e.png)


@[toc]

金属表面缺陷检测数据集、钢材表面缺陷检测数据集。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/14aedfa3f2574fe29c7741ebde15469a.png)


txt格式或xml格式。用于Yolo模型训练。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0961e2113e2449dd9748ca1ac727b93a.png)
nC: 4
names: ['Crack', 'Porosity', 'Spatters', 'Welding line']
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8a12ee744b20419f86c14789b43feca1.png)
要使用YOLOv8训练一套用于金属表面缺陷检测的数据集，包括Crack（裂纹）、Porosity（气孔）、Spatters（飞溅）和Welding line（焊缝线）

以下文字及代码仅供参考。

### 数据准备

1. **组织数据**：
   - 将你的图像文件放置在一个目录中（例如`images/`），将对应的标签文件放置在另一个目录（例如`labels/`）。标签文件应为YOLO格式，即每行代表一个对象，包含类别ID和边界框信息（中心点x, y坐标及宽度和高度，均相对于图像尺寸归一化）。
   - 创建一个`data.yaml`文件来描述你的数据集路径和类别信息：

```yaml
train: ./images/train/
val: ./images/val/

nc: 4
names: ['Crack', 'Porosity', 'Spatters', 'Welding line']
```

### 定义模型

2. **下载YOLOv8源码**（如果适用，请根据实际情况选择YOLO版本）并安装必要的依赖项：

```bash
git clone https://github.com/ultralytics/yolov5  # 假设是YOLOv5
cd yolov5
pip install -r requirements.txt
```

### 训练模型

3. **开始训练**：
   
   使用如下命令开始训练过程。你可以根据自己的需求调整参数，比如批次大小（`--batch-size`）、学习率（`--lr`）、epoch数（`--epochs`）等。

```bash
python train.py --img 640 --batch 16 --epochs 100 --data data.yaml --weights yolov5s.pt
```

- `--img 640` 设置输入图像尺寸为640x640像素。
- `--batch 16` 设置批次大小为16。
- `--epochs 100` 设置训练轮次为100。
- `--data data.yaml` 指定数据配置文件路径。
- `--weights yolov5s.pt` 加载预训练权重作为起点。

### 评估和可视化结果

4. **评估模型**：
   
   训练完成后，可以使用以下命令评估模型性能：

```bash
python val.py --weights runs/train/exp/weights/best.pt --data data.yaml --img 640 --task val
```

这将输出验证集上的mAP（mean Average Precision）等指标。

5. **可视化预测结果**：

   使用YOLO提供的detect.py脚本可以对新图像进行预测，并保存带有边界框的结果图像：

```bash
python detect.py --source path/to/images --weights runs/train/exp/weights/best.pt --conf 0.25 --save-txt --save-conf
```

- `--source path/to/images` 指定待预测图像或视频的路径。
- `--weights runs/train/exp/weights/best.pt` 指定最佳权重文件路径。
- `--conf 0.25` 设置置信度阈值。
- `--save-txt` 保存预测结果为txt文件。
- `--save-conf` 在txt文件中保存置信度分数。

根据YOLOv8的预测结果生成可视化效果，

### 1. 准备工作

首先，确保你的环境中已经安装了必要的库，并且你可以运行YOLO模型来进行预测。如果还没有设置，请参考前面提到的步骤进行环境配置和模型训练。

### 2. 运行预测并保存结果

使用YOLO提供的`detect.py`脚本可以对新图像进行预测，并保存带有边界框的结果图像。如果你想要进一步自定义可视化过程，可以选择直接使用模型API而不是命令行工具。

```bash
python detect.py --source path/to/images --weights runs/train/exp/weights/best.pt --conf 0.25 --save-txt --save-conf
```

上述命令中：

- `--source path/to/images`：指定待预测图像或视频的路径。
- `--weights runs/train/exp/weights/best.pt`：指定最佳权重文件路径。
- `--conf 0.25`：设置置信度阈值。
- `--save-txt`：保存预测结果为txt文件。
- `--save-conf`：在txt文件中保存置信度分数。

### 3. 使用Python代码自定义可视化

如果你想更灵活地控制可视化效果，可以直接使用PyTorch模型API加载模型并进行预测，然后使用OpenCV或PIL等图像处理库来绘制边界框和标签。

以下是一个简单的例子，展示了如何使用YOLOv5模型API进行预测并可视化结果：

```python
import torch
from PIL import Image
import cv2
import numpy as np

# 加载模型
model = torch.hub.load('ultralytics/yolov5', 'custom', path='runs/train/exp/weights/best.pt')  # 根据实际情况修改路径

# 加载图像
img_path = 'path/to/image.jpg'
img = Image.open(img_path)

# 进行预测
results = model(img)

# 将预测结果转换为Pandas DataFrame
df_results = results.pandas().xyxy[0]

# 转换为OpenCV格式以便绘图
img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

# 绘制边界框和标签
for index, row in df_results.iterrows():
    label = f"{row['name']} {row['confidence']:.2f}"
    plot_one_box([row['xmin'], row['ymin'], row['xmax'], row['ymax']], img_cv, label=label, color=[0, 255, 0])

# 显示图像
cv2.imshow('Detected Objects', img_cv)
cv2.waitKey(0)
cv2.destroyAllWindows()

def plot_one_box(xyxy, img, color=None, label=None, line_thickness=None):
    """绘制单个边界框"""
    tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # 线条厚度
    color = color or [random.randint(0, 255) for _ in range(3)]
    c1, c2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
    cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
    if label:
        tf = max(tl - 1, 1)  # 字体厚度
        t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
        c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3
        cv2.rectangle(img, c1, c2, color, -1, cv2.LINE_AA)  # 实心矩形填充作为背景
        cv2.putText(img, label, (c1[0], c1[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf, lineType=cv2.LINE_AA)
```

这个示例演示了如何使用YOLOv5模型API进行预测，并使用OpenCV绘制预测结果。请注意，这段代码需要根据你使用的具体YOLO版本进行调整，特别是模型加载部分。

