import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image 
import os 
import time
import copy
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, random_split

plt.rcParams['font.sans-serif'] = ['SimHei']  
plt.rcParams['axes.unicode_minus'] = False


class ASLDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data_frame = pd.read_csv(csv_file)
        self.transform = transform
        
        self.original_labels = self.data_frame['label'].values

        self.unique_labels = np.sort(np.unique(self.original_labels))
        
        self.label_map = {label: i for i, label in enumerate(self.unique_labels)}

        self.mapped_labels = self.data_frame['label'].map(self.label_map).values
        
        self.images = self.data_frame.iloc[:, 1:].values.astype(np.uint8)
        
        self.classes = [str(label) for label in self.unique_labels]

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        image = self.images[idx].reshape(28, 28)

        label = self.mapped_labels[idx]

        image = Image.fromarray(image, mode='L') 
        image = image.convert('RGB') 

        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.long)

def train_model(model,  num_epochs=10):

    best_acc = 0.0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.001,
            momentum=0.9
        )
    since = time.time()
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
            

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            print(f'{phase} 损失: {epoch_loss:.4f} 准确率: {epoch_acc:.4f}')

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                torch.save(model.state_dict(), 'best_asl_resnet18_416.pth')
                print("已保存新的最佳模型！")
        print()

    time_elapsed = time.time() - since
    print(f'训练完成，耗时 {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'最佳验证准确率: {best_acc:4f}')
    return model

def evaluate_model(model, test_loader,device):
    total = 0
    correct = 0
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total

if __name__ == '__main__':
    TARGET_SIZE = (224, 224) 
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    # 为训练集添加数据增强
    transform_train = transforms.Compose([
        transforms.Resize(TARGET_SIZE),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)),
    ])

    transform_val_test = transforms.Compose([
        transforms.Resize(TARGET_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
    ])


    TRAIN_CSV = './data/sign_mnist_train/sign_mnist_train.csv'
    TEST_CSV = './data/sign_mnist_test/sign_mnist_test.csv'

    train_dataset = ASLDataset(csv_file=TRAIN_CSV, transform=transform_train)
    test_dataset = ASLDataset(csv_file=TEST_CSV, transform=transform_val_test)

    BATCH_SIZE = 64

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    dataloaders = {'train': train_loader, 'val': test_loader}
    dataset_sizes = {'train': len(train_dataset), 'val': len(test_dataset)}

    # 从 *训练集* 获取类别信息
    class_names = train_dataset.classes
    num_classes = len(class_names)
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    print(f"类别数量: {num_classes}")
    print(f"类别 (原始标签): {class_names}")



    model = models.resnet18()
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    model = train_model(model,  num_epochs=13)


    print("\n--- 在测试集上评估 ---")
    model.eval() 
    
    test_corrects = 0
    all_preds = []
    all_labels = []
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with torch.no_grad(): 
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            test_corrects += torch.sum(preds == labels.data)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_acc = test_corrects.double() / len(test_dataset)
    print(f'测试集准确率: {test_acc:.4f}')


    print("\n分类报告:")

    labels_indices = list(range(num_classes)) 

    print(classification_report(
        all_labels, 
        all_preds, 
        target_names=class_names, 
        labels=labels_indices,
        zero_division=0
    ))

    print("\n混淆矩阵:")
    cm = confusion_matrix(
        all_labels, 
        all_preds, 
        labels=labels_indices 
    ) 
    
    plt.figure(figsize=(15, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵')
    plt.show()