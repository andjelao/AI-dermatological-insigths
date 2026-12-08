# -*- coding: utf-8 -*-
"""
Created on Sun Nov  5 16:24:11 2023

@author: andje
"""

import torch
import os
from torch import nn
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader,Dataset,random_split
from torchvision.utils import make_grid
from torchvision import datasets, transforms
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"We are using the device {device}")

def inspect_data(path):
    print("The data we are working with lies in the following location: "+path)
    for dirpath, dirnames, filenames in os.walk(path):
        print(f"There are {len(dirnames)} directories and {len(filenames)} images in '{dirpath}'.")

#inspect_data("data/")
    
# image transformations
def my_adjust_contrast():
    def _func(img):
        return  transforms.functional.adjust_contrast(img, contrast_factor= 1.25)
    return _func
image_transforms = {
    "train": transforms.Compose([
        my_adjust_contrast(),
        transforms.RandomAdjustSharpness(2, p=1),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.Resize((28, 28)), 
        transforms.ToTensor()         
    ])
}

#define dataset
#root_dir = 'data/'
#for original bcc vs melanoma
#root_dir = 'data2/'
#for the experiment with black circle frame
root_dir = 'data4/'
dataset = datasets.ImageFolder(root_dir, transform=image_transforms["train"])
print(dataset)
#print(dataset.classes)
#print(dataset.extensions)
#print(dataset.class_to_idx)

#display image example
matplotlib.rcParams["figure.facecolor"]="ffffff"

def show_sample(img,label):
    print("Label: ", dataset.classes[label],"("+str(label)+")")
    img= img.permute(1,2,0)
    #print(img.shape)
    plt.imshow(img)
    
#show_sample(*dataset[0])
#show_sample(*dataset[500])
#print(idx_to_class)


#dictionary to count each sample for each class
count={classname:0 for classname,indexnum in dataset.class_to_idx.items() }
idx_to_class = {indexnum: classname for classname, indexnum in dataset.class_to_idx.items()}
def distribution_of_classes(nas_dataset):
    count_initial = {classname:0 for classname,indexnum in dataset.class_to_idx.items() }
    #print(count_initial)
    for image, classname in nas_dataset:
        label= idx_to_class[classname]
        count_initial[label]+=1
    #print(count_initial)
    return count_initial
#distribution = distribution_of_classes(dataset)
#print(dataset.imgs)



# visualize the  class distribution
plt.figure(figsize=(20, 10))
sns.barplot(data = pd.DataFrame.from_dict([distribution_of_classes(dataset)]).melt(), 
            x = "variable", y="value", hue="variable").set_title('Class Distribution of the skin images dataset')
plt.show()



#split dataset for training and testing
train_dataset,val_dataset = random_split(dataset, [0.7,0.3])
#print(f"There are {len(train_dataset)} samples in the training set, {len(val_dataset)} samples in the training set and {len(test_dataset)} in the test set.")
#print(len(train_dataset))
#print(len(test_dataset))
#print(distribution_of_classes(train_dataset))


#graphs of distribution of classes in training and test dataset
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(20,10))
sns.barplot(data = pd.DataFrame.from_dict([distribution_of_classes(train_dataset)]).melt(),
            x = "variable", y="value", hue="variable",  ax=axes[0]).set_title('Train Set')
sns.barplot(data = pd.DataFrame.from_dict([distribution_of_classes(val_dataset)]).melt(),
            x = "variable", y="value", hue="variable",  ax=axes[1]).set_title('Test Set')
plt.show()

#define loaders
train_loader = DataLoader(dataset=train_dataset, shuffle=True, batch_size=32)
val_loader= DataLoader(dataset=val_dataset, shuffle=False, batch_size=32)
#print("Length of the train_loader:", len(train_loader))
#print("Length of the test_loader:", len(test_loader))

#graph of one batch and classes in it
def show_batch(dataloader):
    for images, labels in dataloader:
        fig, ax= plt.subplots(figsize=(12,6))
        ax.set_xticks([]);ax.set_yticks([])
        ax.imshow(make_grid(images,nrow=16).permute(1,2,0))
        plt.show()
        
        #print(labels)
        
        l=[]
        l.append(labels[0:8].tolist())
        l.append(labels[8:16].tolist())
        l.append(labels[16:24].tolist())
        l.append(labels[24:32].tolist())
        
        
        l=np.array(l)
        cmap_dict = {0:'red', 1: 'blue', 2: 'grey', 3: 'black', 4: '#FFFFFF', 5: 'deepskyblue',6:'palegoldenrod'}
        cmap=ListedColormap([cmap_dict[i] for i in range(2)])
        fig1, ax1 = plt.subplots(figsize=(8,4)) 
        ax1 = sns.heatmap(data=l, cmap=cmap, annot=l,yticklabels=False, xticklabels=False,cbar=False)
        #for spine in ax1.collections[0].colorbar.ax.spines.values():
            #spine.set_visible(False) 
        plt.tight_layout()
        plt.show()
        break
show_batch(train_loader)

y_pred = []
y_true = []


#define model
class ImageClassificationBase(nn.Module):
    def training_step(self, batch):
        images,labels=batch
        images= images.cuda()
        labels= labels.cuda()
        out= self(images)
        loss= F.cross_entropy(out,labels)
        return loss
    
    def accuracy(outputs, labels):
        _, preds=torch.max(outputs,dim=1)
        return torch.tensor(torch.sum(preds==labels).item()/len(preds))
    
    def val_step(self, batch):
        images,labels= batch
        images= images.cuda()
        labels= labels.cuda()
        out=self(images)
        
        
        _,outnum=torch.max(out,dim=1)
        y_pred.extend(outnum)
        y_true.extend(labels)
        
        loss= F.cross_entropy(out,labels)
        acc= ImageClassificationBase.accuracy(out, labels)
        return {"val_loss": loss.detach(), "val_acc": acc}
    
    def val_epoch_end(self, outputs):
        batch_losses=[x["val_loss"] for x in outputs]
        epoch_loss=torch.stack(batch_losses).mean()
        batch_accs= [x["val_acc"] for x in outputs]
        epoch_acc= torch.stack(batch_accs).mean()
        return {"val_loss": epoch_loss.item(), "val_acc": epoch_acc.item() }
    
    def epoch_end(self, epoch, result):
        print("Epoch [{}], train loss: {:.4f}, val_loss:{:.4f}, val_acc:{:.4f}".format(epoch, result["train_loss"], result["val_loss"], result["val_acc"]))
        
   
    

class SkinModel(ImageClassificationBase):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3),
            nn.ReLU(),
            #nn.MaxPool2d(2,2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
            
            nn.Conv2d(64, 128, kernel_size=3),
            nn.ReLU(),
            #nn.MaxPool2d(2,2),
            nn.Conv2d(128,128, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2,2)
            )
        self.mlp= nn.Sequential(
            nn.Flatten(),
            #
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 2)
            )
    def forward(self,xb):
        x = self.cnn(xb)
        #print(x.shape)
        x = torch.flatten(x,1)
        #print(x.shape)
        x = self.mlp(x)
        return x
        
model = SkinModel().to(device)


#try on one batch
"""
for images, labels in train_loader:
    images=images.cuda()
    labels=labels.cuda()
    print("images_shape: ", images.shape)
    out= model(images)
    print("out_shape: ",out.shape)
    print("out[0]", out[0] )
    break
 """        
   
@torch.no_grad()
def evaluate(model, val_loader):
    model.eval()
    outputs= [model.val_step(batch) for batch in val_loader]
    return model.val_epoch_end(outputs)

def fit(epochs,lr,model,train_loader, val_loader, opt_func=torch.optim.SGD):
    history=[]
    optimizer=opt_func(model.parameters(),lr)
    for epoch in range(epochs):
        #training phase
        model.train()
        train_losses=[]
        for batch in train_loader:
            loss=model.training_step(batch)
            train_losses.append(loss)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
        result=evaluate(model, val_loader)
        result["train_loss"]= torch.stack(train_losses).mean().item()
        model.epoch_end(epoch,result)
        history.append(result)
    return history

num_epochs=4
opt_func=torch.optim.Adam 
lr=0.001
            
history= fit(num_epochs,lr,model,train_loader,val_loader,opt_func)                        
            
#confusion matrix            
def matrix():
    #print(y_pred)
    #print(y_true)
    
    y_p= np.array([x.cpu() for x in y_pred])
    y_t= np.array([x.cpu() for x in y_true])
    mat=confusion_matrix(y_t,y_p)
    sns.heatmap(mat.T, square=True, annot=True,fmt="d",cbar=False,xticklabels=dataset.classes, yticklabels=dataset.classes)
    plt.xlabel("Predicted labels")
    plt.ylabel("True Labels")
    plt.show()
    return mat

#pie charts from confusion matrix data
m=matrix()           
listpie=m.tolist()
lab=dataset.classes
true1=[]
true2=[]
#true3=[]
for c in listpie:
    true1.append(c[0])
    true2.append(c[1])
    
palette_color = sns.color_palette('pastel')
plt.pie(true1, labels=lab, colors=palette_color, autopct='%.0f%%') 
plt.show() 
plt.pie(true2, labels=lab, colors=palette_color, autopct='%.0f%%') 
plt.show() 

    

#Plot the Graph
# Loss Curves

plt.figure(figsize=[8,6])
epochs= range(1,num_epochs+1)
train_loss=[]
val_loss=[]
for e in history:
    train_loss.append(e["train_loss"])
    val_loss.append(e["val_loss"])
plt.plot(epochs,train_loss,'r',linewidth=3.0)
plt.plot(epochs,val_loss,'b',linewidth=3.0)
plt.xticks(epochs)
plt.legend(['Training loss', 'Validation Loss'],fontsize=18)
plt.xlabel('Epochs ',fontsize=16)
plt.ylabel('Loss',fontsize=16)
plt.title('Loss Curves',fontsize=16)
plt.show()
  
# Accuracy Curves
plt.figure(figsize=[8,6])
val_acc=[]
#epochs= range(0,num_epochs)
for e in history:
    val_acc.append(e["val_acc"])
plt.plot(epochs,val_acc,linewidth=3.0)
plt.xticks(epochs)
plt.legend(['Validation Accuracy'],fontsize=18)
plt.xlabel('Epochs ',fontsize=16)
plt.ylabel('Accuracy',fontsize=16)
plt.title('Accuracy Curves',fontsize=16)
plt.show()           
            
# save the final model
#save_path = 'model1.pth'
#torch.save(model.state_dict(), save_path)
#print('MODEL SAVED...')            
            
            
            
        
        
            








