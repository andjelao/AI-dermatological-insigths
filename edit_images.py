# -*- coding: utf-8 -*-
"""
Created on Fri Nov 10 21:10:59 2023

@author: andje

"""
import cv2
import os, random, shutil
import matplotlib.pyplot as plt
from PIL import Image


#img1=cv2.imread("data4/melanoma1.jpg")
#imgf= cv2.imread(r'C:\Users\andje\Documents\ai lab project\data4\frame2.jpg')
#directory = r'C:\Users\andje\Documents\ai lab project\data4'

#resize black circle frame photo
directory = r'C:\Users\andje\Documents\ai lab project'
os.chdir(directory)
print(os.listdir(directory))
#imgf= cv2.imread("frame2.jpg")
#imfresized= cv2.resize(imgf, (512,512))
imfresized= cv2.imread("frameresized2.jpg")
#cv2.imwrite("frameresized2.jpg", imfresized) 
#filename = 'savedImage.jpg'


#resize all images to the same size and add black circle frame
def edit_image(img1,directory, destination,filename):
    img1=cv2.imread("%s\%s"%(directory,img1))
    #imgf= cv2.imread("data4/frame.jpg")
    im1resized= cv2.resize(img1, (512,512))
    #imfresized= cv2.resize(imgf, (512,512))
    #and_img= cv2.bitwise_and(img1, imfresized)
    and_img= cv2.bitwise_and(im1resized, imfresized)
    os.chdir(destination)
    #cv2.namedWindow("and image", cv2.WINDOW_KEEPRATIO)
    #cv2.imshow("and image",and_img)
    #print(and_img)
    #print("Before saving image:")   
    #print(os.listdir(directory))
    cv2.imwrite(filename, and_img) 
      

    
#plt.figure()
#plt.imshow(and_img)
#plt.show()
#image= and_img
#image.show()
#new=r'C:\Users\andje\Documents\ai lab project\data4\Melanoma'
new=r'C:\Users\andje\Documents\ai lab project\data4\Basal Cell Cancer'
#source=r'C:\Users\andje\Documents\ai lab project\data2\Melanoma'
source=r'C:\Users\andje\Documents\ai lab project\data2\Basal Cell Cancer'
for img in (os.listdir(source)):
   edit_image(img, source, new, img)
   print(img)
    



    