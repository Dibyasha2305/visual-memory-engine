\# Visual Memory Engine  

\### Image Similarity Search using Deep Embeddings



\## Overview

This project implements a visual similarity search system that retrieves images with similar visual characteristics using deep learning embeddings extracted from a pretrained convolutional neural network (ResNet18).



The system converts images into 512-dimensional feature vectors and performs nearest-neighbor search to identify visually similar items.



---



\## Features

\- Deep CNN feature extraction (ResNet18)

\- Image embeddings generation

\- Euclidean similarity search

\- Retrieval of visually similar images

\- Visualization of query vs similar results



---



\## Example Result



!\[Similarity Example](results/similarity\_example.png)



Method

The pipeline consists of:



1\. Load Fashion-MNIST images  

2\. Convert grayscale → RGB  

3\. Extract embeddings using pretrained ResNet18  

4\. Store feature vectors  

5\. Compute Euclidean distance  

6\. Retrieve nearest neighbors  







Tech Stack

\- Python  

\- PyTorch  

\- Torchvision  

\- NumPy  

\- Matplotlib  





Project Structure

visual-memory-engine/

│

├── data/

├── results/similarity\_example.png

├── src/

│ ├── load\_dataset.py

│ ├── extract\_features.py

│ ├── build\_embeddings.py

│ └── search\_similar.py

└── README.md





Applications

\- Visual search engines  

\- Product recommendation  

\- Art similarity analysis  

\- Image retrieval systems  

\- Computer vision embeddings  





Author

Dibyasha

