import pandas as pd
import numpy as np
import ast
import random
import os
import regex as re
import tensorflow as tf
from sklearn.neighbors import NearestNeighbors

dir_path = "ResNet_50_Feature_Maps/"
files = os.listdir(dir_path)

# Extract start index from filename using regex
file_start_indices = []
for f in files:
    if f.endswith('.npy') and 'features_' in f:
        match = re.search(r'features_(\d+)_(\d+)\.npy', f)
        if match:
            start_idx = int(match.group(1))
            file_start_indices.append((start_idx, f))

# Sort by start index (chronological order)
file_start_indices.sort(key=lambda x: x[0])

# Load in correct order
arr = np.load(os.path.join(dir_path, file_start_indices[0][1]))
for start_idx, filename in file_start_indices[1:]:
    arr = np.concatenate([arr, np.load(os.path.join(dir_path, filename))], axis=0)
    # print(f"Loaded {filename} (rows {start_idx}:...)")
arr[30139] =np.full(2048,-1,dtype = np.float32)
embeds = np.load("concatted_embeddings_L12.npy")
img_plus_embeds = np.concatenate([arr,embeds],axis = 1)

# df = pd.read_csv('final_preprocessed_data_with_categories.csv', index_col = 0)

df = pd.read_csv(
    'final_preprocessed_data_with_categories.csv',
    index_col=0,
    encoding='latin1'
)

df['image_link'] = df['image_link'].apply(ast.literal_eval)


num_samples = 5

n_neighbors = num_samples
neighbors = NearestNeighbors(
    n_neighbors=n_neighbors, algorithm='brute', metric='cosine')
neighbors.fit(embeds)


def random_initialize(category = 'T_Shirts', num_samples = 15):
    temp_df =  df.copy()
    temp_df = temp_df[temp_df['Category'] == category]
    sampled_df = temp_df.sample(num_samples)
    final_list = []
    for idx,row in sampled_df.iterrows():
        final_list.append(
            {
                'Product_URL':row['product_link'],
                'Image_URL':row['image_link'][0],
                'Price':row['price'],
                'Serial_ID':row['serial_id'],
                "Product_Name":row['product_name']
            })
    return final_list

def give_recommendations(serial_id, product_binary_review):
    if product_binary_review == 1:
        temp_df =  df.copy()
        result = embeds[temp_df[temp_df['serial_id'] == serial_id].index.values]
        distance, indices = neighbors.kneighbors([result.squeeze()])
        sampled_df = temp_df.iloc[indices.flatten().tolist(),:]
        final_list= []
        for idx,row in sampled_df.iterrows():
            final_list.append(
                {
                    'Product_URL':row['product_link'],
                    'Image_URL':row['image_link'][0],
                    'Price':row['price'],
                    'Serial_ID':row['serial_id'],
                    "Product_Name":row['product_name']
                })
        rand_sample = random.sample(final_list[1:], k =1)
        return rand_sample
    elif product_binary_review == -1:
        temp_df =  df.copy()
        return random_initialize(category=temp_df[temp_df['serial_id'] == serial_id]['Category'].values[0], num_samples = 1)

random_initialize(category='Kurtas')

give_recommendations(serial_id = 114982, product_binary_review=1)