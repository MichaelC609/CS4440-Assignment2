# -------------------------------------------------------------------------
# AUTHOR: Michael Castillo
# FILENAME: pca.py
# SPECIFICATION: Apply PCA multiple times on heart disease dataset, removing one feature at a time
# FOR: CS 4440 (Data Mining) - Assignment #2
# TIME SPENT: 2 hours
# -----------------------------------------------------------*/

#importing some Python libraries
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

#Load the data
#--> add your Python code here
df = pd.read_csv('heart_disease_dataset.csv')

# Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

#Get the number of features
#--> add your Python code here
num_features = df.shape[1]

# Initialize lists to store results
pc1_variances = []
removed_features = []

# Run PCA using 9 features, removing one feature at each iteration
for i in range(num_features):
    # Create a new dataset by dropping the i-th feature
    # --> add your Python code here
    reduced_df = df.drop(df.columns[i], axis=1)
    
    # Standardize the reduced data
    reduced_scaled_data = scaler.fit_transform(reduced_df)
    
    # Run PCA on the reduced dataset
    # --> add your Python code here
    pca = PCA()
    pca.fit(reduced_scaled_data)
    
    #Store PC1 variance and the feature removed
    #Use pca.explained_variance_ratio_[0] and df.columns[i] for that
    # --> add your Python code here
    pc1_variance = pca.explained_variance_ratio_[0]
    removed_feature = df.columns[i]
    
    pc1_variances.append(pc1_variance)
    removed_features.append(removed_feature)
    
    print(f"Removing feature '{removed_feature}': PC1 variance = {pc1_variance:.6f}")

# Find the maximum PC1 variance
# --> add your Python code here
max_variance_idx = np.argmax(pc1_variances)
max_variance = pc1_variances[max_variance_idx]
best_removed_feature = removed_features[max_variance_idx]

#Print results
#Use the format: Highest PC1 variance found: ? when removing ?
print(f"\nHighest PC1 variance found: {max_variance:.6f} when removing {best_removed_feature}")





