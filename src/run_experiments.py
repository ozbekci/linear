import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from pca_classifier import PCAFaceRecognizer

# Set random seed for reproducibility
np.random.seed(42)

def main():
    print("Step 1: Loading Olivetti Faces Dataset...")
    # fetch_olivetti_faces returns images as 64x64 matrices and data as 4096-dim vectors
    faces = fetch_olivetti_faces(shuffle=True, random_state=42)
    X = faces.data       # Shape: (400, 4096)
    y = faces.target     # Shape: (400,)
    images = faces.images # Shape: (400, 64, 64)
    
    print(f"Dataset loaded. Total images: {X.shape[0]}, Pixels per image: {X.shape[1]}")
    
    # Create target directories for figures relative to the script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.abspath(os.path.join(script_dir, "..", "report", "figures"))
    fig_dir_git = os.path.abspath(os.path.join(script_dir, "..", "figures"))
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(fig_dir_git, exist_ok=True)
    
    # Step 2: Stratified Split (8 images for training, 2 for testing per subject)
    # Olivetti has 40 classes, each with exactly 10 images.
    train_idx = []
    test_idx = []
    
    for class_id in range(40):
        class_indices = np.where(y == class_id)[0]
        # Randomly choose 8 indices for training and 2 for testing
        shuffled = np.random.permutation(class_indices)
        train_idx.extend(shuffled[:8])
        test_idx.extend(shuffled[8:])
        
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    print(f"Training set: {X_train.shape[0]} images, Test set: {X_test.shape[0]} images")
    
    # Step 3: Fit the Custom PCA Face Recognizer
    n_components = 150
    recognizer = PCAFaceRecognizer(n_components=n_components)
    recognizer.fit(X_train, y_train)
    
    # Step 4: Generate Figure 1 - Mean Face
    print("Generating Figure 1: Mean Face...")
    plt.figure(figsize=(4, 4))
    plt.imshow(recognizer.mean_face.reshape(64, 64), cmap='gray')
    plt.title("Average (Mean) Face", fontsize=12)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "mean_face.png"), dpi=150)
    plt.savefig(os.path.join(fig_dir_git, "mean_face.png"), dpi=150)
    plt.close()
    
    # Step 5: Generate Figure 2 - First 10 Eigenfaces
    print("Generating Figure 2: Eigenfaces...")
    plt.figure(figsize=(10, 4))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        eigenface = recognizer.eigenfaces[:, i].reshape(64, 64)
        plt.imshow(eigenface, cmap='gray')
        plt.title(f"Eigenface {i+1}", fontsize=10)
        plt.axis('off')
    plt.suptitle("First 10 Principal Components (Eigenfaces)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eigenfaces.png"), dpi=150)
    plt.savefig(os.path.join(fig_dir_git, "eigenfaces.png"), dpi=150)
    plt.close()
    
    # Step 6: Generate Figure 3 - Reconstructions
    print("Generating Figure 3: Image Reconstruction comparison...")
    # Select a random image from the test set
    test_img_idx = 12
    test_face = X_test[test_img_idx].reshape(1, -1)
    
    comp_levels = [2, 10, 30, 80, 150, 300]
    plt.figure(figsize=(12, 3.5))
    
    # Original Face
    plt.subplot(1, len(comp_levels) + 1, 1)
    plt.imshow(test_face.reshape(64, 64), cmap='gray')
    plt.title("Original", fontsize=10)
    plt.axis('off')
    
    for idx, k in enumerate(comp_levels):
        reconstructed = recognizer.reconstruct(test_face, n_comp=k)
        plt.subplot(1, len(comp_levels) + 1, idx + 2)
        plt.imshow(reconstructed.reshape(64, 64), cmap='gray')
        plt.title(f"K = {k}", fontsize=10)
        plt.axis('off')
        
    plt.suptitle("Face Reconstruction using different number of Eigenfaces (K)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "reconstruction.png"), dpi=150)
    plt.savefig(os.path.join(fig_dir_git, "reconstruction.png"), dpi=150)
    plt.close()
    
    # Step 7: Generate Figure 4 - Accuracy vs. Number of Components
    print("Evaluating Accuracy vs. Number of Components...")
    k_values = [1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 300]
    accuracies = []
    
    for k in k_values:
        clf = PCAFaceRecognizer(n_components=k)
        clf.fit(X_train, y_train)
        preds, _ = clf.predict(X_test)
        acc = np.mean(preds == y_test) * 100
        accuracies.append(acc)
        print(f"  K = {k:3d} components | Recognition Accuracy = {acc:.2f}%")
        
    plt.figure(figsize=(7, 4.5))
    plt.plot(k_values, accuracies, marker='o', linewidth=2.5, color='#2c3e50')
    plt.title("Face Recognition Accuracy vs. Number of Principal Components ($K$)", fontsize=12)
    plt.xlabel("Number of Principal Components ($K$)", fontsize=10)
    plt.ylabel("Accuracy (%)", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.axvline(x=50, color='r', linestyle=':', label='K=50 (dim. reduction: ~98.8%)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "accuracy_vs_components.png"), dpi=150)
    plt.savefig(os.path.join(fig_dir_git, "accuracy_vs_components.png"), dpi=150)
    plt.close()
    
    print("\nExperiments finished successfully. All plots saved to:")
    print(fig_dir)

if __name__ == "__main__":
    main()
