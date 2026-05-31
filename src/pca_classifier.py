import numpy as np

class PCAFaceRecognizer:
    def __init__(self, n_components=50):
        """
        Custom PCA-based Face Recognizer (Eigenfaces).
        
        Parameters:
        -----------
        n_components : int
            Number of principal components (eigenfaces) to keep.
        """
        self.n_components = n_components
        self.mean_face = None       # Mean face (Psi)
        self.eigenfaces = None      # Orthonormal eigenvectors (U)
        self.eigenvalues = None     # Eigenvalues (lambda)
        self.weights = None         # Projected training faces (Omega)
        self.y_train = None         # Labels for training faces

    def fit(self, X, y):
        """
        Fit the PCA model on the training data using the A^T A eigenvalue trick.
        
        Parameters:
        -----------
        X : numpy.ndarray of shape (M, N)
            Training image vectors. M is the number of images, N is the number of pixels.
        y : numpy.ndarray of shape (M,)
            Labels/Identities for each image.
        """
        self.y_train = np.array(y)
        M, N = X.shape
        
        # 1. Compute the average face (Psi)
        self.mean_face = np.mean(X, axis=0) # Shape: (N,)
        
        # 2. Subtract the mean face to get difference vectors (Phi)
        # A is of shape (M, N), where each row is a centered image.
        # Mathematically, A = [Phi_1, Phi_2, ..., Phi_M]^T
        A = X - self.mean_face
        
        # 3. Compute eigenvectors of L = A A^T (Shape: M x M)
        # Note: In standard math, A is (N x M), so L = A^T A.
        # Here, rows are images, so A is (M x N), and L = A A^T is (M x M).
        # This is the Turk-Pentland dimensionality reduction trick.
        L = np.dot(A, A.T) # Shape: (M, M)
        
        # Compute eigenvalues and eigenvectors of L
        # eigh is optimized for symmetric matrices and returns them sorted
        eigenvalues, eigenvectors = np.linalg.eigh(L)
        
        # Sort eigenvalues and corresponding eigenvectors in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # 4. Map the eigenvectors of L back to the eigenvectors of the original covariance matrix
        # Mathematically, u_k = A^T v_k (since A is M x N here, A^T is N x M, v_k is M x 1)
        # Shape of eigenfaces: (N, M)
        eigenfaces = np.dot(A.T, eigenvectors)
        
        # Normalize eigenvectors to have unit length (orthonormal)
        # ||u_k|| = sqrt(eigenvalue_k)
        # We add a small constant to avoid division by zero for zero eigenvalues
        norms = np.linalg.norm(eigenfaces, axis=0)
        eigenfaces = eigenfaces / (norms + 1e-15)
        
        # 5. Keep only the top n_components
        k = min(self.n_components, M - 1)
        self.eigenfaces = eigenfaces[:, :k] # Shape: (N, K)
        self.eigenvalues = eigenvalues[:k]
        
        # 6. Project the training images into the face space (Omega_i)
        # Weights matrix shape: (M, K)
        self.weights = np.dot(A, self.eigenfaces)

    def project(self, X):
        """
        Project test faces into the K-dimensional face space.
        
        Parameters:
        -----------
        X : numpy.ndarray of shape (M_test, N)
            Test image vectors.
            
        Returns:
        --------
        weights : numpy.ndarray of shape (M_test, K)
            Weights of the projected faces.
        """
        A = X - self.mean_face
        return np.dot(A, self.eigenfaces)

    def reconstruct(self, X, n_comp=None):
        """
        Reconstruct images using a limited number of components.
        
        Parameters:
        -----------
        X : numpy.ndarray of shape (M_test, N)
            Original image vectors.
        n_comp : int, optional
            Number of components to use for reconstruction. If None, uses self.n_components.
            
        Returns:
        --------
        X_reconstructed : numpy.ndarray of shape (M_test, N)
            Reconstructed image vectors.
        """
        if n_comp is None:
            n_comp = self.n_components
            
        k = min(n_comp, self.eigenfaces.shape[1])
        U_k = self.eigenfaces[:, :k] # Shape: (N, K)
        
        # Centered test data
        A = X - self.mean_face
        # Project: shape (M_test, K)
        weights_k = np.dot(A, U_k)
        # Reconstruct: shape (M_test, N)
        reconstruction = np.dot(weights_k, U_k.T) + self.mean_face
        return reconstruction

    def predict(self, X):
        """
        Predict the labels of query faces using Nearest Neighbor classification.
        
        Parameters:
        -----------
        X : numpy.ndarray of shape (M_test, N)
            Query image vectors.
            
        Returns:
        --------
        predictions : numpy.ndarray of shape (M_test,)
            Predicted labels (identities).
        distances : numpy.ndarray of shape (M_test,)
            Euclidean distance to the closest training face in the face space.
        """
        # Project query images into face space
        query_weights = self.project(X) # Shape: (M_test, K)
        
        predictions = []
        min_distances = []
        
        # For each query weight vector, find the nearest training weight vector
        for qw in query_weights:
            # Compute Euclidean distance to all training faces in face space
            diff = self.weights - qw # Shape: (M_train, K)
            dist = np.linalg.norm(diff, axis=1) # Shape: (M_train,)
            
            nearest_idx = np.argmin(dist)
            predictions.append(self.y_train[nearest_idx])
            min_distances.append(dist[nearest_idx])
            
        return np.array(predictions), np.array(min_distances)
