import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        y_pred = np.clip(y_pred,1e-7, 1 - 1e-7)
        n = len(y_pred)
        sum = 0
        print(n) #debug
        
        # Should edge case to ensure y_true and y_pred are same size
        for i, j in zip(y_pred, y_true):
            sum += ( (j*np.log(i)) + ((1-j)*np.log(1-i)) )

        ans = -(1/n)*sum    

        return round(ans,4)
        pass

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        y_pred = np.clip(y_pred,1e-7, 1 - 1e-7)
        n = len(y_pred)
        sum = 0
        print(n) #debug

        sum = np.sum(y_true * np.log(y_pred))

        ans = -(1/n)*sum 

        return round(ans,4)
        pass

# Notes messy syntax and should go over np library again (inc. nuances)
