import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        z_standard = z - np.max(z)
        ans = np.exp(z_standard) / np.sum(np.exp(z_standard))

        # return np.round(your_answer, 4)
        return np.round(ans,4)
        pass
