class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        # Objective function: f(x) = x^2
        # Derivative:         f'(x) = 2x
        # Update rule:        x = x - learning_rate * f'(x)
        # Round final answer to 5 decimal places
        x = init
        for i in range(0,iterations):
            f = x**2
            f_dash = 2*x
            diff = learning_rate * f_dash
            x -= diff
            #if x == 0 or diff < 10^(-6):
            #    break

        return round(x,5)

