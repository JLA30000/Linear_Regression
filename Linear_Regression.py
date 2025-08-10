import numpy as np
import matplotlib.pyplot as plt
import torch

n_data = 100
d = 1
m_true = 2
noise_strength = 0.2

x = np.random.randn(n_data, d)
y = m_true * x + np.random.randn(n_data, d) * noise_strength


def mean_squared_error(m):
    return np.mean((m*x-y)**2)


m_values = np.linspace(-10, 10, 100)
loss_values = [mean_squared_error(m) for m in m_values]
# plt.plot(m_values, loss_values, label='Loss function', color='blue')
# plt.xlabel('Slope (m)')
# plt.ylabel('Mean Squared Error Loss')
# plt.title('Loss Function for Linear Regression')
# plt.legend()
# plt.show()

min_val = np.sum(x * y)/np.sum(x**2)


class LinearRegressionModel(torch.nn.Module):
    def __init__(self):
        super(LinearRegressionModel, self).__init__()
        self.linear = torch.nn.Linear(1, 1, bias=False)

    def forward(self, x):
        return self.linear(x)


model = LinearRegressionModel()

criterion = torch.nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)


X_tensor = torch.tensor(x, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)


n_epochs = 1000
for epoch in range(n_epochs):

    outputs = model(X_tensor)
    loss = criterion(outputs, y_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch + 1}/{n_epochs}], Loss: {loss.item():.4f}')

learned_slope = model.linear.weight.item()

print(f"learned slope: {learned_slope}")
print(f"analytical slope: {min_val}")

plt.plot(m_values, loss_values, label='Loss function', color='blue')
plt.axvline(x=min_val, color='green', linestyle='--', label='Analytical slope')
plt.axvline(x=learned_slope, color='red',
            linestyle='--', label='learned slope')

plt.xlabel('Slope(m)')
plt.ylabel('Mean Squared Error Loss')
plt.title('Loss Function for Linear Regression')
plt.legend()
plt.show()
