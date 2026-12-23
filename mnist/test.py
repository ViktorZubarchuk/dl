import matplotlib.pyplot as plt
from dataset import train_data, test_data

image, label = train_data[0]
plt.imshow(image.squeeze(), cmap = 'gray')
plt.title(f'Цифра: {label}')
plt.show()