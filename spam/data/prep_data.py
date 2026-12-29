import torch
import random
import vocabulary
with open('data\\SMSSpamCollection', 'r', encoding='utf-8') as file:
    data = file.readlines()

for i in range(len(data)):
    data[i] = data[i].strip().split('\t')

random.shuffle(data)

X_train = [data[i][1] for i in range(len(data)-1000)]
y_train = [data[i][0] for i in range(len(data)-1000)]
X_test = [data[i][1] for i in range(len(data)-1000, len(data))]
y_test = [data[i][0] for i in range(len(data)-1000, len(data))]

voc = vocabulary.build_vocabulary(X_train)
t_vec = vocabulary.vectorize('I love you', voc)
print(t_vec)