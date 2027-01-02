import torch
import random
import vocabulary
with open('data\\SMSSpamCollection', 'r', encoding='utf-8') as file:
    data = file.readlines()

for i in range(len(data)):
    data[i] = data[i].strip().split('\t')
random.seed(42)
random.shuffle(data)

X_train = [data[i][1] for i in range(len(data)-1000)]
y_train = [data[i][0] for i in range(len(data)-1000)]
X_test = [data[i][1] for i in range(len(data)-1000, len(data))]
y_test = [data[i][0] for i in range(len(data)-1000, len(data))]

vocab = vocabulary.build_vocabulary(X_train)
X_train_vec = [vocabulary.vectorize(text, vocab) for text in (X_train)]
X_test_vec = [vocabulary.vectorize(text, vocab) for text in (X_test)]
X_train_vec = torch.tensor(X_train_vec, dtype = torch.float32)
X_test_vec = torch.tensor(X_test_vec, dtype = torch.float32)

y_train = [(0 if val == 'ham' else 1) for val in y_train]
y_train = torch.tensor(y_train, dtype = torch.float32)
y_test = [(0 if val == 'ham' else 1) for val in y_test]
y_test = torch.tensor(y_test, dtype = torch.float32)
print(X_train[0])
torch.save(vocab, 'data\\vocabulary.pt')
torch.save({'X': X_train_vec,'y': y_train}, 'data\\train.pt')
torch.save({'X': X_test_vec, 'y': y_test}, 'data\\test.pt')