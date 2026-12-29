def build_vocabulary(data):
    vocabulary = {}
    for text in data:
        text = text.lower().split()
        for word in text:
            if word not in vocabulary:
                vocabulary[word] = len(vocabulary)
                    
    return(vocabulary)

def vectorize(text, vocabulary):
    text_vector = [0] * len(vocabulary)
    text = text.lower().split()
    for word in text:
        if word in vocabulary: text_vector[vocabulary[word]] = 1
    return text_vector
            