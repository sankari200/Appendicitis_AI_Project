from classifier.evaluate import evaluate_model

if __name__ == '__main__':
    m = evaluate_model()
    print('metrics', m)
