import sys

original_stdout = sys.stdout
with open("/home/yryang/Bayesian_Network/my_bn/Result/"+'output.txt', 'w', encoding='utf-8') as f:
    sys.stdout = f
    print('This is to test')