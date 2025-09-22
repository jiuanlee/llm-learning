import urllib.request
import re

import tiktoken
import torch


def loadText():
    url = ("https://raw.githubusercontent.com/rasbt/"
           "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
           "the-verdict.txt")
    file_path = "the-verdict.txt"
    urllib.request.urlretrieve(url, file_path)


def split_text(text):
    text = re.split(r'([,.:;?_!"()\']|--|\s)', text)
    return [item.strip() for item in text if item.strip()]


def transfer_word(preprocessed):
    all_words = sorted(set(preprocessed))
    # vocab_size = len(all_words)
    # print(vocab_size)

    vocab = {token: integer for integer, token in enumerate(all_words)}
    for i, item in enumerate(vocab.items()):
        print(item)
        if i >= 50:
            break


if __name__ == '__main__':

    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()
    # 分词
    result = split_text(raw_text)
    # 转换
    transfer_word(result)

    tokenizer = tiktoken.get_encoding("gpt2")

    enc_text = tokenizer.encode(raw_text)
    print(len(enc_text))
    enc_sample = enc_text[50:]
    context_size = 4
    for i in range(1, context_size + 1):
        context = enc_sample[:i]
        desired = enc_sample[i]
        # print(context, "---->", desired)

    for i in range(1, context_size + 1):
        context = enc_sample[:i]
        desired = enc_sample[i]
        print(tokenizer.decode(context), "---->", tokenizer.decode([desired]))


